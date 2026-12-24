"""Two-tier Draft -> Refine 3-point single-point refinement and provenance module.

Evaluates a higher-accuracy calculator ONLY on the three stationary/key geometries
(Reactant R, Transition State TS, Product P) — 3 single-point energy evaluations
instead of ~500 along the full optimization/IRC trajectory — and reports honest
method MAE bounds and confidence tiers.
"""

from __future__ import annotations

import importlib.util
import logging
import math
from typing import Any

import numpy as np
from ase import Atoms

from backend.chem.calculators import (
    EV_TO_KCAL,
    DeltaSolvationCalculator,
    _load_aimnet2_calculator,
    _load_mace_omol_calculator,
    _load_xtb_calculator,
)
from backend.config import get_settings

logger = logging.getLogger(__name__)

VALID_REFINEMENT_BACKENDS = frozenset({"auto", "mace_omol", "aimnet2", "disabled"})

# Ordered most-conservative / primary-PES-first so compound labels like
# "mock_mlip+delta_solvation" -> "synthetic" and
# "mace_omol25+delta_xtb_alpb(acetonitrile)" -> "±2–4 kcal/mol".
_MAE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("mock", "synthetic", "doublewell"), "synthetic"),
    (
        ("ccsd", "wb97m", "wb97x", "dft", "b3lyp", "pbe0", "m06", "r2scan", "mp2"),
        "±1–2 kcal/mol",
    ),
    (("mace_omol", "mace-omol", "mace", "aimnet2", "aimnet"), "±2–4 kcal/mol"),
    (("xtb", "gfn2", "gfn1", "gfn0", "tblite"), "±5–15 kcal/mol"),
)


def estimate_method_mae(method_name: str) -> str:
    """Return an honest expected barrier MAE string for a calculation method label."""
    norm = (method_name or "").strip().lower()
    if not norm:
        return "unknown"
    for tokens, mae in _MAE_RULES:
        if any(tok in norm for tok in tokens):
            return mae
    return "unknown"


def determine_confidence_tier(
    *,
    is_barrierless: bool,
    verified_ts: bool,
    ep_verified: bool,
    is_refined: bool,
) -> str:
    """Return the pathway confidence tier: 'high', 'draft', or 'unverified'."""
    pathway_verified = bool(ep_verified) and (bool(verified_ts) or bool(is_barrierless))
    if not pathway_verified:
        return "unverified"
    if is_refined:
        return "high"
    return "draft"


def _cuda_available() -> bool:
    """Fast check for CUDA availability before attempting GPU MLIP model loads."""
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _unrefined_report(draft_method: str, notes: list[str]) -> dict[str, Any]:
    return {
        "refined": False,
        "draft_method": str(draft_method),
        "refined_method": None,
        "estimated_mae_kcal": estimate_method_mae(draft_method),
        "e_r_refined_kcal": None,
        "e_ts_refined_kcal": None,
        "e_p_refined_kcal": None,
        "refined_barrier_kcal": None,
        "refined_reaction_energy_kcal": None,
        "delta_vs_draft_kcal": None,
        "notes": list(notes),
    }


def _eval_single_point_kcal(
    calc: Any,
    symbols: list[str],
    positions: np.ndarray,
    *,
    charge: int,
    spin_multiplicity: int,
) -> float:
    """Evaluate a single-point potential energy (no forces) and convert eV -> kcal/mol."""
    atoms = Atoms(symbols=symbols, positions=np.asarray(positions, dtype=float))
    atoms.info["charge"] = int(charge)
    atoms.info["spin"] = int(spin_multiplicity)
    atoms.calc = calc
    energy_ev = float(atoms.get_potential_energy())
    if not math.isfinite(energy_ev):
        raise ValueError(f"Non-finite energy returned by calculator: {energy_ev!r}")
    return energy_ev * EV_TO_KCAL


def _resolve_calculator_name(calc: Any) -> str:
    for attr in ("method_name", "name"):
        val = getattr(calc, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return calc.__class__.__name__


def _maybe_wrap_delta_solvation(
    mlip_calc: Any,
    mlip_label: str,
    *,
    charge: int,
    spin_multiplicity: int,
    solvent: str,
    notes: list[str],
) -> tuple[Any, str]:
    norm_solv = (solvent or "gas").strip().lower()
    if norm_solv == "gas":
        return mlip_calc, mlip_label
    try:
        cfg = get_settings()
        xtb_solv = _load_xtb_calculator(norm_solv, charge, spin_multiplicity, cfg.xtb_method)
        xtb_gas = _load_xtb_calculator("gas", charge, spin_multiplicity, cfg.xtb_method)
        wrapped = DeltaSolvationCalculator(
            mlip_calc=mlip_calc,
            xtb_solv_calc=xtb_solv,
            xtb_gas_calc=xtb_gas,
            solvent=norm_solv,
            charge=charge,
            spin_multiplicity=spin_multiplicity,
        )
        notes.append(f"Applied Δ-solvation correction ({cfg.xtb_method} ALPB, {norm_solv}) at R, TS, P.")
        return wrapped, f"{mlip_label}+delta_xtb_alpb({norm_solv})"
    except Exception as exc:
        notes.append(
            f"xTB-ALPB solvation correction unavailable ({exc}); refined R, TS, P in gas phase."
        )
        return mlip_calc, f"{mlip_label}_gas"


def _load_refinement_calculator(
    *,
    backend: str,
    draft_method: str,
    charge: int,
    spin_multiplicity: int,
    solvent: str,
    notes: list[str],
) -> tuple[Any | None, str | None]:
    draft_norm = (draft_method or "").strip().lower()
    already_high_level = any(
        tok in draft_norm
        for tok in ("ccsd", "wb97m", "wb97x", "dft", "b3lyp", "pbe0", "m06", "r2scan", "mp2")
    )
    if already_high_level:
        notes.append(f"Draft method '{draft_method}' is already at DFT/post-HF tier; skipped refinement.")
        return None, None

    cfg = get_settings()
    candidates: list[str]
    if backend == "auto":
        candidates = ["mace_omol", "aimnet2"]
    else:
        candidates = [backend]

    for cand in candidates:
        if cand == "mace_omol":
            if backend == "auto" and ("mace_omol" in draft_norm or "mace-omol" in draft_norm):
                notes.append("Draft already used MACE-OMol25; skipped redundant MACE-OMol25 refinement.")
                continue
            if not _cuda_available():
                notes.append("CUDA GPU unavailable; skipped MACE-OMol25 3-point refinement.")
                continue
            if importlib.util.find_spec("mace") is None:
                notes.append("Package 'mace' not installed; skipped MACE-OMol25 3-point refinement.")
                continue
            try:
                calc = _load_mace_omol_calculator(charge, spin_multiplicity, cfg.mace_model_path)
                return _maybe_wrap_delta_solvation(
                    calc,
                    "mace_omol25",
                    charge=charge,
                    spin_multiplicity=spin_multiplicity,
                    solvent=solvent,
                    notes=notes,
                )
            except Exception as exc:
                logger.warning("MACE-OMol25 refinement load failed: %s", exc)
                notes.append(f"MACE-OMol25 refinement unavailable: {exc}")

        elif cand == "aimnet2":
            if backend == "auto" and (
                "aimnet2" in draft_norm or "mace_omol" in draft_norm or "mace-omol" in draft_norm
            ):
                continue
            if importlib.util.find_spec("aimnet2calc") is None:
                notes.append("Package 'aimnet2calc' not installed; skipped AIMNet2 3-point refinement.")
                continue
            try:
                calc = _load_aimnet2_calculator(charge, spin_multiplicity, cfg.aimnet2_model_path)
                return _maybe_wrap_delta_solvation(
                    calc,
                    "aimnet2",
                    charge=charge,
                    spin_multiplicity=spin_multiplicity,
                    solvent=solvent,
                    notes=notes,
                )
            except Exception as exc:
                logger.warning("AIMNet2 refinement load failed: %s", exc)
                notes.append(f"AIMNet2 refinement unavailable: {exc}")

    return None, None


def refine_r_ts_p(
    *,
    symbols: list[str],
    r_pos: np.ndarray,
    ts_pos: np.ndarray,
    p_pos: np.ndarray,
    charge: int,
    spin_multiplicity: int,
    solvent: str,
    draft_method: str,
    draft_barrier_kcal: float,
    draft_rxn_energy_kcal: float,
    is_barrierless: bool = False,
    refinement_backend: str = "auto",
    custom_calculator: Any = None,
) -> dict[str, Any]:
    """Perform 3-point (R, TS, P) single-point refinement with honest provenance.

    When `custom_calculator` is supplied, invokes it for EXACTLY 3 single-point
    energy evaluations (R, TS, P) without wrapping or extra solvation calls.
    When refinement is disabled or no higher-accuracy backend is available on this
    host, gracefully returns `refined=False` keeping the draft method and MAE.
    """
    notes: list[str] = []
    backend = (refinement_backend or "auto").strip().lower()

    # Validate geometry inputs before attempting any calculator load or eval.
    n_atoms = len(symbols)
    try:
        r_arr = np.asarray(r_pos, dtype=float)
        ts_arr = np.asarray(ts_pos, dtype=float)
        p_arr = np.asarray(p_pos, dtype=float)
        expected_shape = (n_atoms, 3)
        if n_atoms == 0 or r_arr.shape != expected_shape or ts_arr.shape != expected_shape or p_arr.shape != expected_shape:
            notes.append(
                f"Invalid geometry shapes for 3-point refinement (expected {expected_shape}); keeping draft energies."
            )
            return _unrefined_report(draft_method, notes)
    except Exception as exc:
        notes.append(f"Could not parse R/TS/P coordinates for refinement ({exc}); keeping draft energies.")
        return _unrefined_report(draft_method, notes)

    calc: Any = None
    refined_method: str | None = None

    if custom_calculator is not None:
        calc = custom_calculator
        refined_method = _resolve_calculator_name(custom_calculator)
    else:
        if backend == "disabled":
            notes.append("Single-point refinement disabled; reporting draft energies.")
            return _unrefined_report(draft_method, notes)
        if backend not in VALID_REFINEMENT_BACKENDS:
            notes.append(
                f"Unsupported refinement backend '{refinement_backend}'; reporting draft energies."
            )
            return _unrefined_report(draft_method, notes)

        calc, refined_method = _load_refinement_calculator(
            backend=backend,
            draft_method=draft_method,
            charge=charge,
            spin_multiplicity=spin_multiplicity,
            solvent=solvent,
            notes=notes,
        )
        if calc is None or refined_method is None:
            notes.append("No higher-accuracy refinement backend available; reporting draft energies.")
            return _unrefined_report(draft_method, notes)

    try:
        e_r_kcal = _eval_single_point_kcal(
            calc, symbols, r_arr, charge=charge, spin_multiplicity=spin_multiplicity
        )
        e_ts_kcal = _eval_single_point_kcal(
            calc, symbols, ts_arr, charge=charge, spin_multiplicity=spin_multiplicity
        )
        e_p_kcal = _eval_single_point_kcal(
            calc, symbols, p_arr, charge=charge, spin_multiplicity=spin_multiplicity
        )
    except Exception as exc:
        logger.warning("3-point single-point refinement evaluation failed: %s", exc)
        notes.append(f"3-point refinement evaluation failed ({exc}); keeping draft energies.")
        return _unrefined_report(draft_method, notes)

    refined_rxn_energy_kcal = e_p_kcal - e_r_kcal
    if is_barrierless:
        refined_barrier_kcal = 0.0
        notes.append("Barrierless step: refined barrier fixed at 0.0 kcal/mol.")
    else:
        refined_barrier_kcal = e_ts_kcal - e_r_kcal
        if refined_barrier_kcal < 0.0:
            notes.append(
                f"Refined SP barrier is negative ({refined_barrier_kcal:.2f} kcal/mol); "
                "TS geometry may lie below the draft reactant complex on the refined PES."
            )

    delta_vs_draft_kcal = refined_barrier_kcal - float(draft_barrier_kcal)
    notes.append(
        f"Completed 3-point single-point refinement (R, TS, P) with {refined_method} "
        f"(ΔEa vs draft: {delta_vs_draft_kcal:+.2f} kcal/mol; draft ΔE: {float(draft_rxn_energy_kcal):.2f} -> "
        f"{refined_rxn_energy_kcal:.2f} kcal/mol)."
    )

    return {
        "refined": True,
        "draft_method": str(draft_method),
        "refined_method": refined_method,
        "estimated_mae_kcal": estimate_method_mae(refined_method),
        "e_r_refined_kcal": round(float(e_r_kcal), 6),
        "e_ts_refined_kcal": round(float(e_ts_kcal), 6),
        "e_p_refined_kcal": round(float(e_p_kcal), 6),
        "refined_barrier_kcal": round(float(refined_barrier_kcal), 6),
        "refined_reaction_energy_kcal": round(float(refined_rxn_energy_kcal), 6),
        "delta_vs_draft_kcal": round(float(delta_vs_draft_kcal), 6),
        "notes": notes,
    }
