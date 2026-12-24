"""Core simulation pipeline orchestrator emitting real Redis/SSE progress events."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np
from ase import Atoms

from backend.api.cache import JobStore
from backend.api.schemas import ElementaryStep, SimulationResult
from backend.chem.bond_tracker import smooth_trajectory_spline, track_trajectory_bonds
from backend.chem.calculators import (
    EV_TO_KCAL,
    apply_single_point_solvation,
    build_calculator_bundle,
)
from backend.chem.gatekeeper import GatekeeperError, validate_reaction_step
from backend.chem.mapping_3d import AtomMappingError, assemble_aligned_complexes
from backend.chem.ts_refine_irc import run_bidirectional_irc
from backend.chem.ts_router import find_and_verify_ts
from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)


def run_simulation_pipeline(
    step: ElementaryStep,
    *,
    reaction_name: str,
    cache_key: str,
    settings: Settings | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
    fast_lane_adapter: Any = None,
) -> dict[str, Any]:
    """Execute the full BondBreak v6.1 computational chemistry pipeline for ONE elementary step."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    emit = progress_cb or (lambda stage, pct, msg: None)
    warnings: list[str] = []

    # 1. Zero-GPU RDKit Gatekeeper safety check (defense-in-depth inside worker)
    emit("gatekeeper", 8, "Validating stoichiometry, charge, parity, and resource limits...")
    gk = validate_reaction_step(
        step.reactant_smiles,
        step.product_smiles,
        total_charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        settings=cfg,
        raise_on_fail=True,
    )
    warnings.extend(gk.warnings)

    # 2. Atom Mapping (RXNMapper -> RDKit MCS/AAM) + ETKDGv3/MMFF94 3D + Docking + Kabsch Align
    emit("mapping_3d", 20, "Mapping reaction atoms and building Kabsch-aligned 3D complexes (ETKDGv3 + MMFF94)...")
    complex3d = assemble_aligned_complexes(
        gk.canonical_reactant_smiles,
        gk.canonical_product_smiles,
        dock_distance=3.2,
        min_confidence=cfg.mapping_min_confidence,
    )

    # 3. Physics-Aware Solvation Routing & Calculator Setup
    emit("calculator", 32, f"Configuring MLIP & solvation routing (solvent={step.solvent}, ionic={step.is_ionic})...")
    calc_bundle = build_calculator_bundle(
        charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        solvent=step.solvent,
        is_ionic=(step.is_ionic or step.total_charge != 0),
        r_pos=complex3d.reactant_positions,
        p_pos=complex3d.product_positions,
        settings=cfg,
    )
    active_calc = calc_bundle["calculator"]
    gas_calc = calc_bundle["gas_calculator"]
    solv_mode = calc_bundle["solvation_mode"]
    calc_used = calc_bundle["calculator_used"]

    # 4. Hybrid TS Engine (Fast Lane -> Sella -> Freq Check -> automatic Fallback CI-NEB -> Sella -> Freq Check)
    ts_outcome = find_and_verify_ts(
        symbols=complex3d.symbols,
        reactant_pos=complex3d.reactant_positions,
        product_pos=complex3d.product_positions,
        calc=active_calc,
        charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        is_unimolecular=gk.is_unimolecular,
        reactant_smiles=gk.canonical_reactant_smiles,
        product_smiles=gk.canonical_product_smiles,
        fast_lane_adapter=fast_lane_adapter,
        settings=cfg,
        progress_cb=emit,
    )
    if ts_outcome.fallback_reason:
        warnings.append(ts_outcome.fallback_reason)
    if not ts_outcome.freq_report.verified_ts:
        warnings.append(f"TS frequency warning: {ts_outcome.freq_report.reason}")

    # 5. Bidirectional IRC along verified imaginary vibrational mode
    emit("irc", 80, "Integrating bidirectional IRC (+mode / -mode) and verifying endpoints...")
    imag_mode = ts_outcome.imag_mode_cart
    if imag_mode is None:
        # Fallback direction along R -> P only if Hessian returned no significant imaginary mode
        vec = complex3d.product_positions - complex3d.reactant_positions
        norm = float(np.linalg.norm(vec))
        imag_mode = vec / norm if norm > 1e-12 else vec
        warnings.append("Used R->P tangent vector for IRC because Hessian verification did not yield a mode > 50 cm^-1.")

    raw_frames, raw_active_e, raw_arc, raw_ts_idx, ep_check = run_bidirectional_irc(
        ts_outcome.ts_atoms,
        active_calc,
        imag_mode,
        charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        r_mol_h=complex3d.r_mol_h,
        p_mol_h=complex3d.p_mol_h,
    )
    if not ep_check.verified:
        warnings.append(ep_check.details)

    # 6. Compute aligned gas-phase vs solvated energies per frame
    emit("solvation_sp", 88, "Computing gas-phase and xTB-ALPB solvation energies along IRC...")
    if solv_mode == "gas_plus_sp_alpb":
        energies_gas_ev = raw_active_e
        energies_solv_ev = apply_single_point_solvation(
            complex3d.symbols,
            raw_frames,
            energies_gas_ev,
            calc_bundle.get("sp_solv_calculator"),
            calc_bundle.get("sp_gas_calculator"),
            step.total_charge,
            step.spin_multiplicity,
        )
    elif solv_mode in ("delta_solvation", "alpb_xtb_fallback"):
        # Active IRC already ran on Delta-Solvation surface; evaluate gas reference cleanly
        energies_solv_ev = raw_active_e
        energies_gas_ev = []
        for pos in raw_frames:
            ag = Atoms(symbols=complex3d.symbols, positions=pos)
            ag.info["charge"] = int(step.total_charge)
            ag.info["spin"] = int(step.spin_multiplicity)
            ag.calc = gas_calc
            energies_gas_ev.append(float(ag.get_potential_energy()))
    else:
        energies_gas_ev = raw_active_e
        energies_solv_ev = list(raw_active_e)

    # 7. Cubic-spline trajectory smoothing preserving endpoints and TS peak
    emit("smoothing", 93, "Spline-smoothing trajectory and computing Alvarez dual-threshold bonds...")
    frames, e_gas_smooth, e_solv_smooth, arc_smooth, ts_idx = smooth_trajectory_spline(
        raw_frames,
        energies_gas_ev,
        energies_solv_ev,
        raw_arc,
        raw_ts_idx,
        target_frames=41,
    )

    # 8. Dual-threshold Alvarez covalent radii bond tracking
    bonds_v2, bonds_legacy = track_trajectory_bonds(
        complex3d.symbols,
        frames,
        ref_orders_r=complex3d.reference_bond_orders_r,
        ref_orders_p=complex3d.reference_bond_orders_p,
    )

    # Relative energies anchored at reactant frame = 0.0
    g0 = e_gas_smooth[0]
    s0 = e_solv_smooth[0]
    rel_gas_ev = [round(e - g0, 6) for e in e_gas_smooth]
    rel_solv_ev = [round(e - s0, 6) for e in e_solv_smooth]
    rel_gas_kcal = [round(e * EV_TO_KCAL, 3) for e in rel_gas_ev]
    rel_solv_kcal = [round(e * EV_TO_KCAL, 3) for e in rel_solv_ev]

    preferred_ev = rel_solv_ev if solv_mode != "gas_only" else rel_gas_ev
    preferred_kcal = rel_solv_kcal if solv_mode != "gas_only" else rel_gas_kcal
    barrier_ev = round(max(preferred_ev) - preferred_ev[0], 4)
    barrier_kcal = round(max(preferred_kcal) - preferred_kcal[0], 2)
    rxn_energy_kcal = round(preferred_kcal[-1] - preferred_kcal[0], 2)

    result = SimulationResult(
        pipeline_version=cfg.pipeline_version,
        cache_key=cache_key,
        cache_hit=False,
        reaction_name=reaction_name,
        step_name=step.name,
        step_index=step.step_index,
        reaction_class=step.reaction_class,
        is_ionic=(step.is_ionic or step.total_charge != 0),
        solvent=step.solvent,
        total_charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        canonical_reactant_smiles=gk.canonical_reactant_smiles,
        canonical_product_smiles=gk.canonical_product_smiles,
        lane_used=ts_outcome.lane_used,  # type: ignore[arg-type]
        fast_lane_model=ts_outcome.fast_lane_model,
        fallback_reason=ts_outcome.fallback_reason,
        solvation_mode=solv_mode,  # type: ignore[arg-type]
        calculator_used=calc_used,
        mapping_method=complex3d.mapping_method,
        mapping_confidence=complex3d.mapping_confidence,
        atom_map=complex3d.atom_map,
        symbols=complex3d.symbols,
        frames=[[[round(float(c), 5) for c in atom_xyz] for atom_xyz in frame] for frame in frames],
        frame_count=len(frames),
        ts_frame_index=ts_idx,
        irc_arc_length=[round(float(a), 4) for a in arc_smooth],
        energies_gas_ev=rel_gas_ev,
        energies_solvated_ev=rel_solv_ev,
        energies_gas_kcal=rel_gas_kcal,
        energies_solvated_kcal=rel_solv_kcal,
        energies=preferred_ev,
        barrier_ev=barrier_ev,
        barrier_kcal=barrier_kcal,
        reaction_energy_kcal=rxn_energy_kcal,
        frequency_report=ts_outcome.freq_report,
        endpoint_check=ep_check,
        bonds_v2=bonds_v2,
        bonds=bonds_legacy,
        warnings=warnings,
        parsed={
            "reactants": gk.canonical_reactant_smiles.split("."),
            "products": gk.canonical_product_smiles.split("."),
            "reaction_class": step.reaction_class,
            "is_ionic": step.is_ionic or step.total_charge != 0,
        },
        compute_time_s=round(time.perf_counter() - t0, 3),
    )
    return result.model_dump()


def execute_job_with_store(
    store: JobStore,
    job_id: str,
    step_dict: dict[str, Any],
    *,
    reaction_name: str,
    cache_key: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run a queued simulation job and persist every lifecycle transition & SSE event in Redis."""
    store.dequeue_job(job_id)
    step = ElementaryStep.model_validate(step_dict)

    def _emit(stage: str, pct: int, message: str) -> None:
        store.append_event(
            job_id,
            stage=stage,
            pct=pct,
            status="running",
            message=message,
            queue_position=0,
        )

    _emit("starting", 3, "GPU worker picked up job; initializing pipeline...")

    try:
        result = run_simulation_pipeline(
            step,
            reaction_name=reaction_name,
            cache_key=cache_key,
            settings=settings,
            progress_cb=_emit,
        )
        store.complete_job(job_id, result, cache_key=cache_key)
        return result
    except GatekeeperError as exc:
        logger.warning("Job %s rejected by gatekeeper: %s", job_id, exc)
        store.fail_job(job_id, str(exc), error_code=exc.error_code)
        raise
    except AtomMappingError as exc:
        logger.warning("Job %s failed atom mapping: %s", job_id, exc)
        store.fail_job(job_id, str(exc), error_code=exc.error_code)
        raise
    except Exception as exc:
        logger.exception("Job %s failed unexpectedly", job_id)
        store.fail_job(job_id, str(exc), error_code="SIMULATION_ERROR")
        raise
