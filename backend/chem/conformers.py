"""Conformer-aware transition-state seeding and Boltzmann selectivity ranking.

Generates deterministic, clash-filtered reactive TS guess geometries (linear
interpolation anchors plus Rodrigues dihedral/out-of-plane perturbations),
optionally applies gentle restrained BFGS relaxation, and ranks candidates
using overflow-safe Boltzmann populations at arbitrary temperature.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import BFGS
from rdkit import Chem

from backend.chem.calculators import EV_TO_KCAL
from backend.chem.thermochemistry import R_GAS_KCAL
from backend.chem.ts_refine_irc import RestrainedBondCalculator

logger = logging.getLogger(__name__)

DEFAULT_TEMPERATURE_K: float = 298.15
MIN_PAIRWISE_DIST_ANG: float = 0.65
MIN_UNIMOLECULAR_HEAVY_ATOMS: int = 5

# Lowercase substrings/tokens for reaction classes where conformers/stereoselectivity matter.
_CONFORMER_CLASS_SUBSTRINGS: tuple[str, ...] = (
    "cope",
    "claisen",
    "diels",
    "da_",
    "pericyclic",
    "cycloaddition",
    "rearrangement",
    "sigmatropic",
    "electrocycl",
)
_E2_PATTERN = re.compile(r"(?:^|[^a-z0-9])e2(?:$|[^a-z0-9])")
_SKIP_CLASS_SUBSTRINGS: tuple[str, ...] = ("barrierless",)


def _attach_calc(atoms: Atoms, calc: Any, charge: int, spin_multiplicity: int) -> Atoms:
    work = atoms.copy()
    work.info["charge"] = int(charge)
    work.info["spin"] = int(spin_multiplicity)
    work.calc = calc
    return work


def _min_pairwise_distance(positions: np.ndarray) -> float:
    """Return minimum interatomic distance in Å (inf if fewer than 2 atoms)."""
    n = positions.shape[0]
    if n < 2:
        return float("inf")
    diff = positions[:, None, :] - positions[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(n, k=1)
    return float(np.min(dist[iu]))


def _rodrigues_rotate(vectors: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate row vectors (N, 3) around a unit/nonzero axis by angle_rad."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-10 or abs(angle_rad) < 1e-12:
        return vectors.copy()
    k = axis / norm
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    cross = np.cross(k[None, :], vectors)
    dot = np.sum(vectors * k[None, :], axis=-1, keepdims=True)
    return vectors * cos_a + cross * sin_a + k[None, :] * dot * (1.0 - cos_a)


def _orthogonal_unit_vector(vec: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector orthogonal to vec."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-10:
        return np.array([0.0, 1.0, 0.0], dtype=float)
    u = vec / norm
    basis = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    dots = np.abs(basis @ u)
    ref = basis[int(np.argmin(dots))]
    perp = np.cross(u, ref)
    perp_norm = float(np.linalg.norm(perp))
    if perp_norm < 1e-10:
        return np.array([0.0, 1.0, 0.0], dtype=float)
    return perp / perp_norm


def _count_heavy_atoms(smiles: str) -> int:
    """Count heavy (non-hydrogen) atoms across all fragments in a SMILES string."""
    if not smiles or not smiles.strip():
        return 0
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is not None:
        return int(mol.GetNumHeavyAtoms())
    # Fallback heuristic if SMILES cannot be parsed cleanly.
    cleaned = re.sub(r"\[[^\]]*\]", "X", smiles)
    return sum(1 for ch in cleaned if ch in "BCNOPSFIKXcnops")


def compute_boltzmann_selectivity(
    candidates: list[dict[str, Any]],
    *,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> list[dict[str, Any]]:
    """Rank conformer candidates by relative energy and Boltzmann population.

    Each input candidate dict must contain ``label`` (str) and ``energy_kcal``
    (float); optional keys (such as ``coords`` or ``is_verified``) are copied
    through unchanged. Returns a new list sorted from lowest to highest energy
    with ``rel_energy_kcal`` (3 dp), ``ddg_kcal`` (2 dp), and overflow-safe
    ``population_pct`` (1 dp, normalized to 100%).
    """
    if temperature_k <= 0.0 or not math.isfinite(temperature_k):
        raise ValueError(f"temperature_k must be a positive finite number, got {temperature_k!r}")

    valid: list[tuple[float, str, dict[str, Any]]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        raw_e = item.get("energy_kcal")
        if raw_e is None:
            continue
        try:
            energy = float(raw_e)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(energy):
            continue
        label = str(item.get("label", "conformer"))
        valid.append((energy, label, item))

    if not valid:
        return []

    valid.sort(key=lambda t: (t[0], t[1]))
    min_energy = valid[0][0]
    rt_kcal = R_GAS_KCAL * float(temperature_k)

    raw_weights: list[float] = []
    rel_energies: list[float] = []
    for energy, _label, _item in valid:
        rel_e = energy - min_energy
        rel_energies.append(rel_e)
        exponent = -rel_e / rt_kcal
        # Overflow- and underflow-safe since exponent <= 0 always.
        weight = 0.0 if exponent < -700.0 else math.exp(exponent)
        raw_weights.append(weight)

    total_weight = sum(raw_weights)
    if total_weight <= 0.0 or not math.isfinite(total_weight):
        total_weight = 1.0

    ranked: list[dict[str, Any]] = []
    for (_energy, label, orig), rel_e, weight in zip(valid, rel_energies, raw_weights):
        entry = dict(orig)
        entry["label"] = label
        entry["energy_kcal"] = float(orig["energy_kcal"])
        rel_rounded = round(rel_e, 3)
        ddg_rounded = round(rel_e, 2)
        # Avoid negative zero (-0.0) in serialized JSON output.
        entry["rel_energy_kcal"] = 0.0 if rel_rounded == 0.0 else rel_rounded
        entry["ddg_kcal"] = 0.0 if ddg_rounded == 0.0 else ddg_rounded
        entry["population_pct"] = round(100.0 * weight / total_weight, 1)
        ranked.append(entry)

    return ranked


def should_run_conformer_search(
    *,
    reaction_class: str,
    reactant_smiles: str,
    is_unimolecular: bool,
) -> bool:
    """Decide whether a reaction merits conformer-aware TS seeding.

    Returns True for cyclic, pericyclic, rearrangement, sigmatropic, and E2
    classes, or unimolecular reactions with at least 5 heavy atoms. Returns
    False for barrierless steps and trivial single-center reactions (e.g. SN2,
    HCN/HNC isomerization) to keep CPU latency fast.
    """
    rc = (reaction_class or "").strip().lower()
    if any(tok in rc for tok in _SKIP_CLASS_SUBSTRINGS):
        return False
    if any(tok in rc for tok in _CONFORMER_CLASS_SUBSTRINGS) or _E2_PATTERN.search(rc):
        return True
    if is_unimolecular:
        return _count_heavy_atoms(reactant_smiles) >= MIN_UNIMOLECULAR_HEAVY_ATOMS
    return False


def _compute_reactive_frame(
    mid_pos: np.ndarray,
    disp: np.ndarray,
    reacting_bonds: list[tuple[int, int]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (origin, u_axis, u_perp, u_normal) defining the reactive geometry frame."""
    n = mid_pos.shape[0]
    valid_bonds = [
        (int(i), int(j))
        for i, j in (reacting_bonds or [])
        if 0 <= int(i) < n and 0 <= int(j) < n and int(i) != int(j)
    ]

    if valid_bonds:
        a, b = valid_bonds[0]
        origin = 0.5 * (mid_pos[a] + mid_pos[b])
        vec = mid_pos[b] - mid_pos[a]
    else:
        origin = np.mean(mid_pos, axis=0)
        disp_norms = np.linalg.norm(disp, axis=-1)
        idx = int(np.argmax(disp_norms)) if n > 0 else 0
        if n > 0 and disp_norms[idx] > 1e-6:
            vec = disp[idx]
        else:
            centered = mid_pos - origin
            if n >= 2:
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                vec = vh[0]
            else:
                vec = np.array([1.0, 0.0, 0.0], dtype=float)

    norm_v = float(np.linalg.norm(vec))
    u_axis = vec / norm_v if norm_v > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=float)

    if n >= 3:
        centered = mid_pos - np.mean(mid_pos, axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        # Make u_normal orthogonal to u_axis.
        normal = normal - float(np.dot(normal, u_axis)) * u_axis
        norm_n = float(np.linalg.norm(normal))
        u_normal = normal / norm_n if norm_n > 1e-6 else _orthogonal_unit_vector(u_axis)
    else:
        u_normal = _orthogonal_unit_vector(u_axis)

    u_perp = np.cross(u_normal, u_axis)
    norm_p = float(np.linalg.norm(u_perp))
    u_perp = u_perp / norm_p if norm_p > 1e-6 else _orthogonal_unit_vector(u_axis)

    return origin, u_axis, u_perp, u_normal


def _apply_torsion_twist(
    mid_pos: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
    angle_rad: float,
    *,
    symmetric: bool = False,
) -> np.ndarray:
    """Apply a smooth Rodrigues rotation about ``axis`` across the two molecular halves.

    Using a smooth ``tanh`` ramp along ``axis`` avoids shearing bonded atoms
    near the pivot plane while generating diverse chair/boat/endo/exo guesses.
    """
    rel = mid_pos - origin
    proj = rel @ axis
    span = float(np.max(np.abs(proj))) if proj.size else 1.0
    scale = max(0.35, 0.35 * span)
    out = mid_pos.copy()
    for idx in range(mid_pos.shape[0]):
        weight = math.tanh(float(proj[idx]) / scale)
        if symmetric:
            # Both ends fold toward the same side (boat-like).
            theta = angle_rad * abs(weight)
        else:
            # Opposite ends twist/pucker antisymmetrically (chair-like / torsion).
            theta = angle_rad * weight
        if abs(theta) > 1e-6:
            out[idx] = origin + _rodrigues_rotate(rel[idx : idx + 1], axis, theta)[0]
    return out


def generate_conformer_seeds(
    *,
    symbols: list[str],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    reacting_bonds: list[tuple[int, int]] | None = None,
    max_seeds: int = 5,
    seed_base: int = 42,
) -> list[dict[str, Any]]:
    """Generate deterministic, clash-filtered TS guess geometries.

    Always includes ``"baseline_mid"`` (``0.45*r_pos + 0.55*p_pos``) followed by
    ``"early_ts"`` (``0.60*r_pos + 0.40*p_pos``), ``"late_ts"``
    (``0.30*r_pos + 0.70*p_pos``), and Rodrigues-rotated reactive conformer
    perturbations (``"chair_like"``, ``"boat_like"``, ``"endo_twist"``,
    ``"exo_twist"``, and extra twists if ``max_seeds`` exceeds 7). Any seed
    beyond ``"baseline_mid"`` with minimum pairwise distance < 0.65 Å is
    filtered out.
    """
    n_atoms = len(symbols)
    r_arr = np.asarray(r_pos, dtype=float)
    p_arr = np.asarray(p_pos, dtype=float)
    if r_arr.shape != (n_atoms, 3) or p_arr.shape != (n_atoms, 3):
        raise ValueError(
            f"Expected r_pos and p_pos with shape ({n_atoms}, 3), got {r_arr.shape} and {p_arr.shape}"
        )
    if max_seeds <= 0 or n_atoms == 0:
        return []

    mid_pos = 0.45 * r_arr + 0.55 * p_arr
    early_pos = 0.60 * r_arr + 0.40 * p_arr
    late_pos = 0.30 * r_arr + 0.70 * p_arr

    seeds: list[dict[str, Any]] = [{"label": "baseline_mid", "positions": mid_pos.copy()}]
    if max_seeds == 1:
        return seeds

    candidates: list[tuple[str, np.ndarray]] = [
        ("early_ts", early_pos),
        ("late_ts", late_pos),
    ]

    if n_atoms >= 3:
        origin, u_axis, u_perp, u_normal = _compute_reactive_frame(
            mid_pos, p_arr - r_arr, reacting_bonds
        )
        rng = np.random.default_rng(int(seed_base))
        jitter = rng.uniform(-0.04, 0.04, size=8)

        # Out-of-plane puckering (chair vs boat) and axial twists (endo vs exo).
        candidates.extend(
            [
                (
                    "chair_like",
                    _apply_torsion_twist(
                        mid_pos, origin, u_perp, 0.35 + float(jitter[0]), symmetric=False
                    ),
                ),
                (
                    "boat_like",
                    _apply_torsion_twist(
                        mid_pos, origin, u_perp, 0.35 + float(jitter[1]), symmetric=True
                    ),
                ),
                (
                    "endo_twist",
                    _apply_torsion_twist(
                        mid_pos, origin, u_axis, 0.42 + float(jitter[2]), symmetric=False
                    ),
                ),
                (
                    "exo_twist",
                    _apply_torsion_twist(
                        mid_pos, origin, u_axis, -0.42 + float(jitter[3]), symmetric=False
                    ),
                ),
                (
                    "normal_twist_pos",
                    _apply_torsion_twist(
                        mid_pos, origin, u_normal, 0.30 + float(jitter[4]), symmetric=False
                    ),
                ),
                (
                    "normal_twist_neg",
                    _apply_torsion_twist(
                        mid_pos, origin, u_normal, -0.30 + float(jitter[5]), symmetric=False
                    ),
                ),
                (
                    "chair_alt",
                    _apply_torsion_twist(
                        mid_pos, origin, u_perp, -0.35 + float(jitter[6]), symmetric=False
                    ),
                ),
                (
                    "boat_alt",
                    _apply_torsion_twist(
                        mid_pos, origin, u_perp, -0.35 + float(jitter[7]), symmetric=True
                    ),
                ),
            ]
        )

    for label, pos in candidates:
        if len(seeds) >= max_seeds:
            break
        if not np.all(np.isfinite(pos)):
            continue
        if _min_pairwise_distance(pos) < MIN_PAIRWISE_DIST_ANG:
            continue
        seeds.append({"label": label, "positions": pos.copy()})

    return seeds


def _build_restraints(
    positions: np.ndarray,
    reacting_bonds: list[tuple[int, int]] | None,
) -> list[tuple[int, int, float]]:
    n_atoms = positions.shape[0]
    restraints: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for pair in reacting_bonds or []:
        i, j = int(pair[0]), int(pair[1])
        if i == j or not (0 <= i < n_atoms and 0 <= j < n_atoms):
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        d0 = float(np.linalg.norm(positions[j] - positions[i]))
        if d0 > 1e-6:
            restraints.append((key[0], key[1], d0))
    return restraints


def _format_selectivity_summary(ranked: list[dict[str, Any]]) -> str:
    if not ranked:
        return "No conformer seeds evaluated successfully"
    best = ranked[0]
    if len(ranked) == 1:
        return f"{best['label']} ({best['population_pct']:.1f}%)"
    second = ranked[1]
    return (
        f"{best['label']} ({best['population_pct']:.1f}%) vs "
        f"{second['label']} (+{second['ddg_kcal']:.2f} kcal/mol)"
    )


def pick_best_conformer_seed(
    *,
    symbols: list[str],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    calc: Any,
    charge: int,
    spin_multiplicity: int,
    reacting_bonds: list[tuple[int, int]] | None = None,
    max_seeds: int = 4,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
    relax_steps: int = 12,
    seed_base: int = 42,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Evaluate conformer seeds and return ``(best_positions, selectivity_report)``.

    When ``reacting_bonds`` is provided and ``relax_steps > 0``, each seed is
    lightly relaxed using ``RestrainedBondCalculator`` + ``BFGS(fmax=0.15)``
    before evaluating its unrestrained energy on ``calc``. Failed seed
    evaluations are skipped gracefully.
    """
    seeds = generate_conformer_seeds(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        reacting_bonds=reacting_bonds,
        max_seeds=max_seeds,
        seed_base=seed_base,
    )

    evaluated: list[dict[str, Any]] = []
    for seed in seeds:
        label = seed["label"]
        pos = np.asarray(seed["positions"], dtype=float).copy()
        try:
            atoms = _attach_calc(Atoms(symbols=symbols, positions=pos), calc, charge, spin_multiplicity)
            restraints = _build_restraints(pos, reacting_bonds) if relax_steps > 0 else []
            if restraints:
                restrained_calc = RestrainedBondCalculator(calc, restraints, k_spring=8.0)
                work = _attach_calc(atoms, restrained_calc, charge, spin_multiplicity)
                opt = BFGS(work, logfile=None)
                opt.run(fmax=0.15, steps=int(relax_steps))
                final_pos = work.get_positions().copy()
                # Evaluate true unrestrained PES energy for unbiased Boltzmann ranking.
                eval_atoms = _attach_calc(
                    Atoms(symbols=symbols, positions=final_pos), calc, charge, spin_multiplicity
                )
                energy_ev = float(eval_atoms.get_potential_energy())
            else:
                final_pos = pos
                energy_ev = float(atoms.get_potential_energy())

            energy_kcal = energy_ev * EV_TO_KCAL
            if not math.isfinite(energy_kcal):
                logger.warning("Skipping conformer seed %s: non-finite energy %r", label, energy_kcal)
                continue

            evaluated.append(
                {
                    "label": label,
                    "energy_kcal": energy_kcal,
                    "coords": final_pos,
                }
            )
        except Exception as exc:
            logger.warning("Conformer seed %s failed evaluation: %s", label, exc)
            continue

    ranked = compute_boltzmann_selectivity(evaluated, temperature_k=temperature_k)
    if not ranked:
        report: dict[str, Any] = {
            "temperature_k": float(temperature_k),
            "best_label": "none",
            "best_ddg_kcal": 0.0,
            "n_candidates": 0,
            "summary": _format_selectivity_summary([]),
            "candidates": [],
        }
        return None, report

    best_positions = np.asarray(ranked[0]["coords"], dtype=float).copy()
    clean_candidates = [
        {
            "label": str(c["label"]),
            "rel_energy_kcal": float(c["rel_energy_kcal"]),
            "ddg_kcal": float(c["ddg_kcal"]),
            "population_pct": float(c["population_pct"]),
        }
        for c in ranked
    ]

    report = {
        "temperature_k": float(temperature_k),
        "best_label": clean_candidates[0]["label"],
        "best_ddg_kcal": float(clean_candidates[0]["ddg_kcal"]),
        "n_candidates": len(clean_candidates),
        "summary": _format_selectivity_summary(clean_candidates),
        "candidates": clean_candidates,
    }
    return best_positions, report


def rank_conformer_seeds(
    *,
    symbols: list[str],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    calc: Any,
    charge: int,
    spin_multiplicity: int,
    reacting_bonds: list[tuple[int, int]] | None = None,
    max_seeds: int = 4,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
    relax_steps: int = 12,
) -> dict[str, Any]:
    """Evaluate conformer seeds and return a JSON-serializable ``SelectivityReport`` dict."""
    _best_pos, report = pick_best_conformer_seed(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        calc=calc,
        charge=charge,
        spin_multiplicity=spin_multiplicity,
        reacting_bonds=reacting_bonds,
        max_seeds=max_seeds,
        temperature_k=temperature_k,
        relax_steps=relax_steps,
    )
    return report
