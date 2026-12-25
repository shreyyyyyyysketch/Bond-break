"""Pure-Python / NumPy / SciPy IRC trajectory diagnostics and validation tiering.

Provides self-contained, JSON-serializable diagnostic helpers with zero
coupling to API schema models so worker pipelines, verification code, and
benchmark harnesses can import them directly.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

# Alvarez (2008), Dalton Trans., 2832-2838 — covalent radii in Angstroms.
# Mirrors backend.chem.bond_tracker.ALVAREZ_RADII without importing API schemas.
ALVAREZ_RADII: dict[str, float] = {
    "H": 0.31,
    "He": 0.28,
    "Li": 1.28,
    "Be": 0.96,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Ne": 0.58,
    "Na": 1.66,
    "Mg": 1.41,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Ar": 1.06,
    "K": 2.03,
    "Ca": 1.76,
    "Sc": 1.70,
    "Ti": 1.60,
    "V": 1.53,
    "Cr": 1.39,
    "Mn": 1.39,
    "Fe": 1.32,
    "Co": 1.26,
    "Ni": 1.24,
    "Cu": 1.32,
    "Zn": 1.22,
    "Ga": 1.22,
    "Ge": 1.20,
    "As": 1.19,
    "Se": 1.20,
    "Br": 1.20,
    "Kr": 1.16,
    "I": 1.39,
    "Pt": 1.36,
    "Au": 1.36,
    "Pd": 1.39,
}

COVALENT_BOND_SCALE = 1.32
_MIN_REACTING_DELTA_ANG = 0.35
_MIN_COUPLED_STRETCH_ANG = 0.20

_NUM_PATTERN = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_ENERGY_KV_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:energy|e)\s*[=:]\s*({_NUM_PATTERN})",
    re.IGNORECASE,
)
_ENERGY_UNIT_RE = re.compile(
    rf"({_NUM_PATTERN})\s*(?:kcal/mol|kcal|eV|hartree|ha)\b",
    re.IGNORECASE,
)
_PURE_NUM_RE = re.compile(rf"^{_NUM_PATTERN}$")


def _covalent_radius(symbol: str) -> float:
    return ALVAREZ_RADII.get(symbol.strip().capitalize(), 0.77)


def _edge_label(symbols: list[str], i: int, j: int) -> str:
    return f"{symbols[i]}{i}-{symbols[j]}{j}"


def _extract_comment_energy(comment: str) -> float:
    """Extract an optional energy token from an XYZ comment line, defaulting to 0.0."""
    text = comment.strip()
    if not text:
        return 0.0
    m = _ENERGY_KV_RE.search(text)
    if m:
        return float(m.group(1))
    m = _ENERGY_UNIT_RE.search(text)
    if m:
        return float(m.group(1))
    if _PURE_NUM_RE.match(text):
        return float(text)
    return 0.0


def _count_connected_components(n_atoms: int, adj: np.ndarray) -> int:
    """Count connected components in an undirected boolean adjacency matrix."""
    if n_atoms == 0:
        return 0
    visited = [False] * n_atoms
    components = 0
    for start in range(n_atoms):
        if visited[start]:
            continue
        components += 1
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            for nbr in np.flatnonzero(adj[node]):
                idx = int(nbr)
                if not visited[idx]:
                    visited[idx] = True
                    stack.append(idx)
    return components


def _build_pair_record(
    symbols: list[str],
    dists: np.ndarray,
    i: int,
    j: int,
    ts_idx: int,
) -> dict[str, Any]:
    series = dists[:, i, j]
    r_start = float(series[0])
    r_ts = float(series[ts_idx])
    r_end = float(series[-1])
    delta_r = float(np.max(series) - np.min(series))
    return {
        "i": i,
        "j": j,
        "label": _edge_label(symbols, i, j),
        "r_start_ang": round(r_start, 4),
        "r_ts_ang": round(r_ts, 4),
        "r_end_ang": round(r_end, 4),
        "delta_r_ang": round(delta_r, 4),
    }


def _dedupe_flags(flags: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def parse_xyz_trajectory(xyz_text: str) -> tuple[list[str], list[np.ndarray], list[float]]:
    """Parse multi-frame `.xyz` trajectory text into symbols, coordinate frames, and energies.

    Comment lines are scanned for `E=...`, `energy=...`, or a numeric value with
    `kcal/mol`, `kcal`, `eV`, `ha`, or `hartree` units (or a bare numeric line).
    If no energy token is found, `0.0` is recorded for that frame.
    """
    lines = xyz_text.splitlines()
    symbols: list[str] = []
    frames: list[np.ndarray] = []
    energies: list[float] = []

    idx = 0
    total = len(lines)
    while idx < total:
        raw = lines[idx].strip()
        if not raw:
            idx += 1
            continue
        try:
            n_atoms = int(raw)
        except ValueError as exc:
            raise ValueError(f"Expected atom count integer on line {idx + 1}, got {raw!r}.") from exc
        if n_atoms <= 0:
            raise ValueError(f"Atom count must be positive on line {idx + 1}, got {n_atoms}.")
        if idx + 1 + n_atoms >= total:
            raise ValueError(
                f"Truncated XYZ frame starting on line {idx + 1}: expected {n_atoms} atom lines."
            )

        comment = lines[idx + 1]
        energy = _extract_comment_energy(comment)

        frame_syms: list[str] = []
        coords = np.zeros((n_atoms, 3), dtype=float)
        for a in range(n_atoms):
            parts = lines[idx + 2 + a].split()
            if len(parts) < 4:
                raise ValueError(f"Malformed XYZ atom line {idx + 3 + a}: {lines[idx + 2 + a]!r}.")
            frame_syms.append(parts[0])
            try:
                coords[a, 0] = float(parts[1])
                coords[a, 1] = float(parts[2])
                coords[a, 2] = float(parts[3])
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric coordinates on XYZ line {idx + 3 + a}: {lines[idx + 2 + a]!r}."
                ) from exc

        if not symbols:
            symbols = frame_syms
        elif len(frame_syms) != len(symbols):
            raise ValueError(
                f"Inconsistent atom count in frame {len(frames)}: got {len(frame_syms)}, expected {len(symbols)}."
            )
        elif frame_syms != symbols:
            raise ValueError(
                f"Inconsistent element ordering in frame {len(frames)}."
            )

        frames.append(coords)
        energies.append(energy)
        idx += 2 + n_atoms

    return symbols, frames, energies


def analyze_trajectory_bonds(
    symbols: list[str],
    frames: list[np.ndarray],
    *,
    reacting_bonds: list[tuple[int, int]] | None = None,
    thresholds_ang: tuple[float, ...] = (1.8, 2.0, 2.2),
    coupled_delta_ang: float = 0.15,
    exclude_reacting_from_coupled: bool = False,
) -> dict[str, Any]:
    """Analyze heavy-atom bond evolution, threshold sensitivity, and coupled stretches."""
    empty_sens = {
        f"{t:.1f}": {"broken": [], "formed": [], "any_change": False}
        for t in thresholds_ang
    }
    n_atoms = len(symbols)
    if n_atoms == 0 or not frames:
        return {
            "no_bond_change": True,
            "max_delta_r_ang": 0.0,
            "max_delta_r_all_ang": 0.0,
            "primary_bond": None,
            "broken_bonds": [],
            "formed_bonds": [],
            "fragment_count_start": 0,
            "fragment_count_end": 0,
            "fragment_count_delta": 0,
            "threshold_sensitivity": empty_sens,
            "coupled_modes": [],
        }

    arr = np.stack([np.asarray(f, dtype=float) for f in frames], axis=0)
    if arr.shape != (len(frames), n_atoms, 3):
        raise ValueError(
            f"Frame shape mismatch: expected ({len(frames)}, {n_atoms}, 3), got {arr.shape}."
        )

    n_frames = arr.shape[0]
    ts_idx = n_frames // 2

    diffs = arr[:, :, None, :] - arr[:, None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)  # (n_frames, n_atoms, n_atoms)

    radii = np.array([_covalent_radius(s) for s in symbols], dtype=float)
    cov_cut = COVALENT_BOND_SCALE * (radii[:, None] + radii[None, :])
    np.fill_diagonal(cov_cut, -1.0)

    adj_start = dists[0] <= cov_cut
    adj_end = dists[-1] <= cov_cut
    frag_start = _count_connected_components(n_atoms, adj_start)
    frag_end = _count_connected_components(n_atoms, adj_end)
    frag_delta = frag_end - frag_start

    heavy_idx = [i for i, s in enumerate(symbols) if s.strip().upper() != "H"]
    analysis_idx = heavy_idx if heavy_idx else list(range(n_atoms))
    heavy_pairs = [
        (analysis_idx[a], analysis_idx[b])
        for a in range(len(analysis_idx))
        for b in range(a + 1, len(analysis_idx))
    ]
    all_pairs = [(i, j) for i in range(n_atoms) for j in range(i + 1, n_atoms)]

    react_pairs: list[tuple[int, int]] = []
    if reacting_bonds:
        seen_r: set[tuple[int, int]] = set()
        for raw_i, raw_j in reacting_bonds:
            i, j = (int(raw_i), int(raw_j)) if raw_i < raw_j else (int(raw_j), int(raw_i))
            if 0 <= i < j < n_atoms and (i, j) not in seen_r:
                seen_r.add((i, j))
                react_pairs.append((i, j))
    react_set = set(react_pairs)

    def _pair_stretch(i: int, j: int) -> float:
        series = dists[:, i, j]
        return float(np.max(series) - np.min(series))

    max_delta_r_all = max((_pair_stretch(i, j) for i, j in all_pairs), default=0.0)
    max_delta_r_heavy = max((_pair_stretch(i, j) for i, j in heavy_pairs), default=0.0)

    # Candidate pairs for primary bond and coupled modes: heavy pairs + any reacting pairs.
    candidate_set = set(heavy_pairs) | react_set
    candidates = sorted(candidate_set)

    primary_pair: tuple[int, int] | None = None
    primary_stretch = -1.0
    for i, j in candidates:
        stretch = _pair_stretch(i, j)
        in_react = (i, j) in react_set
        is_better = False
        if stretch > primary_stretch + 1e-9:
            is_better = True
        elif abs(stretch - primary_stretch) <= 1e-9 and primary_pair is not None:
            if in_react and primary_pair not in react_set:
                is_better = True
        if is_better:
            primary_stretch = stretch
            primary_pair = (i, j)

    primary_bond: dict[str, Any] | None = None
    if primary_pair is not None:
        pi, pj = primary_pair
        pseries = dists[:, pi, pj]
        primary_bond = {
            "i": pi,
            "j": pj,
            "symbols": [symbols[pi], symbols[pj]],
            "r_start_ang": round(float(pseries[0]), 4),
            "r_ts_ang": round(float(pseries[ts_idx]), 4),
            "r_end_ang": round(float(pseries[-1]), 4),
            "delta_r_ang": round(max(0.0, primary_stretch), 4),
        }

    # Heavy-atom broken/formed bonds by covalent-radius cutoff (plus explicit reacting H bonds).
    broken_bonds: list[dict[str, Any]] = []
    formed_bonds: list[dict[str, Any]] = []
    reacting_crossing_ok = False
    for i, j in candidates:
        r0 = float(dists[0, i, j])
        r1 = float(dists[-1, i, j])
        cutoff = float(cov_cut[i, j])
        stretch = _pair_stretch(i, j)
        if r0 <= cutoff < r1:
            broken_bonds.append(_build_pair_record(symbols, dists, i, j, ts_idx))
            if (i, j) in react_set and stretch >= _MIN_REACTING_DELTA_ANG:
                reacting_crossing_ok = True
        elif r1 <= cutoff < r0:
            formed_bonds.append(_build_pair_record(symbols, dists, i, j, ts_idx))
            if (i, j) in react_set and stretch >= _MIN_REACTING_DELTA_ANG:
                reacting_crossing_ok = True

    # Threshold sensitivity on heavy-atom pairs at fixed Å cutoffs.
    threshold_sensitivity: dict[str, dict[str, Any]] = {}
    any_threshold_change = False
    for thresh in thresholds_ang:
        key = f"{thresh:.1f}"
        t_broken: list[dict[str, Any]] = []
        t_formed: list[dict[str, Any]] = []
        for i, j in heavy_pairs:
            r0 = float(dists[0, i, j])
            r1 = float(dists[-1, i, j])
            if r0 <= thresh < r1:
                t_broken.append(_build_pair_record(symbols, dists, i, j, ts_idx))
            elif r1 <= thresh < r0:
                t_formed.append(_build_pair_record(symbols, dists, i, j, ts_idx))
        changed = bool(t_broken or t_formed)
        if changed:
            any_threshold_change = True
        threshold_sensitivity[key] = {
            "broken": t_broken,
            "formed": t_formed,
            "any_change": changed,
        }

    # No-bond-change check: must cross a threshold or covalent cutoff, dissociate/associate,
    # or show a real reacting-bond crossing (including H-only transfers) with delta_r >= 0.35 Å.
    heavy_cov_change = any(
        (float(dists[0, i, j]) <= float(cov_cut[i, j]) < float(dists[-1, i, j]))
        or (float(dists[-1, i, j]) <= float(cov_cut[i, j]) < float(dists[0, i, j]))
        for i, j in heavy_pairs
    )
    no_bond_change = not (
        any_threshold_change or heavy_cov_change or frag_delta != 0 or reacting_crossing_ok
    )

    # Coupled modes: competing heavy/reacting edges whose stretch is within coupled_delta_ang
    # of the primary elongating bond (only when the primary bond genuinely stretches).
    coupled_modes: list[dict[str, Any]] = []
    if primary_pair is not None and primary_stretch >= _MIN_COUPLED_STRETCH_ANG:
        for i, j in candidates:
            if (i, j) == primary_pair:
                continue
            if exclude_reacting_from_coupled and (i, j) in react_set:
                continue
            stretch = _pair_stretch(i, j)
            if stretch >= _MIN_COUPLED_STRETCH_ANG and (primary_stretch - stretch) <= coupled_delta_ang:
                coupled_modes.append(_build_pair_record(symbols, dists, i, j, ts_idx))
        coupled_modes.sort(key=lambda rec: (-rec["delta_r_ang"], rec["i"], rec["j"]))

    return {
        "no_bond_change": no_bond_change,
        "max_delta_r_ang": round(max_delta_r_heavy, 4),
        "max_delta_r_all_ang": round(max_delta_r_all, 4),
        "primary_bond": primary_bond,
        "broken_bonds": broken_bonds,
        "formed_bonds": formed_bonds,
        "fragment_count_start": frag_start,
        "fragment_count_end": frag_end,
        "fragment_count_delta": frag_delta,
        "threshold_sensitivity": threshold_sensitivity,
        "coupled_modes": coupled_modes,
    }


def analyze_energy_sanity(
    energies_gas_kcal: list[float],
    energies_solv_kcal: list[float],
    *,
    solvent: str = "gas",
    solvation_mode: str = "gas_only",
    fragment_count_delta: int = 0,
    charge_r: int | None = None,
    charge_ts: int | None = None,
    charge_p: int | None = None,
    mult_r: int | None = None,
    mult_ts: int | None = None,
    mult_p: int | None = None,
    max_abs_de_kcal: float = 50.0,
    max_step_jump_kcal: float = 12.0,
    max_solvent_shift_kcal: float = 40.0,
) -> dict[str, Any]:
    """Validate IRC energy profiles, step continuity, solvent provenance, and charge/spin consistency."""
    solvent_norm = (solvent or "gas").strip().lower()
    solv_mode_norm = (solvation_mode or "gas_only").strip().lower()
    flags: list[str] = []
    warnings: list[str] = []

    gas = [float(x) for x in energies_gas_kcal]
    solv = [float(x) for x in energies_solv_kcal]

    gas_nonfinite = any(not math.isfinite(x) for x in gas)
    solv_nonfinite = any(not math.isfinite(x) for x in solv)
    unphysical = False
    if gas_nonfinite or solv_nonfinite:
        unphysical = True
        flags.append("unphysical_energy")
        warnings.append("Non-finite energy value detected in IRC trajectory.")

    def _safe_de(vals: list[float]) -> float:
        if len(vals) >= 2 and math.isfinite(vals[0]) and math.isfinite(vals[-1]):
            return vals[-1] - vals[0]
        return 0.0

    def _step_jumps(vals: list[float]) -> list[float]:
        jumps: list[float] = []
        for k in range(len(vals) - 1):
            if math.isfinite(vals[k]) and math.isfinite(vals[k + 1]):
                jumps.append(abs(vals[k + 1] - vals[k]))
        return jumps

    delta_e_gas = _safe_de(gas)
    delta_e_solv = _safe_de(solv)
    gas_jumps = _step_jumps(gas)
    solv_jumps = _step_jumps(solv)
    max_jump_gas = max(gas_jumps, default=0.0)
    max_jump_solv = max(solv_jumps, default=0.0)

    if len(gas) == len(solv) and len(gas) >= 2:
        non_monotone_jumps = sum(
            1
            for k in range(len(gas) - 1)
            if (
                (math.isfinite(gas[k]) and math.isfinite(gas[k + 1]) and abs(gas[k + 1] - gas[k]) > max_step_jump_kcal)
                or (math.isfinite(solv[k]) and math.isfinite(solv[k + 1]) and abs(solv[k + 1] - solv[k]) > max_step_jump_kcal)
            )
        )
    else:
        non_monotone_jumps = sum(1 for j in gas_jumps if j > max_step_jump_kcal) + sum(
            1 for j in solv_jumps if j > max_step_jump_kcal
        )

    shift_vals = [
        abs(s - g)
        for g, s in zip(gas, solv)
        if math.isfinite(g) and math.isfinite(s)
    ]
    max_shift = max(shift_vals, default=0.0)

    is_solvated_run = solvent_norm != "gas" and solv_mode_norm != "gas_only"
    if fragment_count_delta == 0:
        if is_solvated_run:
            if abs(delta_e_solv) > max_abs_de_kcal:
                unphysical = True
                flags.append("unphysical_energy")
                warnings.append(
                    f"Large solvated reaction energy without fragment-count change "
                    f"(ΔE_solv={delta_e_solv:.2f}, ΔE_gas={delta_e_gas:.2f} kcal/mol, "
                    f"limit ±{max_abs_de_kcal:.1f})."
                )
            elif abs(delta_e_gas) > max_abs_de_kcal:
                warnings.append(
                    f"high_gas_de_info: Gas-phase ΔE_gas={delta_e_gas:.2f} kcal/mol exceeds "
                    f"±{max_abs_de_kcal:.1f}, but condensed-phase ΔE_solv={delta_e_solv:.2f} "
                    f"kcal/mol is within limits for '{solvent_norm}' ({solv_mode_norm})."
                )
        elif abs(delta_e_gas) > max_abs_de_kcal or abs(delta_e_solv) > max_abs_de_kcal:
            unphysical = True
            flags.append("unphysical_energy")
            warnings.append(
                f"Large reaction energy without fragment-count change "
                f"(ΔE_gas={delta_e_gas:.2f}, ΔE_solv={delta_e_solv:.2f} kcal/mol, "
                f"limit ±{max_abs_de_kcal:.1f})."
            )

    if max_jump_gas > max_step_jump_kcal or max_jump_solv > max_step_jump_kcal:
        unphysical = True
        flags.extend(["stepped_energy_jump", "unphysical_energy"])
        warnings.append(
            f"Stepped energy discontinuity in IRC profile "
            f"(max jump gas={max_jump_gas:.2f}, solv={max_jump_solv:.2f} kcal/mol, "
            f"limit {max_step_jump_kcal:.1f})."
        )

    if max_shift > max_solvent_shift_kcal:
        flags.append("solvent_shift")
        warnings.append(
            f"Large solvation energy shift ({max_shift:.2f} kcal/mol > {max_solvent_shift_kcal:.1f})."
        )

    reference_mismatch = False
    charges = {c for c in (charge_r, charge_ts, charge_p) if c is not None}
    if len(charges) > 1:
        reference_mismatch = True
        warnings.append(
            f"Total charge mismatch across R/TS/P ({charge_r}, {charge_ts}, {charge_p})."
        )

    mults = {m for m in (mult_r, mult_ts, mult_p) if m is not None}
    if len(mults) > 1:
        reference_mismatch = True
        warnings.append(
            f"Spin multiplicity mismatch across R/TS/P ({mult_r}, {mult_ts}, {mult_p})."
        )

    if solvent_norm != "gas" and solv_mode_norm == "gas_only":
        reference_mismatch = True
        warnings.append(
            f"Requested solvent '{solvent_norm}' but solvation_mode is 'gas_only'."
        )

    if len(gas) != len(solv):
        reference_mismatch = True
        warnings.append(
            f"Gas and solvated energy arrays have different lengths ({len(gas)} vs {len(solv)})."
        )

    if reference_mismatch:
        flags.append("reference_mismatch")

    return {
        "unphysical_energy": unphysical,
        "reference_mismatch": reference_mismatch,
        "reference_consistent": not reference_mismatch,
        "solvent": solvent_norm,
        "solvation_mode": solv_mode_norm,
        "delta_e_gas_kcal": round(delta_e_gas, 4),
        "delta_e_solv_kcal": round(delta_e_solv, 4),
        "max_step_jump_gas_kcal": round(max_jump_gas, 4),
        "max_step_jump_solv_kcal": round(max_jump_solv, 4),
        "max_solvent_shift_kcal": round(max_shift, 4),
        "non_monotone_energy_jumps": non_monotone_jumps,
        "flags": _dedupe_flags(flags),
        "warnings": warnings,
    }


def analyze_irc_smoothness(
    symbols: list[str],
    frames: list[np.ndarray],
    energies_kcal: list[float],
    ts_frame_index: int,
    *,
    imag_mode_cart: np.ndarray | None = None,
    is_barrierless: bool = False,
    max_step_cv: float = 0.75,
    zig_zag_cos_threshold: float = -0.20,
    max_h_oscillation_ang: float = 0.20,
) -> dict[str, Any]:
    """Quantify IRC path smoothness via step CV, displacement reversals, H oscillation, and branch monotonicity."""
    warnings: list[str] = []
    n_frames = len(frames)
    arr = (
        np.stack([np.asarray(f, dtype=float) for f in frames], axis=0)
        if n_frames > 0
        else np.zeros((0, len(symbols), 3), dtype=float)
    )

    step_size_cv = 0.0
    zigzag_pairs: list[list[int]] = []
    h_oscillation_ang = 0.0

    if n_frames >= 2:
        disp = arr[1:] - arr[:-1]  # (n_frames - 1, n_atoms, 3)
        flat_disp = disp.reshape(n_frames - 1, -1)
        norms = np.linalg.norm(flat_disp, axis=1)
        mean_norm = float(np.mean(norms))
        if len(norms) >= 2 and mean_norm > 1e-12:
            step_size_cv = float(np.std(norms) / mean_norm)

        h_indices = [i for i, s in enumerate(symbols) if s.strip().upper() == "H"]
        for k in range(len(flat_disp) - 1):
            n0 = float(norms[k])
            n1 = float(norms[k + 1])
            if n0 > 1e-12 and n1 > 1e-12:
                cos_val = float(np.dot(flat_disp[k], flat_disp[k + 1]) / (n0 * n1))
                cos_val = max(-1.0, min(1.0, cos_val))
                if cos_val < zig_zag_cos_threshold:
                    zigzag_pairs.append([k, k + 1])

            for h_idx in h_indices:
                u = disp[k, h_idx]
                v = disp[k + 1, h_idx]
                if float(np.dot(u, v)) < 0.0:
                    mag = min(float(np.linalg.norm(u)), float(np.linalg.norm(v)))
                    if mag > h_oscillation_ang:
                        h_oscillation_ang = mag
                else:
                    for axis in range(3):
                        if u[axis] * v[axis] < 0.0:
                            mag = min(abs(float(u[axis])), abs(float(v[axis])))
                            if mag > h_oscillation_ang:
                                h_oscillation_ang = mag

    # Count uphill steps moving away from TS along backward and forward branches
    # (or monotonically along the full scan when is_barrierless=True), skipping <0.05 kcal/mol noise.
    _mono_tol = 0.05
    branch_non_monotone_steps = 0
    if energies_kcal:
        e_vals = [float(e) for e in energies_kcal]
        if is_barrierless and len(e_vals) >= 2:
            downhill_fwd = True
            if math.isfinite(e_vals[0]) and math.isfinite(e_vals[-1]):
                downhill_fwd = e_vals[-1] <= e_vals[0]
            for k in range(len(e_vals) - 1):
                if math.isfinite(e_vals[k]) and math.isfinite(e_vals[k + 1]):
                    if downhill_fwd and e_vals[k + 1] > e_vals[k] + _mono_tol:
                        branch_non_monotone_steps += 1
                    elif not downhill_fwd and e_vals[k] > e_vals[k + 1] + _mono_tol:
                        branch_non_monotone_steps += 1
        else:
            ts_idx = max(0, min(int(ts_frame_index), len(e_vals) - 1))
            for k in range(ts_idx, 0, -1):
                if math.isfinite(e_vals[k]) and math.isfinite(e_vals[k - 1]):
                    if e_vals[k - 1] > e_vals[k] + _mono_tol:
                        branch_non_monotone_steps += 1
            for k in range(ts_idx, len(e_vals) - 1):
                if math.isfinite(e_vals[k]) and math.isfinite(e_vals[k + 1]):
                    if e_vals[k + 1] > e_vals[k] + _mono_tol:
                        branch_non_monotone_steps += 1

    # Alignment between TS imaginary mode and initial step away from TS.
    imag_mode_alignment: float | None = None
    if imag_mode_cart is not None and n_frames >= 2:
        mode = np.asarray(imag_mode_cart, dtype=float).reshape(-1)
        expected_len = arr.shape[1] * 3
        mode_norm = float(np.linalg.norm(mode))
        if mode.size == expected_len and mode_norm > 1e-12:
            ts_idx = max(0, min(int(ts_frame_index), n_frames - 1))
            init_step: np.ndarray | None = None
            if ts_idx + 1 < n_frames:
                cand = (arr[ts_idx + 1] - arr[ts_idx]).reshape(-1)
                if float(np.linalg.norm(cand)) > 1e-12:
                    init_step = cand
            if init_step is None and ts_idx - 1 >= 0:
                cand = (arr[ts_idx - 1] - arr[ts_idx]).reshape(-1)
                if float(np.linalg.norm(cand)) > 1e-12:
                    init_step = cand
            if init_step is not None:
                overlap = abs(float(np.dot(mode, init_step)) / (mode_norm * float(np.linalg.norm(init_step))))
                imag_mode_alignment = round(max(0.0, min(1.0, overlap)), 4)

    zigzag_count = len(zigzag_pairs)
    if zigzag_count > 0:
        warnings.append(
            f"Detected {zigzag_count} IRC directional reversal(s) (cos < {zig_zag_cos_threshold:.2f})."
        )
    if step_size_cv > max_step_cv:
        warnings.append(
            f"High IRC step-size variability (CV={step_size_cv:.3f} > {max_step_cv:.2f})."
        )
    if h_oscillation_ang > max_h_oscillation_ang:
        warnings.append(
            f"Excessive H-coordinate oscillation ({h_oscillation_ang:.3f} Å > {max_h_oscillation_ang:.2f} Å)."
        )
    if branch_non_monotone_steps > 0:
        warnings.append(
            f"IRC energy rose uphill on {branch_non_monotone_steps} step(s) moving away from TS."
        )

    is_smooth = (
        zigzag_count == 0
        and step_size_cv <= max_step_cv
        and h_oscillation_ang <= max_h_oscillation_ang
        and branch_non_monotone_steps == 0
    )

    return {
        "is_smooth": is_smooth,
        "zigzag_frame_count": zigzag_count,
        "zigzag_pairs": zigzag_pairs,
        "step_size_cv": round(step_size_cv, 4),
        "h_oscillation_ang": round(h_oscillation_ang, 4),
        "branch_non_monotone_steps": branch_non_monotone_steps,
        "imag_mode_alignment": imag_mode_alignment,
        "warnings": warnings,
    }


def classify_validation_tier(
    *,
    no_bond_change: bool = False,
    unphysical_energy: bool = False,
    reference_mismatch: bool = False,
    is_smooth: bool = True,
    verified_ts: bool = False,
    ep_verified: bool = False,
    is_barrierless: bool = False,
    mismatch_reason: str | None = None,
    coupled_modes_count: int = 0,
) -> str:
    """Classify a reaction simulation into clean_pass, ambiguous_edge, or quarantine_fail."""
    _ = coupled_modes_count  # Retained in public signature; caller encodes competing stretches in mismatch_reason.
    if no_bond_change or unphysical_energy or reference_mismatch:
        return "quarantine_fail"
    if ((verified_ts and ep_verified) or (is_barrierless and ep_verified)) and is_smooth and mismatch_reason is None:
        return "clean_pass"
    return "ambiguous_edge"
