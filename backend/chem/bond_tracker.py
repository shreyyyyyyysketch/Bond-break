"""Dual-threshold Alvarez covalent radii bond tracker and cubic spline trajectory smoother.

Thresholds against R = r_i + r_j (Alvarez 2008 covalent radii in Å):
- d < 1.15 * R         -> solid bond (with bond order estimate)
- 1.15 * R <= d <= 1.40 * R -> partial / forming-breaking bond (dashed/translucent cylinder in 3Dmol.js)
- d > 1.40 * R         -> no bond
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from backend.api.schemas import BondRecord

SOLID_THRESHOLD = 1.15
PARTIAL_THRESHOLD = 1.40

# Alvarez (2008), Dalton Trans., 2832-2838 — covalent radii in Angstroms.
ALVAREZ_RADII: dict[str, float] = {
    "H": 0.31,
    "He": 0.28,
    "Li": 1.28,
    "Be": 0.96,
    "B": 0.84,
    "C": 0.76,   # sp3 default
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


def alvarez_radius(symbol: str) -> float:
    return ALVAREZ_RADII.get(symbol, 0.77)


def _estimate_bond_order(
    pair: tuple[int, int],
    ratio: float,
    progress: float,
    ref_orders_r: dict[tuple[int, int], float] | None,
    ref_orders_p: dict[tuple[int, int], float] | None,
) -> float:
    """Estimate bond order cleanly from reactant/product reference orders and geometry ratio."""
    r_ord = ref_orders_r.get(pair, 0.0) if ref_orders_r else 0.0
    p_ord = ref_orders_p.get(pair, 0.0) if ref_orders_p else 0.0

    if r_ord > 0.0 and r_ord == p_ord:
        return round(float(r_ord), 2)
    if r_ord > 0.0 or p_ord > 0.0:
        interp = (1.0 - progress) * r_ord + progress * p_ord
        # Snap persistent solid single/double/triple close to integers for crisp 3Dmol rendering
        if interp >= 2.6:
            return 3.0
        if interp >= 1.6:
            return 2.0
        if interp >= 0.9:
            return 1.0
        return round(max(0.25, interp), 2)

    # Geometric heuristic if no RDKit reference map provided
    if ratio < 0.80:
        return 3.0
    if ratio < 0.90:
        return 2.0
    return 1.0


def compute_frame_bonds(
    symbols: list[str],
    positions: np.ndarray,
    *,
    progress: float = 0.0,
    ref_orders_r: dict[tuple[int, int], float] | None = None,
    ref_orders_p: dict[tuple[int, int], float] | None = None,
    solid_threshold: float = SOLID_THRESHOLD,
    partial_threshold: float = PARTIAL_THRESHOLD,
) -> list[BondRecord]:
    """Compute dual-threshold Alvarez covalent radii bonds for a single 3D frame."""
    n = len(symbols)
    radii = [alvarez_radius(s) for s in symbols]
    bonds: list[BondRecord] = []
    span = partial_threshold - solid_threshold

    for i in range(n):
        for j in range(i + 1, n):
            r_sum = radii[i] + radii[j]
            d = float(np.linalg.norm(positions[i] - positions[j]))
            ratio = d / r_sum
            if ratio > partial_threshold:
                continue

            pair = (i, j)
            in_r = bool(ref_orders_r and pair in ref_orders_r)
            in_p = bool(ref_orders_p and pair in ref_orders_p)

            if ratio < solid_threshold:
                order = _estimate_bond_order(pair, ratio, progress, ref_orders_r, ref_orders_p)
                if in_r and in_p:
                    kind = "persistent"
                elif in_p and not in_r:
                    kind = "forming"
                elif in_r and not in_p:
                    kind = "breaking"
                else:
                    kind = "persistent"
                bonds.append(
                    BondRecord(
                        i=i,
                        j=j,
                        order=order,
                        status="solid",
                        strength=1.0,
                        distance=round(d, 4),
                        ratio=round(ratio, 4),
                        kind=kind,  # type: ignore[arg-type]
                    )
                )
            else:
                # 1.15 * R <= d <= 1.40 * R -> smooth dashed partial bond
                strength = max(0.05, min(1.0, 1.0 - (ratio - solid_threshold) / span))
                if in_p and not in_r:
                    kind = "forming"
                elif in_r and not in_p:
                    kind = "breaking"
                else:
                    kind = "partial"
                bonds.append(
                    BondRecord(
                        i=i,
                        j=j,
                        order=round(max(0.15, strength * 0.85), 2),
                        status="partial",
                        strength=round(strength, 3),
                        distance=round(d, 4),
                        ratio=round(ratio, 4),
                        kind=kind,  # type: ignore[arg-type]
                    )
                )
    return bonds


def track_trajectory_bonds(
    symbols: list[str],
    frames: list[np.ndarray],
    *,
    ref_orders_r: dict[tuple[int, int], float] | None = None,
    ref_orders_p: dict[tuple[int, int], float] | None = None,
) -> tuple[list[list[BondRecord]], list[list[list[float]]]]:
    """Compute dual-threshold bond arrays across every frame plus legacy v5 `[i, j, order]` solid list."""
    n_frames = len(frames)
    bonds_v2: list[list[BondRecord]] = []
    bonds_legacy: list[list[list[float]]] = []
    for idx, pos in enumerate(frames):
        progress = idx / max(n_frames - 1, 1)
        recs = compute_frame_bonds(
            symbols,
            pos,
            progress=progress,
            ref_orders_r=ref_orders_r,
            ref_orders_p=ref_orders_p,
        )
        bonds_v2.append(recs)
        bonds_legacy.append([[r.i, r.j, r.order] for r in recs if r.status == "solid"])
    return bonds_v2, bonds_legacy


def smooth_trajectory_spline(
    frames: list[np.ndarray],
    energies_gas_ev: list[float],
    energies_solv_ev: list[float],
    arc_length: list[float],
    ts_frame_index: int,
    *,
    target_frames: int = 41,
) -> tuple[list[np.ndarray], list[float], list[float], list[float], int]:
    """Smoothly upsample trajectory while preserving exact endpoints and exact TS index.

    Uses monotone-preserving `PchipInterpolator` for energies and arc length to eliminate
    cubic-spline ringing/overshoot across stepped IRC jumps. For Cartesian coordinates,
    checks whether natural `CubicSpline` overshoots the raw coordinate bounding box or
    maximum raw step jump by > 1.5x; if so, falls back to `PchipInterpolator` (and
    piecewise linear interpolation if step jumps still exceed 1.5x) to prevent zig-zag
    amplification.
    """
    n_raw = len(frames)
    if n_raw < 4 or n_raw >= target_frames:
        return frames, energies_gas_ev, energies_solv_ev, arc_length, ts_frame_index

    # Strictly increasing parameter array from cumulative path distance
    t_raw = np.zeros(n_raw, dtype=float)
    for k in range(1, n_raw):
        step = float(np.linalg.norm(frames[k] - frames[k - 1]))
        t_raw[k] = t_raw[k - 1] + max(step, 1e-4)
    t_raw /= t_raw[-1]

    ts_param = float(t_raw[min(max(ts_frame_index, 0), n_raw - 1)])

    # Build uniform target grid that includes exact ts_param
    t_left = np.linspace(0.0, ts_param, max(2, int(round(target_frames * ts_param))), endpoint=False)
    t_right = np.linspace(ts_param, 1.0, max(2, target_frames - len(t_left)))
    t_new = np.concatenate([t_left, t_right])
    new_ts_idx = len(t_left)

    arr = np.stack(frames, axis=0)  # (n_raw, N, 3)
    flat = arr.reshape(n_raw, -1)

    cs_coords = CubicSpline(t_raw, flat, bc_type="natural")
    smooth_flat = cs_coords(t_new)

    raw_min = np.min(flat, axis=0)
    raw_max = np.max(flat, axis=0)
    raw_span = np.maximum(raw_max - raw_min, 1e-6)
    smooth_min = np.min(smooth_flat, axis=0)
    smooth_max = np.max(smooth_flat, axis=0)
    smooth_span = smooth_max - smooth_min
    bbox_overshoot = bool(np.any((smooth_span > 1.5 * raw_span) & (smooth_span > 1e-3)))

    raw_step_norms = np.linalg.norm(np.diff(arr, axis=0), axis=(1, 2))
    raw_max_step = max(float(np.max(raw_step_norms)), 1e-6)
    smooth_arr = smooth_flat.reshape(len(t_new), arr.shape[1], 3)
    smooth_max_step = float(np.max(np.linalg.norm(np.diff(smooth_arr, axis=0), axis=(1, 2))))
    step_overshoot = smooth_max_step > 1.5 * raw_max_step

    if bbox_overshoot or step_overshoot:
        pchip_coords = PchipInterpolator(t_raw, flat, axis=0)
        pchip_flat = pchip_coords(t_new)
        pchip_arr = pchip_flat.reshape(len(t_new), arr.shape[1], 3)
        pchip_max_step = float(np.max(np.linalg.norm(np.diff(pchip_arr, axis=0), axis=(1, 2))))
        if pchip_max_step <= 1.5 * raw_max_step:
            smooth_flat = pchip_flat
        else:
            smooth_flat = np.column_stack(
                [np.interp(t_new, t_raw, flat[:, col]) for col in range(flat.shape[1])]
            )

    smooth_frames = [smooth_flat[k].reshape(arr.shape[1], 3) for k in range(len(t_new))]

    pchip_gas = PchipInterpolator(t_raw, np.asarray(energies_gas_ev, dtype=float))
    pchip_solv = PchipInterpolator(t_raw, np.asarray(energies_solv_ev, dtype=float))
    pchip_arc = PchipInterpolator(t_raw, np.asarray(arc_length, dtype=float))

    return (
        smooth_frames,
        [float(x) for x in pchip_gas(t_new)],
        [float(x) for x in pchip_solv(t_new)],
        [float(x) for x in pchip_arc(t_new)],
        new_ts_idx,
    )
