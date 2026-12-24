"""Sella saddle-point refinement, Hessian 1-imaginary frequency verification, bidirectional IRC, and endpoint verification.

INVARIANTS:
- NEVER run BFGS/L-BFGS downhill optimization on a transition state guess.
- ALWAYS refine TS guesses with Sella (`order=1`), passing explicit charge and spin in `atoms.info`.
- ALWAYS compute the mass-weighted Hessian and verify EXACTLY 1 imaginary frequency (|ν| > 50 cm^-1).
- ALWAYS integrate bidirectional IRC (+mode and -mode) from the verified TS and verify that
  endpoint molecular graphs match intended reactant and product SMILES.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.data import atomic_masses, atomic_numbers
from rdkit import Chem

from backend.api.schemas import EndpointCheck, FrequencyReport
from backend.chem.bond_tracker import alvarez_radius

logger = logging.getLogger(__name__)

# Physical conversion factor: sqrt(eV / (Angstrom^2 * amu)) -> cm^-1
# Verified: 1 eV = 1.602176634e-19 J, 1 Å = 1e-10 m, 1 amu = 1.6605390666e-27 kg, c = 2.99792458e10 cm/s
# factor = sqrt(1.602176634e-19 / (1e-20 * 1.6605390666e-27)) / (2 * pi * 2.99792458e10) = 521.47083...
EV_ANG_AMU_TO_CM1 = 521.4708305


@dataclass
class IRCResult:
    ts_atoms: Atoms
    ts_energy_ev: float
    freq_report: FrequencyReport
    imag_mode_cart: np.ndarray | None
    frames: list[np.ndarray]          # ordered [backward_end -> ... -> TS -> ... -> forward_end]
    energies_ev: list[float]
    arc_length: list[float]           # mass-weighted arc length (amu^(1/2) Å), 0.0 at TS
    ts_frame_index: int
    endpoint_check: EndpointCheck


def _attach_calc(atoms: Atoms, calc: Calculator, charge: int, spin_multiplicity: int) -> Atoms:
    work = atoms.copy()
    work.info["charge"] = int(charge)
    work.info["spin"] = int(spin_multiplicity)
    work.calc = calc
    return work


def refine_ts_with_sella(
    ts_guess: Atoms,
    calc: Calculator,
    *,
    charge: int,
    spin_multiplicity: int,
    fmax: float = 0.02,
    steps: int = 120,
) -> Atoms:
    """Refine a TS guess to an index-1 saddle point using Sella (`order=1`).

    NEVER calls standard BFGS / L-BFGS minimization on a TS guess!
    """
    from sella import Sella

    work = _attach_calc(ts_guess, calc, charge, spin_multiplicity)

    with tempfile.TemporaryDirectory(prefix="bondbreak_sella_") as tmpdir:
        traj_path = os.path.join(tmpdir, "sella_ts.traj")
        log_path = os.path.join(tmpdir, "sella.log")
        # Cartesian Sella with exact eig=True avoids redundant-internal ODE stalls and
        # ill-conditioned BFGS updates on linear/bimolecular transition states.
        opt = Sella(
            work,
            order=1,
            internal=False,
            eig=True,
            eta=1e-4,
            delta0=0.08,
            trajectory=traj_path,
            logfile=log_path,
        )
        best_fmax = float(np.max(np.linalg.norm(work.get_forces(), axis=1)))
        best_pos = work.get_positions().copy()
        for _ in opt.irun(fmax=fmax, steps=steps):
            cur_fmax = float(np.max(np.linalg.norm(work.get_forces(), axis=1)))
            if cur_fmax < best_fmax:
                best_fmax = cur_fmax
                best_pos = work.get_positions().copy()
        # Keep the lowest-force saddle geometry in case a late step drifted
        work.set_positions(best_pos)
    return work


def _is_single_connected_guess(atoms: Atoms) -> bool:
    pos = atoms.get_positions()
    syms = atoms.get_chemical_symbols()
    n = len(syms)
    if n <= 1:
        return True
    adj = [set() for _ in range(n)]
    for i in range(n):
        ri = alvarez_radius(syms[i])
        for j in range(i + 1, n):
            rj = alvarez_radius(syms[j])
            d = float(np.linalg.norm(pos[i] - pos[j]))
            if d <= 1.55 * (ri + rj):
                adj[i].add(j)
                adj[j].add(i)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == n


def compute_hessian_fd(
    atoms: Atoms,
    calc: Calculator,
    *,
    charge: int,
    spin_multiplicity: int,
    delta: float = 0.01,
) -> np.ndarray:
    """Compute central-difference Cartesian Hessian (3N x 3N, eV/Å^2) from analytical forces."""
    n = len(atoms)
    dim = 3 * n
    hess = np.zeros((dim, dim), dtype=float)
    base_pos = atoms.get_positions().copy()
    work = _attach_calc(atoms, calc, charge, spin_multiplicity)

    for a_idx in range(n):
        for coord in range(3):
            col = 3 * a_idx + coord

            pos_p = base_pos.copy()
            pos_p[a_idx, coord] += delta
            work.set_positions(pos_p)
            f_plus = np.asarray(work.get_forces(), dtype=float).reshape(-1)

            pos_m = base_pos.copy()
            pos_m[a_idx, coord] -= delta
            work.set_positions(pos_m)
            f_minus = np.asarray(work.get_forces(), dtype=float).reshape(-1)

            # H_ij = -dF_i / dx_j
            hess[:, col] = -(f_plus - f_minus) / (2.0 * delta)

    # Restore exact symmetry
    hess = 0.5 * (hess + hess.T)
    return hess


def _tr_projection_basis(pos: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Orthonormal basis spanning 3 translations + 2 or 3 rigid rotations in mass-weighted coordinates."""
    n = len(masses)
    sqrt_m = np.sqrt(masses)
    com = np.sum(pos * masses[:, None], axis=0) / np.sum(masses)
    r = pos - com

    vectors: list[np.ndarray] = []
    # 3 translational modes
    for axis in range(3):
        v = np.zeros((n, 3), dtype=float)
        v[:, axis] = sqrt_m
        vectors.append(v.reshape(-1))

    # 3 rotational modes (L_x, L_y, L_z)
    for axis in range(3):
        e = np.zeros(3, dtype=float)
        e[axis] = 1.0
        v = np.cross(r, e) * sqrt_m[:, None]
        vectors.append(v.reshape(-1))

    # Gram-Schmidt orthonormalization (drops degenerate axis for linear molecules)
    ortho: list[np.ndarray] = []
    for vec in vectors:
        w = vec.copy()
        for q in ortho:
            w -= float(np.dot(q, w)) * q
        norm = float(np.linalg.norm(w))
        if norm > 1e-8:
            ortho.append(w / norm)
    return np.column_stack(ortho) if ortho else np.zeros((3 * n, 0))


def compute_reacting_bond_projection(
    positions: np.ndarray,
    mode_cart: np.ndarray,
    reacting_bonds: list[tuple[int, int]],
    masses: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute (reacting_atom_fraction, max_bond_stretch_projection) of a normal mode.

    - `reacting_atom_fraction`: fraction of mass-weighted kinetic energy (when `masses` given)
      or squared Cartesian displacement localized on atoms participating in forming/breaking bonds
      (avoids amplifying light spectator H atoms by sqrt(m_heavy/m_H) in SN2 reactions like C-Br!).
    - `max_bond_stretch_projection`: maximum normalized |((v_j - v_i) · u_ij)| / ||v_j - v_i||
      along the actual forming/breaking bond vectors.
    """
    if not reacting_bonds:
        return 1.0, 1.0

    if masses is not None:
        atom_ke = np.sum(mode_cart * mode_cart, axis=1) * np.asarray(masses, dtype=float)
    else:
        atom_ke = np.sum(mode_cart * mode_cart, axis=1)
    total_ke = float(np.sum(atom_ke))
    if total_ke < 1e-16:
        return 0.0, 0.0

    rxn_atoms = {idx for pair in reacting_bonds for idx in pair if 0 <= idx < len(positions)}
    rxn_ke = float(sum(atom_ke[a] for a in rxn_atoms))
    atom_fraction = rxn_ke / total_ke

    max_proj = 0.0
    for i, j in reacting_bonds:
        bond_vec = positions[j] - positions[i]
        b_len = float(np.linalg.norm(bond_vec))
        if b_len < 1e-8:
            continue
        u_ij = bond_vec / b_len
        dv = mode_cart[j] - mode_cart[i]
        dv_len = float(np.linalg.norm(dv))
        if dv_len < 1e-10:
            continue
        proj = abs(float(np.dot(dv, u_ij))) / dv_len
        if proj > max_proj:
            max_proj = proj

    return round(atom_fraction, 4), round(max_proj, 4)


def min_interatomic_distance(positions: np.ndarray) -> float:
    """Return smallest pairwise interatomic distance in Angstroms."""
    n = len(positions)
    if n < 2:
        return 99.9
    diffs = positions[:, None, :] - positions[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dists, 99.9)
    return float(np.min(dists))


def verify_ts_frequencies(
    ts_atoms: Atoms,
    calc: Calculator,
    *,
    charge: int,
    spin_multiplicity: int,
    min_imag_cm1: float = 50.0,
    hessian_delta: float = 0.01,
    reacting_bonds: list[tuple[int, int]] | None = None,
    min_reacting_atom_fraction: float = 0.30,
    min_reacting_bond_projection: float = 0.25,
    min_clash_distance_ang: float = 0.65,
) -> tuple[FrequencyReport, np.ndarray | None]:
    """Compute mass-weighted projected Hessian frequencies and verify:
    1. EXACTLY 1 imaginary mode (|ν| > min_imag_cm1).
    2. No unphysical interatomic clash (min pairwise distance >= 0.65 Å).
    3. If `reacting_bonds` is supplied, the imaginary mode has significant projection onto
       the actual forming/breaking bonds (not spectator groups like -CH3 rotations).
    """
    hess = compute_hessian_fd(ts_atoms, calc, charge=charge, spin_multiplicity=spin_multiplicity, delta=hessian_delta)
    masses = np.asarray(ts_atoms.get_masses(), dtype=float)
    # Guard against missing masses
    syms = ts_atoms.get_chemical_symbols()
    for i, m in enumerate(masses):
        if m <= 0:
            masses[i] = float(atomic_masses[atomic_numbers[syms[i]]])

    sqrt_m_vec = np.repeat(np.sqrt(masses), 3)
    mw_hess = hess / np.outer(sqrt_m_vec, sqrt_m_vec)

    # Project out global translation & rotation modes cleanly
    q_tr = _tr_projection_basis(ts_atoms.get_positions(), masses)
    proj = np.eye(mw_hess.shape[0]) - q_tr @ q_tr.T
    mw_hess_proj = proj @ mw_hess @ proj
    mw_hess_proj = 0.5 * (mw_hess_proj + mw_hess_proj.T)

    eigvals, eigvecs = np.linalg.eigh(mw_hess_proj)

    # Convert eigenvalues to signed frequencies in cm^-1 (imaginary modes reported as negative!)
    # Ignore the projected near-zero TR subspace modes by checking overlap with q_tr.
    tr_overlaps = np.sum((q_tr.T @ eigvecs) ** 2, axis=0) if q_tr.shape[1] else np.zeros(len(eigvals))

    freqs_cm1: list[float] = []
    mode_entries: list[tuple[float, np.ndarray]] = []
    for idx, val in enumerate(eigvals):
        if tr_overlaps[idx] > 0.5:
            continue
        if val < 0.0:
            freq = -float(np.sqrt(-val) * EV_ANG_AMU_TO_CM1)
        else:
            freq = float(np.sqrt(val) * EV_ANG_AMU_TO_CM1)
        freqs_cm1.append(round(freq, 2))
        mode_entries.append((freq, eigvecs[:, idx]))

    mode_entries.sort(key=lambda t: t[0])
    freqs_cm1.sort()

    # Significant imaginary modes: strictly negative and |nu| > min_imag_cm1
    sig_imag = [(f, v) for f, v in mode_entries if f < -min_imag_cm1]
    all_imag = [f for f in freqs_cm1 if f < -5.0]
    real_freqs = [f for f in freqs_cm1 if f >= -5.0]

    # Pick primary imaginary mode (most negative eigenvector)
    imag_mode_cart: np.ndarray | None = None
    if sig_imag:
        mw_vec = sig_imag[0][1]
        cart = (mw_vec / sqrt_m_vec).reshape(-1, 3)
        norm = float(np.linalg.norm(cart))
        if norm > 1e-12:
            imag_mode_cart = cart / norm

    primary_imag = round(sig_imag[0][0], 2) if sig_imag else (round(all_imag[0], 2) if all_imag else None)
    min_real = round(min(real_freqs), 2) if real_freqs else None

    atom_frac: float | None = None
    bond_proj: float | None = None
    spectator_rejected = False

    if len(sig_imag) == 1 and imag_mode_cart is not None:
        d_min = min_interatomic_distance(ts_atoms.get_positions())
        if d_min < min_clash_distance_ang:
            verified = False
            spectator_rejected = True
            reason = f"Rejected unphysical TS geometry with atom clash (min distance = {d_min:.2f} Å < {min_clash_distance_ang:.2f} Å)."
        elif reacting_bonds:
            atom_frac, bond_proj = compute_reacting_bond_projection(
                ts_atoms.get_positions(), imag_mode_cart, reacting_bonds, masses=masses
            )
            if atom_frac < min_reacting_atom_fraction or bond_proj < min_reacting_bond_projection:
                verified = False
                spectator_rejected = True
                reason = (
                    f"Imaginary mode ({primary_imag:.1f} cm^-1) is localized on spectator atoms "
                    f"(reacting_atom_fraction={atom_frac:.2f}, bond_projection={bond_proj:.2f}); rejected."
                )
            else:
                verified = True
                reason = (
                    f"Verified true index-1 saddle point (ν_imag = {primary_imag:.1f} cm^-1, "
                    f"reacting_atom_frac={atom_frac:.2f}, bond_proj={bond_proj:.2f})."
                )
        else:
            verified = True
            reason = f"Verified true index-1 saddle point (ν_imag = {primary_imag:.1f} cm^-1)."
    elif len(sig_imag) == 0:
        verified = False
        if all_imag:
            reason = f"Imaginary mode ({all_imag[0]:.1f} cm^-1) does not exceed |ν| > {min_imag_cm1:.0f} cm^-1 threshold."
        else:
            reason = "No imaginary frequency found (likely converged to a minimum, not a TS)."
    else:
        verified = False
        if reacting_bonds and imag_mode_cart is not None:
            atom_frac, bond_proj = compute_reacting_bond_projection(
                ts_atoms.get_positions(), imag_mode_cart, reacting_bonds, masses=masses
            )
        reason = f"Found {len(sig_imag)} imaginary frequencies ({[round(f, 1) for f, _ in sig_imag]}); expected exactly 1."

    report = FrequencyReport(
        verified_ts=verified,
        imaginary_count=len(sig_imag),
        imaginary_frequencies_cm1=[round(f, 2) for f, _ in sig_imag],
        primary_imaginary_cm1=primary_imag,
        min_real_frequency_cm1=min_real,
        all_frequencies_cm1=freqs_cm1,
        reacting_atom_fraction=atom_frac,
        reacting_bond_projection=bond_proj,
        spectator_mode_rejected=spectator_rejected,
        reason=reason,
    )
    return report, imag_mode_cart


def _integrate_irc_branch(
    ts_atoms: Atoms,
    calc: Calculator,
    direction_cart: np.ndarray,
    *,
    charge: int,
    spin_multiplicity: int,
    step_size: float = 0.12,
    max_steps: int = 80,
    grad_tol: float = 0.03,
) -> tuple[list[np.ndarray], list[float], list[float]]:
    """Integrate one downhill IRC branch using damped mass-weighted steepest-descent steps."""
    masses = np.asarray(ts_atoms.get_masses(), dtype=float)
    sqrt_m = np.sqrt(masses)[:, None]

    work = _attach_calc(ts_atoms, calc, charge, spin_multiplicity)
    base_pos = ts_atoms.get_positions().copy()
    ts_e = float(work.get_potential_energy())

    # Initial kick along the imaginary vibrational mode, ensuring we leave the flat saddle shoulder
    disp = direction_cart / max(float(np.linalg.norm(direction_cart)), 1e-12)
    pos = base_pos + step_size * disp
    work.set_positions(pos)

    positions: list[np.ndarray] = []
    energies: list[float] = []
    arcs: list[float] = []

    arc = float(np.linalg.norm((pos - base_pos) * sqrt_m))
    prev_e = float(work.get_potential_energy())
    positions.append(pos.copy())
    energies.append(prev_e)
    arcs.append(arc)

    cur_step = step_size
    has_passed_shoulder = prev_e < ts_e - 0.01
    for step_idx in range(max_steps):
        forces = np.asarray(work.get_forces(), dtype=float)
        max_f = float(np.max(np.linalg.norm(forces, axis=1)))
        # Never stop on low gradient while still on the flat TS ridge shoulder!
        if step_idx >= 5 and has_passed_shoulder and max_f < grad_tol:
            break

        # Mass-weighted steepest-descent direction: F_mw = F / sqrt(M)
        mw_force = forces / sqrt_m
        mw_norm = float(np.linalg.norm(mw_force))
        if mw_norm < 1e-10:
            break

        # Adaptive step in Cartesian coords preserving smooth path
        cart_dir = (mw_force / mw_norm) / sqrt_m
        cart_dir_norm = float(np.linalg.norm(cart_dir))
        if cart_dir_norm < 1e-12:
            break
        trial_step = min(cur_step, 0.25)
        trial_pos = pos + (cart_dir / cart_dir_norm) * trial_step
        work.set_positions(trial_pos)
        trial_e = float(work.get_potential_energy())

        if trial_e > prev_e + 1e-4:
            # Backtrack if step overshot minimum
            cur_step *= 0.5
            work.set_positions(pos)
            if cur_step < 0.008:
                break
            continue

        arc += float(np.linalg.norm((trial_pos - pos) * sqrt_m))
        pos = trial_pos
        prev_e = trial_e
        if prev_e < ts_e - 0.02:
            has_passed_shoulder = True
        positions.append(pos.copy())
        energies.append(prev_e)
        arcs.append(arc)
        # Gently accelerate on smooth downhill slopes
        cur_step = min(0.24, cur_step * 1.08)

    return positions, energies, arcs


def _build_connectivity_graph(symbols: list[str], positions: np.ndarray, scale: float = 1.32) -> tuple[list[str], set[tuple[int, int]]]:
    """Build covalent adjacency graph from 3D coordinates using Alvarez radii."""
    edges: set[tuple[int, int]] = set()
    n = len(symbols)
    for i in range(n):
        ri = alvarez_radius(symbols[i])
        for j in range(i + 1, n):
            rj = alvarez_radius(symbols[j])
            d = float(np.linalg.norm(positions[i] - positions[j]))
            if d <= scale * (ri + rj):
                edges.add((i, j))
    return symbols, edges


def _mol_connectivity_graph(mol_h: Chem.Mol) -> tuple[list[str], set[tuple[int, int]]]:
    syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
    edges: set[tuple[int, int]] = set()
    for b in mol_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges.add((i, j) if i < j else (j, i))
    return syms, edges


def _edge_similarity_match(edges_a: set[tuple[int, int]], edges_b: set[tuple[int, int]]) -> bool:
    """Compare two indexed molecular connectivity graphs cleanly.

    Because both structures share the unified atom map from `mapping_3d`, exact edge-set
    equality verifies identical bonding topology with zero false positives!
    """
    return edges_a == edges_b


def verify_irc_endpoints(
    symbols: list[str],
    backward_pos: np.ndarray,
    forward_pos: np.ndarray,
    r_mol_h: Chem.Mol,
    p_mol_h: Chem.Mol,
) -> EndpointCheck:
    """Verify that forward & backward IRC endpoints match intended reactant & product graphs."""
    _, r_edges = _mol_connectivity_graph(r_mol_h)
    _, p_edges = _mol_connectivity_graph(p_mol_h)

    _, bwd_edges = _build_connectivity_graph(symbols, backward_pos)
    _, fwd_edges = _build_connectivity_graph(symbols, forward_pos)

    bwd_is_r = _edge_similarity_match(bwd_edges, r_edges)
    bwd_is_p = _edge_similarity_match(bwd_edges, p_edges)
    fwd_is_r = _edge_similarity_match(fwd_edges, r_edges)
    fwd_is_p = _edge_similarity_match(fwd_edges, p_edges)

    if bwd_is_r and fwd_is_p:
        return EndpointCheck(
            verified=True,
            backward_matches="reactant",
            forward_matches="product",
            swapped=False,
            details="IRC backward endpoint matches reactant graph and forward endpoint matches product graph.",
        )
    if bwd_is_p and fwd_is_r:
        return EndpointCheck(
            verified=True,
            backward_matches="product",
            forward_matches="reactant",
            swapped=True,
            details="IRC connects product and reactant cleanly (branch signs reversed to orient R -> TS -> P).",
        )

    bwd_label = "reactant" if bwd_is_r else ("product" if bwd_is_p else "mismatch")
    fwd_label = "reactant" if fwd_is_r else ("product" if fwd_is_p else "mismatch")
    # Provide helpful edge diff diagnostics
    return EndpointCheck(
        verified=False,
        backward_matches=bwd_label,  # type: ignore[arg-type]
        forward_matches=fwd_label,   # type: ignore[arg-type]
        swapped=False,
        details=(
            f"IRC endpoint graph mismatch (backward={bwd_label}, forward={fwd_label}). "
            f"bwd_vs_R_diff={len(bwd_edges ^ r_edges)}, fwd_vs_P_diff={len(fwd_edges ^ p_edges)}."
        ),
    )


def run_bidirectional_irc(
    ts_atoms: Atoms,
    calc: Calculator,
    imag_mode_cart: np.ndarray,
    *,
    charge: int,
    spin_multiplicity: int,
    r_mol_h: Chem.Mol,
    p_mol_h: Chem.Mol,
    step_size: float = 0.12,
    max_steps: int = 80,
) -> tuple[list[np.ndarray], list[float], list[float], int, EndpointCheck]:
    """Integrate bidirectional IRC (+mode & -mode) and orient trajectory R -> TS -> P."""
    work_ts = _attach_calc(ts_atoms, calc, charge, spin_multiplicity)
    ts_pos = work_ts.get_positions().copy()
    ts_e = float(work_ts.get_potential_energy())
    symbols = work_ts.get_chemical_symbols()

    bwd_pos, bwd_e, bwd_arc = _integrate_irc_branch(
        work_ts, calc, -imag_mode_cart,
        charge=charge, spin_multiplicity=spin_multiplicity,
        step_size=step_size, max_steps=max_steps,
    )
    fwd_pos, fwd_e, fwd_arc = _integrate_irc_branch(
        work_ts, calc, +imag_mode_cart,
        charge=charge, spin_multiplicity=spin_multiplicity,
        step_size=step_size, max_steps=max_steps,
    )

    ep_check = verify_irc_endpoints(symbols, bwd_pos[-1], fwd_pos[-1], r_mol_h, p_mol_h)

    if ep_check.swapped:
        # Swap branches so trajectory runs reactant -> TS -> product
        bwd_pos, fwd_pos = fwd_pos, bwd_pos
        bwd_e, fwd_e = fwd_e, bwd_e
        bwd_arc, fwd_arc = fwd_arc, bwd_arc
        ep_check = EndpointCheck(
            verified=ep_check.verified,
            backward_matches="reactant",
            forward_matches="product",
            swapped=True,
            details=ep_check.details,
        )

    # Concatenate: reversed backward branch + TS + forward branch
    frames = list(reversed(bwd_pos)) + [ts_pos] + fwd_pos
    energies = list(reversed(bwd_e)) + [ts_e] + fwd_e
    arc_length = [-a for a in reversed(bwd_arc)] + [0.0] + fwd_arc
    ts_frame_index = len(bwd_pos)

    return frames, energies, arc_length, ts_frame_index, ep_check


# ── Fragment-First Optimization & Barrierless Collapse Detection ─────────────


class RestrainedBondCalculator(Calculator):
    """Wraps an ASE calculator with gentle harmonic bond restraints 0.5*k*(d - d0)^2.

    Prevents spontaneous barrierless proton transfers from collapsing the reactant complex
    into the product during pre-optimization.
    """

    implemented_properties = ["energy", "forces", "free_energy"]

    def __init__(
        self,
        base_calc: Calculator,
        restraints: list[tuple[int, int, float]],
        k_spring: float = 8.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.base_calc = base_calc
        self.restraints = restraints
        self.k_spring = float(k_spring)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        from ase.calculators.calculator import all_changes

        super().calculate(atoms, properties or ["energy", "forces"], system_changes or all_changes)
        work = self.atoms.copy()
        work.calc = self.base_calc
        energy = float(work.get_potential_energy())
        forces = np.asarray(work.get_forces(), dtype=float).copy()

        pos = self.atoms.get_positions()
        for i, j, d0 in self.restraints:
            vec = pos[j] - pos[i]
            d = float(np.linalg.norm(vec))
            if d < 1e-8:
                continue
            diff = d - d0
            energy += 0.5 * self.k_spring * diff * diff
            grad_mag = self.k_spring * diff
            u = vec / d
            forces[i] += grad_mag * u
            forces[j] -= grad_mag * u

        self.results["energy"] = float(energy)
        self.results["free_energy"] = float(energy)
        self.results["forces"] = forces


def optimize_separated_fragments(
    mol_h: Chem.Mol,
    coords: np.ndarray,
    calc_builder: Any,
    *,
    spin_multiplicity: int = 1,
    fmax: float = 0.05,
    steps: int = 60,
) -> tuple[np.ndarray, float, list[int]]:
    """Optimize every disconnected molecular fragment individually at its own formal charge.

    Returns `(updated_coords, total_separated_energy_ev, fragment_charges)`.
    """
    from ase.optimize import BFGS

    frag_tuples = Chem.GetMolFrags(mol_h)
    frag_mols = Chem.GetMolFrags(mol_h, asMols=True, sanitizeFrags=False)
    new_coords = coords.copy()
    total_e = 0.0
    frag_charges: list[int] = []

    for atom_idxs, f_mol in zip(frag_tuples, frag_mols):
        idx_list = list(atom_idxs)
        q_frag = int(sum(a.GetFormalCharge() for a in f_mol.GetAtoms()))
        frag_charges.append(q_frag)
        if len(frag_tuples) == 1:
            m_frag = int(spin_multiplicity)
        else:
            # Assign each disconnected fragment its own spin multiplicity (fixes CH4 + •OH crashes!)
            rad_e = int(sum(a.GetNumRadicalElectrons() for a in f_mol.GetAtoms()))
            frag_total_e = int(sum(a.GetAtomicNum() for a in f_mol.GetAtoms())) - q_frag
            m_frag = max(1, rad_e + 1)
            if (frag_total_e - (m_frag - 1)) % 2 != 0:
                m_frag = 2 if m_frag == 1 else 1
        syms = [mol_h.GetAtomWithIdx(i).GetSymbol() for i in idx_list]
        sub_pos = coords[idx_list].copy()
        centroid = sub_pos.mean(axis=0)
        at = Atoms(symbols=syms, positions=sub_pos - centroid)
        at.info["charge"] = q_frag
        at.info["spin"] = m_frag

        calc = calc_builder(q_frag, m_frag)
        at.calc = calc
        if len(at) >= 2:
            try:
                opt = BFGS(at, logfile=None)
                opt.run(fmax=fmax, steps=steps)
            except Exception as exc:
                logger.warning("Fragment optimization stopped early (%s); keeping latest geometry.", exc)
        total_e += float(at.get_potential_energy())
        # Preserve original docked centroid so complex separation stays intact
        new_coords[idx_list] = at.get_positions() - at.get_positions().mean(axis=0) + centroid

    return new_coords, total_e, frag_charges


def preoptimize_restrained_complex(
    symbols: list[str],
    positions: np.ndarray,
    calc: Calculator,
    reacting_bonds: list[tuple[int, int]],
    *,
    charge: int,
    spin_multiplicity: int,
    fmax: float = 0.06,
    steps: int = 35,
    k_spring: float = 8.0,
) -> np.ndarray:
    """Relax a docked complex with gentle harmonic restraints on breaking/forming bonds."""
    from ase.optimize import BFGS

    if not reacting_bonds:
        return positions.copy()

    restraints = [
        (i, j, float(np.linalg.norm(positions[j] - positions[i])))
        for i, j in reacting_bonds
    ]
    r_calc = RestrainedBondCalculator(calc, restraints=restraints, k_spring=k_spring)
    work = Atoms(symbols=symbols, positions=positions.copy())
    work.info["charge"] = int(charge)
    work.info["spin"] = int(spin_multiplicity)
    work.calc = r_calc
    try:
        opt = BFGS(work, logfile=None)
        opt.run(fmax=fmax, steps=steps)
    except Exception as exc:
        logger.warning("Restrained complex pre-optimization stopped early: %s", exc)
    return work.get_positions().copy()


def check_reactant_collapse(
    symbols: list[str],
    reactant_pos: np.ndarray,
    calc: Calculator,
    *,
    charge: int,
    spin_multiplicity: int,
    r_mol_h: Chem.Mol,
    p_mol_h: Chem.Mol,
    forming_bonds: list[tuple[int, int]] | None = None,
    probe_steps: int = 80,
    fmax: float = 0.06,
) -> tuple[bool, np.ndarray, str]:
    """Check whether unrestrained relaxation of the reactant complex collapses into the product.

    Probes from both the restrained reactant geometry and (when a single intermolecular
    bond is forming and separated > 2.3 Å) an approaching H-bond contact probe (~2.0 Å)
    so spontaneous barrierless proton transfers (e.g. CH3COOH + OH- -> CH3COO- + H2O)
    are detected reliably without misclassifying activated reactions like SN2.
    """
    from ase.optimize import BFGS

    _, r_edges = _mol_connectivity_graph(r_mol_h)
    _, p_edges = _mol_connectivity_graph(p_mol_h)

    def _run_probe(start_pos: np.ndarray) -> tuple[bool, np.ndarray, int, int]:
        work = _attach_calc(Atoms(symbols=symbols, positions=start_pos.copy()), calc, charge, spin_multiplicity)
        try:
            opt = BFGS(work, logfile=None)
            opt.run(fmax=fmax, steps=probe_steps)
        except Exception as exc:
            logger.warning("Collapse probe stopped early (%s); inspecting final geometry.", exc)
        fp = work.get_positions().copy()
        _, pe = _build_connectivity_graph(symbols, fp)
        diff_p = len(pe ^ p_edges)
        diff_r = len(pe ^ r_edges)
        collapsed = _edge_similarity_match(pe, p_edges) or (diff_p < diff_r and diff_p <= 1)
        return collapsed, fp, diff_r, diff_p

    # Probe 1: direct unrestrained release from the restrained reactant complex
    collapsed, final_pos, diff_r, diff_p = _run_probe(reactant_pos)
    if collapsed:
        return True, final_pos, "Unrestrained reactant complex spontaneously collapsed to product connectivity (barrierless reaction)."

    # Probe 2: if a forming bond involves a light atom (H-transfer / proton transfer)
    # and the fragments are still separated beyond H-bond capture distance, probe from 2.0 Å
    # (never moves heavy-atom SN2 attack centers into a fake forced collision!).
    if forming_bonds:
        h_forming = [
            (i, j) for i, j in forming_bonds
            if symbols[i] == "H" or symbols[j] == "H"
        ]
        if h_forming:
            i, j = h_forming[0]
            # Move the fragment containing the non-H acceptor closer along the bond vector
            frag_tuples = Chem.GetMolFrags(r_mol_h)
            frag_of = {}
            for fi, tup in enumerate(frag_tuples):
                for idx in tup:
                    frag_of[idx] = fi
            if frag_of.get(i) != frag_of.get(j):
                h_idx, acc_idx = (i, j) if symbols[i] == "H" else (j, i)
                vec = reactant_pos[acc_idx] - reactant_pos[h_idx]
                dist = float(np.linalg.norm(vec))
                if dist > 2.2:
                    shift_dist = dist - 1.95
                    unit = vec / dist
                    probe_pos = reactant_pos.copy()
                    for atom_idx in frag_tuples[frag_of[acc_idx]]:
                        probe_pos[atom_idx] -= unit * shift_dist
                    c2, fp2, dr2, dp2 = _run_probe(probe_pos)
                    if c2:
                        return True, fp2, (
                            "Reactant complex collapsed barrierlessly into product upon H-bond approach "
                            f"(from {dist:.2f} Å -> 1.95 Å; diff_p={dp2}, diff_r={dr2})."
                        )

    return False, final_pos, f"Reactant complex retained non-product geometry (diff_r={diff_r}, diff_p={diff_p})."


def run_barrierless_scan(
    symbols: list[str],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    calc: Calculator,
    *,
    charge: int,
    spin_multiplicity: int,
    n_frames: int = 21,
    reacting_bonds: list[tuple[int, int]] | None = None,
) -> tuple[list[np.ndarray], list[float], list[float], int]:
    """Generate a smooth, relaxed barrierless approach + transfer trajectory.

    When `reacting_bonds` is given, performs a relaxed constrained scan along the active
    bond distances (restraints stepped smoothly from R -> P while all other coordinates relax),
    eliminating the unphysical linear-interpolation steric spike (e.g. +37 kcal/mol in AcOH+OH-).
    """
    from ase.optimize import BFGS

    frames: list[np.ndarray] = []
    energies: list[float] = []
    arcs: list[float] = []

    work = _attach_calc(Atoms(symbols=symbols, positions=r_pos.copy()), calc, charge, spin_multiplicity)
    masses = np.asarray(work.get_masses(), dtype=float)
    sqrt_m = np.sqrt(masses)[:, None]

    # Measure start/end lengths on active bonds
    bond_spans: list[tuple[int, int, float, float]] = []
    if reacting_bonds:
        for i, j in reacting_bonds:
            dr = float(np.linalg.norm(r_pos[j] - r_pos[i]))
            dp = float(np.linalg.norm(p_pos[j] - p_pos[i]))
            if abs(dr - dp) > 0.15:
                bond_spans.append((i, j, dr, dp))

    cum_arc = 0.0
    prev_pos = r_pos.copy()
    cur_pos = r_pos.copy()
    for k in range(n_frames):
        t = k / max(n_frames - 1, 1)
        if k == 0:
            pos = r_pos.copy()
        elif k == n_frames - 1 and not bond_spans:
            pos = p_pos.copy()
        elif bond_spans:
            restraints = [(i, j, (1.0 - t) * dr + t * dp) for i, j, dr, dp in bond_spans]
            r_calc = RestrainedBondCalculator(calc, restraints=restraints, k_spring=28.0)
            relax_at = Atoms(symbols=symbols, positions=cur_pos.copy())
            relax_at.info["charge"] = int(charge)
            relax_at.info["spin"] = int(spin_multiplicity)
            relax_at.calc = r_calc
            try:
                opt = BFGS(relax_at, logfile=None)
                opt.run(fmax=0.10, steps=18)
            except Exception as exc:
                logger.warning("Barrierless relaxed scan frame %d exited early: %s", k, exc)
            pos = relax_at.get_positions().copy()
        else:
            pos = (1.0 - t) * r_pos + t * p_pos

        cur_pos = pos.copy()
        work.set_positions(pos)
        e = float(work.get_potential_energy())
        if k > 0:
            cum_arc += float(np.linalg.norm((pos - prev_pos) * sqrt_m))
        prev_pos = pos.copy()
        frames.append(pos.copy())
        energies.append(e)
        arcs.append(cum_arc)

    ts_idx = int(np.argmax(energies))
    return frames, energies, arcs, ts_idx

