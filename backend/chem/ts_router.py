"""Hybrid Transition State Router: Fast Lane (React-OT / TS-DFM) + Fallback Lane (Geodesic + CI-NEB/GSM).

Routing rules:
- **Fast Lane**: ONLY for in-domain neutral (`charge == 0`), closed-shell singlet (`mult == 1`),
  elements subset of `{C, H, N, O}`, unimolecular reactant & product reactions.
  Pluggable adapter interface (`GenerativeTSAdapter`) for `React-OT` and `TS-DFM`.
- **Fallback Lane**: Used whenever out-of-domain (charged, bimolecular, halogens/heavy elements,
  open-shell) OR if Fast Lane fails generation OR fails mandatory Sella + Hessian 1-imag check.
  Runs Geodesic Interpolation -> ASE CI-NEB (or GSM adapter) -> Sella (`order=1`) -> Hessian check.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.optimize import FIRE
from rdkit import Chem
from scipy.optimize import minimize

from backend.api.schemas import FrequencyReport
from backend.chem.ts_refine_irc import refine_ts_with_sella, verify_ts_frequencies
from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

FAST_LANE_ELEMENTS = frozenset({"C", "H", "N", "O"})


def is_fast_lane_eligible(
    *,
    symbols: list[str],
    total_charge: int,
    spin_multiplicity: int,
    is_unimolecular: bool,
) -> tuple[bool, str]:
    """Check whether a reaction qualifies for the Generative TS Fast Lane."""
    if total_charge != 0:
        return False, f"charged system ({total_charge:+d})"
    if spin_multiplicity != 1:
        return False, f"open-shell multiplicity ({spin_multiplicity})"
    if not is_unimolecular:
        return False, "bimolecular / multi-fragment reaction"
    out_of_domain = sorted(set(symbols) - FAST_LANE_ELEMENTS)
    if out_of_domain:
        return False, f"elements outside C/H/N/O Fast Lane domain: {out_of_domain}"
    return True, "in-domain neutral C/H/N/O unimolecular"


class GenerativeTSAdapter(ABC):
    """Pluggable adapter interface for generative TS models (React-OT / TS-DFM)."""

    model_name: str = "generic"

    @abstractmethod
    def predict_ts(
        self,
        symbols: list[str],
        reactant_pos: np.ndarray,
        product_pos: np.ndarray,
        *,
        reactant_smiles: str = "",
        product_smiles: str = "",
    ) -> np.ndarray:
        """Return predicted TS Cartesian coordinates of shape (N, 3) in Angstroms."""


class ReactOTAdapter(GenerativeTSAdapter):
    """Adapter for React-OT (Optimal Transport Flow Matching for TS generation)."""

    model_name = "react_ot"

    def __init__(self, endpoint: str = "", local_predictor: Any = None):
        self.endpoint = endpoint
        self.local_predictor = local_predictor

    def predict_ts(
        self,
        symbols: list[str],
        reactant_pos: np.ndarray,
        product_pos: np.ndarray,
        *,
        reactant_smiles: str = "",
        product_smiles: str = "",
    ) -> np.ndarray:
        if self.local_predictor is not None:
            return np.asarray(
                self.local_predictor(symbols, reactant_pos, product_pos, reactant_smiles, product_smiles),
                dtype=float,
            )
        if self.endpoint:
            import httpx

            resp = httpx.post(
                self.endpoint,
                json={
                    "model": "react_ot",
                    "symbols": symbols,
                    "reactant_positions": reactant_pos.tolist(),
                    "product_positions": product_pos.tolist(),
                    "reactant_smiles": reactant_smiles,
                    "product_smiles": product_smiles,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            return np.asarray(resp.json()["ts_positions"], dtype=float)

        raise RuntimeError(
            "React-OT generative TS checkpoint/endpoint is not configured; falling back to Geodesic + CI-NEB."
        )


class TSDFMAdapter(GenerativeTSAdapter):
    """Adapter for TS-DFM (Diffusion/Flow Matching TS predictor)."""

    model_name = "ts_dfm"

    def __init__(self, endpoint: str = "", local_predictor: Any = None):
        self.endpoint = endpoint
        self.local_predictor = local_predictor

    def predict_ts(
        self,
        symbols: list[str],
        reactant_pos: np.ndarray,
        product_pos: np.ndarray,
        *,
        reactant_smiles: str = "",
        product_smiles: str = "",
    ) -> np.ndarray:
        if self.local_predictor is not None:
            return np.asarray(
                self.local_predictor(symbols, reactant_pos, product_pos, reactant_smiles, product_smiles),
                dtype=float,
            )
        if self.endpoint:
            import httpx

            resp = httpx.post(
                self.endpoint,
                json={
                    "model": "ts_dfm",
                    "symbols": symbols,
                    "reactant_positions": reactant_pos.tolist(),
                    "product_positions": product_pos.tolist(),
                    "reactant_smiles": reactant_smiles,
                    "product_smiles": product_smiles,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            return np.asarray(resp.json()["ts_positions"], dtype=float)

        raise RuntimeError(
            "TS-DFM generative TS checkpoint/endpoint is not configured; falling back to Geodesic + CI-NEB."
        )


def build_generative_ts_adapter(settings: Settings | None = None) -> GenerativeTSAdapter | None:
    cfg = settings or get_settings()
    if cfg.generative_ts_model == "disabled":
        return None
    if cfg.generative_ts_model == "ts_dfm":
        return TSDFMAdapter(endpoint=cfg.generative_ts_endpoint)
    return ReactOTAdapter(endpoint=cfg.generative_ts_endpoint)


def geodesic_interpolate_path(
    symbols: list[str],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    n_images: int = 9,
) -> list[np.ndarray]:
    """Generate a clash-free geodesic interpolated reaction path connecting r_pos -> p_pos.

    Uses `geodesic_interpolate` package when installed; otherwise computes a smooth
    pairwise-distance geodesic curve via SciPy optimization preserving realistic bond lengths
    (dramatically better than naive linear interpolation which can collapse atoms!).
    """
    try:
        from geodesic_interpolate.geodesic import Geodesic  # type: ignore
        from geodesic_interpolate.interpolation import redistribute  # type: ignore

        raw_path = redistribute(symbols, [r_pos, p_pos], n_images)
        geo = Geodesic(symbols, raw_path)
        smoothed = geo.smooth()
        return [np.asarray(img, dtype=float) for img in smoothed]
    except ImportError:
        pass

    n_atoms = len(symbols)
    # Initial linear guess
    ts_grid = np.linspace(0.0, 1.0, n_images)
    path = [(1.0 - t) * r_pos + t * p_pos for t in ts_grid]

    # Target pairwise distances interpolated smoothly between R and P
    d_r = np.linalg.norm(r_pos[:, None, :] - r_pos[None, :, :], axis=-1)
    d_p = np.linalg.norm(p_pos[:, None, :] - p_pos[None, :, :], axis=-1)
    tri_i, tri_j = np.triu_indices(n_atoms, k=1)
    d_r_vec = d_r[tri_i, tri_j]
    d_p_vec = d_p[tri_i, tri_j]

    # Optimize each intermediate image softly toward interpolated internal distances + smooth path anchor
    refined: list[np.ndarray] = [r_pos.copy()]
    for k in range(1, n_images - 1):
        t = float(ts_grid[k])
        target_d = np.maximum((1.0 - t) * d_r_vec + t * d_p_vec, 0.72)
        anchor = path[k]

        def _obj_and_grad(flat: np.ndarray) -> tuple[float, np.ndarray]:
            pts = flat.reshape(n_atoms, 3)
            diffs = pts[tri_i] - pts[tri_j]
            dists = np.sqrt(np.sum(diffs * diffs, axis=1) + 1e-12)
            err = dists - target_d
            loss_d = 0.5 * float(np.sum((err / target_d) ** 2))
            # Soft tether prevents global drift / rotation away from aligned endpoints
            disp_a = pts - anchor
            loss_a = 0.05 * float(np.sum(disp_a * disp_a))

            coeff = (err / (target_d * target_d * dists))[:, None]
            grad_pair = coeff * diffs
            grad = np.zeros_like(pts)
            np.add.at(grad, tri_i, grad_pair)
            np.add.at(grad, tri_j, -grad_pair)
            grad += 0.1 * disp_a
            return loss_d + loss_a, grad.reshape(-1)

        res = minimize(
            _obj_and_grad,
            anchor.reshape(-1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 40, "ftol": 1e-6},
        )
        refined.append(res.x.reshape(n_atoms, 3))

    refined.append(p_pos.copy())
    return refined


def run_ci_neb_guess(
    symbols: list[str],
    initial_path: list[np.ndarray],
    calc: Calculator,
    *,
    charge: int,
    spin_multiplicity: int,
    fmax: float = 0.10,
    steps: int = 55,
) -> tuple[Atoms, list[Atoms]]:
    """Run Climbing-Image NEB (ASE CI-NEB) to obtain a physically accurate TS guess."""
    try:
        from ase.mep import NEB
    except ImportError:
        from ase.neb import NEB  # type: ignore

    images: list[Atoms] = []
    for coords in initial_path:
        at = Atoms(symbols=symbols, positions=coords.copy())
        at.info["charge"] = int(charge)
        at.info["spin"] = int(spin_multiplicity)
        at.calc = calc
        images.append(at)

    neb = NEB(images, climb=True, allow_shared_calculator=True, method="improvedtangent")
    opt = FIRE(neb, logfile=None)
    try:
        opt.run(fmax=fmax, steps=steps)
    except Exception as exc:
        logger.warning("CI-NEB exited early (%s); proceeding with highest-energy image for Sella.", exc)

    energies = [float(img.get_potential_energy()) for img in images]
    interior_energies = energies[1:-1]
    ts_idx = 1 + int(np.argmax(interior_energies)) if interior_energies else int(np.argmax(energies))
    return images[ts_idx].copy(), images


def build_reactive_ts_seed(
    symbols: list[str],
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    calc: Calculator,
    reacting_bonds: list[tuple[int, int]] | None,
    *,
    charge: int,
    spin_multiplicity: int,
) -> Atoms:
    """Build a constraint-relaxed reactive TS guess targeting actual bond-forming distances.

    Escapes shallow pre-reaction VdW / rotational bumps (e.g. cyanide at 3.07 Å or OH- at 3.4 Å)
    by placing active forming/breaking bonds at ~1.28–1.35 * (r_i + r_j) while letting spectator
    atoms relax smoothly around them.
    """
    from ase.optimize import BFGS

    from backend.chem.bond_tracker import alvarez_radius
    from backend.chem.ts_refine_irc import RestrainedBondCalculator

    mid = 0.45 * r_pos + 0.55 * p_pos
    if not reacting_bonds:
        at = Atoms(symbols=symbols, positions=mid)
        at.info["charge"] = int(charge)
        at.info["spin"] = int(spin_multiplicity)
        return at

    restraints: list[tuple[int, int, float]] = []
    for i, j in reacting_bonds:
        r_sum = alvarez_radius(symbols[i]) + alvarez_radius(symbols[j])
        dr = float(np.linalg.norm(r_pos[j] - r_pos[i]))
        dp = float(np.linalg.norm(p_pos[j] - p_pos[i]))
        # Only restrain pairs that genuinely change distance across R -> P
        if abs(dr - dp) > 0.25:
            scale = 1.24 if (symbols[i] == "H" or symbols[j] == "H") else 1.32
            target_d = max(0.5 * (min(dr, dp) + min(max(dr, dp), 2.5 * r_sum)), scale * r_sum)
            target_d = min(max(target_d, scale * r_sum * 0.96), max(dr, dp) - 0.15)
            restraints.append((i, j, float(target_d)))

    seed = Atoms(symbols=symbols, positions=mid)
    seed.info["charge"] = int(charge)
    seed.info["spin"] = int(spin_multiplicity)
    if restraints:
        seed.calc = RestrainedBondCalculator(calc, restraints=restraints, k_spring=22.0)
        try:
            opt = BFGS(seed, logfile=None)
            opt.run(fmax=0.08, steps=35)
        except Exception as exc:
            logger.warning("Reactive TS seed relaxation stopped early: %s", exc)
    return Atoms(symbols=symbols, positions=seed.get_positions().copy())


def _energy_ev(atoms: Atoms, calc: Calculator, charge: int, spin_multiplicity: int) -> float:
    work = atoms.copy()
    work.info["charge"] = int(charge)
    work.info["spin"] = int(spin_multiplicity)
    work.calc = calc
    return float(work.get_potential_energy())


@dataclass
class TSRouterOutcome:
    lane_used: str  # "fast_lane" | "fallback_neb" | "fallback_gsm"
    fast_lane_model: str | None
    fallback_reason: str | None
    ts_atoms: Atoms
    freq_report: FrequencyReport
    imag_mode_cart: np.ndarray | None


def find_and_verify_ts(
    *,
    symbols: list[str],
    reactant_pos: np.ndarray,
    product_pos: np.ndarray,
    calc: Calculator,
    charge: int,
    spin_multiplicity: int,
    is_unimolecular: bool,
    reacting_bonds: list[tuple[int, int]] | None = None,
    reactant_smiles: str = "",
    product_smiles: str = "",
    fast_lane_adapter: GenerativeTSAdapter | None = None,
    settings: Settings | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
    force_reactive_seed: bool = False,
) -> TSRouterOutcome:
    """Execute Hybrid TS Engine: Fast Lane -> Sella -> Freq Check -> automatic Fallback Lane."""
    cfg = settings or get_settings()
    emit = progress_cb or (lambda stage, pct, msg: None)

    eligible, elig_reason = is_fast_lane_eligible(
        symbols=symbols,
        total_charge=charge,
        spin_multiplicity=spin_multiplicity,
        is_unimolecular=is_unimolecular,
    )

    adapter = fast_lane_adapter if fast_lane_adapter is not None else build_generative_ts_adapter(cfg)
    fallback_reason: str | None = None

    # ── Fast Lane (in-domain neutral C/H/N/O unimolecular) ────────────────────
    if not force_reactive_seed and eligible and adapter is not None:
        emit("ts_fast_lane", 42, f"Fast Lane ({adapter.model_name}): generating TS guess...")
        try:
            ts_coords = adapter.predict_ts(
                symbols,
                reactant_pos,
                product_pos,
                reactant_smiles=reactant_smiles,
                product_smiles=product_smiles,
            )
            ts_guess = Atoms(symbols=symbols, positions=ts_coords)
            emit("sella_refine", 52, "Refining Fast Lane TS guess with Sella (order=1)...")
            refined = refine_ts_with_sella(ts_guess, calc, charge=charge, spin_multiplicity=spin_multiplicity)
            emit("hessian_check", 60, "Computing Hessian to verify exactly 1 imaginary frequency on reacting bonds...")
            freq_report, imag_mode = verify_ts_frequencies(
                refined,
                calc,
                charge=charge,
                spin_multiplicity=spin_multiplicity,
                min_imag_cm1=cfg.ts_min_imag_freq_cm1,
                reacting_bonds=reacting_bonds,
            )
            if freq_report.verified_ts and imag_mode is not None:
                return TSRouterOutcome(
                    lane_used="fast_lane",
                    fast_lane_model=adapter.model_name,
                    fallback_reason=None,
                    ts_atoms=refined,
                    freq_report=freq_report,
                    imag_mode_cart=imag_mode,
                )
            fallback_reason = f"Fast Lane ({adapter.model_name}) failed Hessian check: {freq_report.reason}"
            logger.info("Auto-routing to Fallback Lane: %s", fallback_reason)
        except Exception as exc:
            fallback_reason = f"Fast Lane ({adapter.model_name}) failed: {exc}"
            logger.info("Auto-routing to Fallback Lane: %s", fallback_reason)
    elif not eligible:
        fallback_reason = f"Out of Fast Lane domain ({elig_reason})."
    else:
        fallback_reason = "Fast Lane disabled."

    if force_reactive_seed:
        emit("ci_neb", 58, "Re-seeding reactive bond-forming TS guess to escape shallow VdW well...")
        seed_atoms = build_reactive_ts_seed(
            symbols,
            reactant_pos,
            product_pos,
            calc,
            reacting_bonds,
            charge=charge,
            spin_multiplicity=spin_multiplicity,
        )
        emit("sella_refine", 68, "Refining reactive TS seed with Sella (order=1)...")
        refined = refine_ts_with_sella(seed_atoms, calc, charge=charge, spin_multiplicity=spin_multiplicity)
        emit("hessian_check", 76, "Verifying Hessian imaginary mode on re-seeded TS...")
        freq_report, imag_mode = verify_ts_frequencies(
            refined,
            calc,
            charge=charge,
            spin_multiplicity=spin_multiplicity,
            min_imag_cm1=cfg.ts_min_imag_freq_cm1,
            reacting_bonds=reacting_bonds,
        )
        return TSRouterOutcome(
            lane_used="fallback_neb",
            fast_lane_model=adapter.model_name if (eligible and adapter is not None) else None,
            fallback_reason=fallback_reason,
            ts_atoms=refined,
            freq_report=freq_report,
            imag_mode_cart=imag_mode,
        )

    # ── Fallback Lane: Geodesic Interpolation -> CI-NEB -> Sella -> Hessian ──
    emit("geodesic", 44, "Running Geodesic Interpolation between docked complexes...")
    geo_path = geodesic_interpolate_path(symbols, reactant_pos, product_pos, n_images=9)

    emit("ci_neb", 55, "Running CI-NEB string search for transition state guess...")
    ts_guess, _ = run_ci_neb_guess(
        symbols,
        geo_path,
        calc,
        charge=charge,
        spin_multiplicity=spin_multiplicity,
    )

    emit("sella_refine", 66, "Refining CI-NEB peak with Sella saddle-point optimizer (order=1)...")
    refined = refine_ts_with_sella(ts_guess, calc, charge=charge, spin_multiplicity=spin_multiplicity)

    emit("hessian_check", 74, "Computing Hessian to verify exactly 1 imaginary frequency on reacting bonds...")
    freq_report, imag_mode = verify_ts_frequencies(
        refined,
        calc,
        charge=charge,
        spin_multiplicity=spin_multiplicity,
        min_imag_cm1=cfg.ts_min_imag_freq_cm1,
        reacting_bonds=reacting_bonds,
    )

    # Shallow VdW-bump rescue: if Sella landed near zero barrier or failed verification,
    # try a constraint-relaxed reactive TS seed targeting actual bond-forming distances!
    if reacting_bonds:
        try:
            r_atoms = Atoms(symbols=symbols, positions=reactant_pos)
            e_r = _energy_ev(r_atoms, calc, charge, spin_multiplicity)
            e_ts = _energy_ev(refined, calc, charge, spin_multiplicity)
            est_barrier_kcal = (e_ts - e_r) * 23.060548867
        except Exception:
            est_barrier_kcal = 999.0

        if (not freq_report.verified_ts) or est_barrier_kcal < 0.5:
            logger.info(
                "Initial TS candidate looks weak (verified=%s, est_barrier=%.2f kcal/mol); attempting reactive TS seed rescue.",
                freq_report.verified_ts,
                est_barrier_kcal,
            )
            emit("ci_neb", 62, "Rescuing shallow saddle candidate with reactive bond-distance TS seed...")
            try:
                seed_atoms = build_reactive_ts_seed(
                    symbols,
                    reactant_pos,
                    product_pos,
                    calc,
                    reacting_bonds,
                    charge=charge,
                    spin_multiplicity=spin_multiplicity,
                )
                rescued = refine_ts_with_sella(seed_atoms, calc, charge=charge, spin_multiplicity=spin_multiplicity)
                rescued_freq, rescued_mode = verify_ts_frequencies(
                    rescued,
                    calc,
                    charge=charge,
                    spin_multiplicity=spin_multiplicity,
                    min_imag_cm1=cfg.ts_min_imag_freq_cm1,
                    reacting_bonds=reacting_bonds,
                )
                e_rescued = _energy_ev(rescued, calc, charge, spin_multiplicity)
                rescued_barrier_kcal = (e_rescued - e_r) * 23.060548867
                take_rescued = (
                    (rescued_freq.verified_ts and rescued_barrier_kcal >= 0.5)
                    and not (freq_report.verified_ts and est_barrier_kcal >= 0.5)
                ) or (
                    not freq_report.verified_ts
                    and not rescued_freq.verified_ts
                    and rescued_barrier_kcal >= 0.5
                    and est_barrier_kcal < 0.5
                )
                if take_rescued:
                    refined = rescued
                    freq_report = rescued_freq
                    imag_mode = rescued_mode
            except Exception as exc:
                logger.warning("Reactive TS seed rescue failed (%s); keeping initial candidate.", exc)

    return TSRouterOutcome(
        lane_used="fallback_neb",
        fast_lane_model=adapter.model_name if (eligible and adapter is not None) else None,
        fallback_reason=fallback_reason,
        ts_atoms=refined,
        freq_report=freq_report,
        imag_mode_cart=imag_mode,
    )
