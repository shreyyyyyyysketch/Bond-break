"""ASE MLIP, xTB-ALPB, and Delta-Solvation calculators with Physics-Aware Solvation Routing.

Key components:
- `DeltaSolvationCalculator`:
      E_tot = E_MLIP_gas + (E_xTB_ALPB - E_xTB_gas)
      F_tot = F_MLIP_gas + (F_xTB_ALPB - F_xTB_gas)
  Used during Sella & IRC for ionic / charge-separating reactions!
- Neutral reactions: gas-phase MLIP TS refinement + IRC, followed by single-point xTB-ALPB
  energy corrections along the trajectory frames.
- Adapter loaders for MACE-OMol25 (`mace_omol`), AIMNet2 (`aimnet2`), and xTB-ALPB (`tblite` / `xtb`).
- `DoubleWellMockCalculator`: strictly for unit tests & explicit `MLIP_BACKEND=mock` dry runs.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

EV_TO_KCAL = 23.060548867

SUPPORTED_SOLVENTS = frozenset(
    {
        "gas",
        "water",
        "acetonitrile",
        "dmso",
        "ethanol",
        "methanol",
        "thf",
        "chloroform",
        "dcm",
        "toluene",
        "hexane",
        "acetone",
        "dmf",
        "ether",
    }
)


class DeltaSolvationCalculator(Calculator):
    """Composite ASE calculator coupling gas-phase MLIP with analytical xTB-ALPB delta-solvation.

    E_tot = E_MLIP_gas + (E_xTB_ALPB - E_xTB_gas)
    F_tot = F_MLIP_gas + (F_xTB_ALPB - F_xTB_gas)
    """

    implemented_properties = ["energy", "forces", "free_energy"]

    def __init__(
        self,
        mlip_calc: Calculator,
        xtb_solv_calc: Calculator,
        xtb_gas_calc: Calculator,
        solvent: str = "water",
        charge: int = 0,
        spin_multiplicity: int = 1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.mlip_calc = mlip_calc
        self.xtb_solv_calc = xtb_solv_calc
        self.xtb_gas_calc = xtb_gas_calc
        self.solvent = solvent
        self.charge = int(charge)
        self.spin_multiplicity = int(spin_multiplicity)

    def _eval(self, calc: Calculator, atoms: Atoms) -> tuple[float, np.ndarray]:
        work = atoms.copy()
        work.info["charge"] = self.charge
        work.info["spin"] = self.spin_multiplicity
        work.calc = calc
        e = float(work.get_potential_energy())
        f = np.asarray(work.get_forces(), dtype=float).copy()
        return e, f

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
        e_mlip, f_mlip = self._eval(self.mlip_calc, self.atoms)
        e_xtb_solv, f_xtb_solv = self._eval(self.xtb_solv_calc, self.atoms)
        e_xtb_gas, f_xtb_gas = self._eval(self.xtb_gas_calc, self.atoms)

        e_tot = e_mlip + (e_xtb_solv - e_xtb_gas)
        f_tot = f_mlip + (f_xtb_solv - f_xtb_gas)

        self.results["energy"] = float(e_tot)
        self.results["free_energy"] = float(e_tot)
        self.results["forces"] = f_tot


class DoubleWellMockCalculator(Calculator):
    """Smooth analytic 3D reactive potential (STRICTLY for tests & MLIP_BACKEND=mock dry-runs).

    Translationally invariant double-well along the R -> P reaction coordinate with harmonic
    orthogonal confinement so that:
    - Reactant and Product are genuine local minima.
    - The midpoint saddle is a TRUE index-1 saddle point (EXACTLY 1 imaginary frequency > 50 cm^-1!).
    - Sella converges cleanly, Hessian verification passes, and bidirectional IRC connects R <-> P!
    """

    implemented_properties = ["energy", "forces", "free_energy"]

    def __init__(
        self,
        r_pos: np.ndarray,
        p_pos: np.ndarray,
        barrier_ev: float = 0.85,
        delta_e_ev: float = -0.25,
        k_perp: float | None = None,
        solvation_shift_ev: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        r_arr = np.asarray(r_pos, dtype=float)
        p_arr = np.asarray(p_pos, dtype=float)
        self.r_pos = r_arr - r_arr.mean(axis=0, keepdims=True)
        self.p_pos = p_arr - p_arr.mean(axis=0, keepdims=True)
        self.barrier_ev = float(barrier_ev)
        self.delta_e_ev = float(delta_e_ev)
        self.solvation_shift_ev = float(solvation_shift_ev)

        diff = self.p_pos - self.r_pos
        norm = float(np.linalg.norm(diff))
        if norm < 1e-6:
            diff = np.zeros_like(self.r_pos)
            diff[0, 0] = 1.0
            norm = 1.0
        self.mid_pos = 0.5 * (self.r_pos + self.p_pos)
        self.axis = diff / norm  # unit vector in 3N-space
        self.half_span = 0.5 * norm
        # Keep orthogonal valley well-conditioned for both short (HCN) and wide (Diels-Alder) paths
        self.k_perp = float(k_perp) if k_perp is not None else max(0.8, min(6.0, 12.0 * self.barrier_ev / (self.half_span ** 2)))

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
        pos = self.atoms.get_positions()
        # Subtract centroid so energy & forces are strictly translationally invariant
        pos_c = pos - pos.mean(axis=0, keepdims=True)
        disp = pos_c - self.mid_pos

        # Reaction coordinate s in [-1, 1] roughly at R=-1, TS=0, P=+1
        proj = float(np.sum(disp * self.axis))
        s = proj / self.half_span
        perp = disp - proj * self.axis

        # Double-well along s: V(s) = barrier * (s^2 - 1)^2 + 0.5 * delta_e * s
        v_s = self.barrier_ev * (s * s - 1.0) ** 2 + 0.5 * self.delta_e_ev * s
        dv_ds = 4.0 * self.barrier_ev * s * (s * s - 1.0) + 0.5 * self.delta_e_ev
        dv_dproj = dv_ds / self.half_span

        # Harmonic orthogonal confinement + tiny solvation bias on coordinate
        v_perp = 0.5 * self.k_perp * float(np.sum(perp * perp))
        v_solv = self.solvation_shift_ev * (0.5 * (s + 1.0))

        energy = float(v_s + v_perp + v_solv)
        grad = (dv_dproj + self.solvation_shift_ev / (2.0 * self.half_span)) * self.axis + self.k_perp * perp
        # Project gradient to zero-net-force subspace matching centroid subtraction
        grad = grad - grad.mean(axis=0, keepdims=True)
        forces = -grad

        self.results["energy"] = energy
        self.results["free_energy"] = energy
        self.results["forces"] = forces


class MockSolventPerturbationCalc(Calculator):
    """Lightweight translationally-invariant analytic xTB-ALPB stand-in for unit tests."""

    implemented_properties = ["energy", "forces", "free_energy"]

    def __init__(self, scale: float = 0.0, **kwargs: Any):
        super().__init__(**kwargs)
        self.scale = float(scale)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
        pos = self.atoms.get_positions()
        pos_c = pos - pos.mean(axis=0, keepdims=True)
        charge = float(self.atoms.info.get("charge", 0))
        # Smooth Born-like gyration energy: strictly conservative & translationally invariant
        r2 = float(np.sum(pos_c * pos_c))
        k = self.scale * (1.0 + 0.5 * abs(charge))
        energy = -0.5 * k * r2
        forces = k * pos_c
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        self.results["forces"] = forces


def _load_mace_omol_calculator(charge: int, spin_multiplicity: int, model_path: str = "") -> Calculator:
    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available; skipping GPU MACE-OMol25 load.")

    from mace.calculators import MACECalculator, mace_omol  # type: ignore

    if model_path:
        return MACECalculator(model_paths=model_path, device="cuda", default_dtype="float64")
    try:
        return mace_omol(model="extra_large", device="cuda", default_dtype="float64")
    except TypeError:
        return mace_omol(device="cuda")


def _load_aimnet2_calculator(charge: int, spin_multiplicity: int, model_path: str = "") -> Calculator:
    from aimnet2calc import AIMNet2ASE  # type: ignore

    calc = AIMNet2ASE(model_path or "aimnet2")
    calc.do_reset()
    calc.set_charge(charge)
    calc.set_mult(spin_multiplicity)
    return calc


def detect_charge_separation(reactant_smiles: str, product_smiles: str) -> bool:
    """Return True if any fragment on either side carries a non-zero formal charge.

    Catches neutral-net zwitterions / ion-pair formations like
    `CH3COOH + CH3NH2 >> CH3COO- + CH3NH3+` where total_charge == 0.
    """
    from rdkit import Chem

    for side in (reactant_smiles, product_smiles):
        for part in (side or "").split("."):
            s = part.strip()
            if not s:
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            if Chem.GetFormalCharge(mol) != 0:
                return True
            if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
                return True
    return False


class RetryingTBLiteCalculator(Calculator):
    """Wrapper around TBLite that escalates Fermi smearing & damping on SCF non-convergence."""

    implemented_properties = ["energy", "forces", "free_energy"]

    _SCF_LADDER = (
        (600.0, 0.40, 260),
        (1500.0, 0.20, 360),
    )

    def __init__(
        self,
        *,
        method: str,
        charge: int,
        spin_multiplicity: int,
        norm_solv: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.method = method
        self.charge = int(charge)
        self.spin_multiplicity = int(spin_multiplicity)
        self.norm_solv = norm_solv
        self._active_level = 0
        self._inner = self._make_inner(0)

    def _make_inner(self, level: int) -> Calculator:
        from tblite.ase import TBLite  # type: ignore

        etemp, damping, max_iter = self._SCF_LADDER[level]
        kw: dict[str, Any] = {
            "method": self.method,
            "charge": self.charge,
            "multiplicity": self.spin_multiplicity,
            "electronic_temperature": etemp,
            "mixer_damping": damping,
            "max_iterations": max_iter,
            "verbosity": 0,
        }
        if self.norm_solv:
            kw["solvation"] = ("alpb", self.norm_solv)
        return TBLite(**kw)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        from ase.calculators.calculator import CalculationFailed

        props = properties or ["energy", "forces"]
        super().calculate(atoms, props, system_changes)

        last_exc: Exception | None = None
        for level in range(self._active_level, len(self._SCF_LADDER)):
            if level != self._active_level:
                self._inner = self._make_inner(level)
                self._active_level = level
            try:
                work = self.atoms.copy()
                work.calc = self._inner
                energy = float(work.get_potential_energy())
                forces = np.asarray(work.get_forces(), dtype=float).copy()
                self.results["energy"] = energy
                self.results["free_energy"] = energy
                self.results["forces"] = forces
                return
            except CalculationFailed as exc:
                last_exc = exc
                if "SCF" not in str(exc) and "converg" not in str(exc).lower():
                    raise
                logger.warning(
                    "TBLite SCF failed at level %d (%s); escalating Fermi smearing/damping...",
                    level,
                    exc,
                )
        # Drop back to level 0 on next call only if caller resets; otherwise raise
        assert last_exc is not None
        raise last_exc


def _load_xtb_calculator(solvent: str | None, charge: int, spin_multiplicity: int, method: str = "GFN2-xTB") -> Calculator:
    """Load TBLite (with SCF retry ladder) or xTB-python calculator with optional ALPB solvation."""
    uhf = max(0, spin_multiplicity - 1)
    norm_solv = None if (not solvent or solvent.lower() == "gas") else solvent.lower()

    try:
        import tblite.ase  # type: ignore # noqa: F401

        return RetryingTBLiteCalculator(
            method=method,
            charge=int(charge),
            spin_multiplicity=int(spin_multiplicity),
            norm_solv=norm_solv,
        )
    except ImportError:
        pass

    from xtb.ase.calculator import XTB  # type: ignore

    kwargs_xtb: dict[str, Any] = {"method": method.replace("-", "")}
    if norm_solv:
        kwargs_xtb["solvent"] = norm_solv
    calc = XTB(**kwargs_xtb)
    _ = uhf
    return calc


def build_calculator_bundle(
    *,
    charge: int,
    spin_multiplicity: int,
    solvent: str,
    is_ionic: bool,
    r_pos: np.ndarray | None = None,
    p_pos: np.ndarray | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Physics-Aware Solvation Router.

    - Neutral reactions (`not is_ionic and charge == 0`):
        gas-phase MLIP for TS/IRC + single-point xTB-ALPB energy corrections along trajectory.
    - Ionic / charge-separating reactions (`is_ionic or charge != 0`) in solvent != "gas":
        `DeltaSolvationCalculator` combining MLIP gas-phase + (xTB_ALPB - xTB_gas) gradients,
        with graceful fallback to ALPB-xTB if MLIP backend is unavailable.
    """
    cfg = settings or get_settings()
    norm_solv = (solvent or "gas").strip().lower()
    use_solvation = norm_solv != "gas"
    route_delta = use_solvation and (is_ionic or charge != 0)

    # Explicit mock mode for automated tests & local CPU dry-runs
    if cfg.mlip_backend == "mock":
        if r_pos is None or p_pos is None:
            raise ValueError("Mock calculator requires r_pos and p_pos reference arrays.")
        mlip_gas = DoubleWellMockCalculator(r_pos=r_pos, p_pos=p_pos)
        if route_delta:
            xtb_solv = MockSolventPerturbationCalc(scale=0.04)
            xtb_gas = MockSolventPerturbationCalc(scale=0.01)
            active = DeltaSolvationCalculator(
                mlip_calc=mlip_gas,
                xtb_solv_calc=xtb_solv,
                xtb_gas_calc=xtb_gas,
                solvent=norm_solv,
                charge=charge,
                spin_multiplicity=spin_multiplicity,
            )
            return {
                "calculator": active,
                "gas_calculator": mlip_gas,
                "sp_solv_calculator": xtb_solv,
                "sp_gas_calculator": xtb_gas,
                "solvation_mode": "delta_solvation",
                "calculator_used": "mock_mlip+delta_solvation",
            }
        if use_solvation:
            return {
                "calculator": mlip_gas,
                "gas_calculator": mlip_gas,
                "sp_solv_calculator": MockSolventPerturbationCalc(scale=0.03),
                "sp_gas_calculator": MockSolventPerturbationCalc(scale=0.01),
                "solvation_mode": "gas_plus_sp_alpb",
                "calculator_used": "mock_mlip+sp_alpb",
            }
        return {
            "calculator": mlip_gas,
            "gas_calculator": mlip_gas,
            "sp_solv_calculator": None,
            "sp_gas_calculator": None,
            "solvation_mode": "gas_only",
            "calculator_used": "mock_mlip",
        }

    # Production GPU MLIP path
    mlip_calc: Calculator | None = None
    mlip_name = cfg.mlip_backend
    try:
        if cfg.mlip_backend == "mace_omol":
            mlip_calc = _load_mace_omol_calculator(charge, spin_multiplicity, cfg.mace_model_path)
            mlip_name = "mace_omol25"
        elif cfg.mlip_backend == "aimnet2":
            mlip_calc = _load_aimnet2_calculator(charge, spin_multiplicity, cfg.aimnet2_model_path)
            mlip_name = "aimnet2"
    except Exception as exc:
        logger.warning("Primary MLIP backend '%s' unavailable: %s", cfg.mlip_backend, exc)

    if route_delta:
        try:
            xtb_solv = _load_xtb_calculator(norm_solv, charge, spin_multiplicity, cfg.xtb_method)
            xtb_gas = _load_xtb_calculator("gas", charge, spin_multiplicity, cfg.xtb_method)
            if mlip_calc is not None:
                active = DeltaSolvationCalculator(
                    mlip_calc=mlip_calc,
                    xtb_solv_calc=xtb_solv,
                    xtb_gas_calc=xtb_gas,
                    solvent=norm_solv,
                    charge=charge,
                    spin_multiplicity=spin_multiplicity,
                )
                return {
                    "calculator": active,
                    "gas_calculator": mlip_calc,
                    "sp_solv_calculator": xtb_solv,
                    "sp_gas_calculator": xtb_gas,
                    "solvation_mode": "delta_solvation",
                    "calculator_used": f"{mlip_name}+delta_xtb_alpb({norm_solv})",
                }
            # Graceful fallback to ALPB-xTB for ionic systems when MLIP unavailable
            return {
                "calculator": xtb_solv,
                "gas_calculator": xtb_gas,
                "sp_solv_calculator": xtb_solv,
                "sp_gas_calculator": xtb_gas,
                "solvation_mode": "alpb_xtb_fallback",
                "calculator_used": f"xtb_alpb({norm_solv})_fallback",
            }
        except Exception as exc:
            logger.warning("xTB-ALPB unavailable for Delta-Solvation fallback: %s", exc)
            if mlip_calc is not None:
                return {
                    "calculator": mlip_calc,
                    "gas_calculator": mlip_calc,
                    "sp_solv_calculator": None,
                    "sp_gas_calculator": None,
                    "solvation_mode": "gas_only",
                    "calculator_used": f"{mlip_name}_gas_no_xtb",
                }
            raise RuntimeError(
                "No quantum/MLIP calculator backend is installed on this host. "
                "Install the GPU extras (`mace-torch` / `tblite`) on a GPU worker, "
                "or set MLIP_BACKEND=mock for local dry-run testing."
            ) from exc

    if mlip_calc is None:
        try:
            xtb_gas = _load_xtb_calculator("gas", charge, spin_multiplicity, cfg.xtb_method)
            sp_solv = None
            solv_mode = "gas_only"
            calc_label = "gfn2_xtb_fallback"
            if use_solvation:
                sp_solv = _load_xtb_calculator(norm_solv, charge, spin_multiplicity, cfg.xtb_method)
                solv_mode = "gas_plus_sp_alpb"
                calc_label = f"gfn2_xtb+sp_alpb({norm_solv})_fallback"
            return {
                "calculator": xtb_gas,
                "gas_calculator": xtb_gas,
                "sp_solv_calculator": sp_solv,
                "sp_gas_calculator": xtb_gas if use_solvation else None,
                "solvation_mode": solv_mode,
                "calculator_used": calc_label,
            }
        except Exception as exc:
            raise RuntimeError(
                f"MLIP backend '{cfg.mlip_backend}' is not available on this host and xTB fallback failed: {exc}"
            ) from exc

    sp_solv = None
    sp_gas = None
    solv_mode = "gas_only"
    if use_solvation:
        try:
            sp_solv = _load_xtb_calculator(norm_solv, charge, spin_multiplicity, cfg.xtb_method)
            sp_gas = _load_xtb_calculator("gas", charge, spin_multiplicity, cfg.xtb_method)
            solv_mode = "gas_plus_sp_alpb"
        except Exception as exc:
            logger.warning("Single-point xTB-ALPB unavailable; returning gas-phase energies: %s", exc)

    return {
        "calculator": mlip_calc,
        "gas_calculator": mlip_calc,
        "sp_solv_calculator": sp_solv,
        "sp_gas_calculator": sp_gas,
        "solvation_mode": solv_mode,
        "calculator_used": mlip_name,
    }


def apply_single_point_solvation(
    symbols: list[str],
    frames: list[np.ndarray],
    energies_gas_ev: list[float],
    sp_solv_calc: Calculator | None,
    sp_gas_calc: Calculator | None,
    charge: int,
    spin_multiplicity: int,
) -> list[float]:
    """Compute ΔG_solv = E_xTB_ALPB - E_xTB_gas single-point correction per frame."""
    if sp_solv_calc is None or sp_gas_calc is None:
        return list(energies_gas_ev)

    solvated: list[float] = []
    for pos, e_gas in zip(frames, energies_gas_ev):
        atoms_s = Atoms(symbols=symbols, positions=pos)
        atoms_s.info["charge"] = int(charge)
        atoms_s.info["spin"] = int(spin_multiplicity)
        atoms_s.calc = sp_solv_calc

        atoms_g = Atoms(symbols=symbols, positions=pos)
        atoms_g.info["charge"] = int(charge)
        atoms_g.info["spin"] = int(spin_multiplicity)
        atoms_g.calc = sp_gas_calc

        delta = float(atoms_s.get_potential_energy()) - float(atoms_g.get_potential_energy())
        solvated.append(float(e_gas + delta))
    return solvated
