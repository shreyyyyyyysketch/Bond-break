"""RRHO thermochemistry (with Grimme quasi-RRHO damping) and Eyring kinetics.

Implements rigid-rotor harmonic-oscillator (RRHO) thermodynamic corrections at
arbitrary temperature and pressure using CODATA 2018 constants and atomic masses
from ``ase.data``. Low-frequency vibrational modes below 100 cm^-1 are smoothly
interpolated toward the free-rotor entropy limit per Grimme (2012) so soft
torsions and residual modes never cause entropy blow-up.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from ase.data import atomic_masses, atomic_numbers, covalent_radii

# ---------------------------------------------------------------------------
# CODATA 2018 physical constants (SI units)
# ---------------------------------------------------------------------------
H_PLANCK: float = 6.62607015e-34        # J·s
K_BOLTZ: float = 1.380649e-23           # J/K
C_LIGHT_M_S: float = 299792458.0        # m/s
C_LIGHT_CM_S: float = 29979245800.0     # cm/s
N_AVOGADRO: float = 6.02214076e23       # mol^-1
R_GAS_J: float = K_BOLTZ * N_AVOGADRO   # J/(mol·K)
CAL_TO_J: float = 4.184                 # J/cal (thermochemical)
R_GAS_CAL: float = R_GAS_J / CAL_TO_J   # cal/(mol·K)
R_GAS_KCAL: float = R_GAS_CAL / 1000.0  # kcal/(mol·K)
ATM_TO_PA: float = 101325.0             # Pa/atm
AMU_TO_KG: float = 1.66053906660e-27    # kg/amu
ANG_TO_M: float = 1.0e-10               # m/Å

J_MOL_TO_KCAL_MOL: float = 1.0 / (CAL_TO_J * 1000.0)
J_MOL_TO_CAL_MOL: float = 1.0 / CAL_TO_J

# Grimme (2012) quasi-RRHO defaults (Chem. Eur. J. 18, 9955-9964)
QRRHO_CUTOFF_CM1: float = 100.0
QRRHO_ALPHA: float = 4.0
QRRHO_B_AV_KG_M2: float = 1.0e-44

# Kinetics clamping thresholds
DIFFUSION_LIMIT_K_S_INV: float = 1.0e10
MIN_DISPLAY_K_S_INV: float = 1.0e-12
DIFFUSION_LIMITED_LABEL: str = "Diffusion-limited (<1 ns)"


def _get_atomic_masses_amu(symbols: list[str]) -> np.ndarray:
    """Return atomic masses in amu for a list of element symbols."""
    masses = np.empty(len(symbols), dtype=float)
    for i, sym in enumerate(symbols):
        z = atomic_numbers.get(sym)
        if z is None or z <= 0:
            raise ValueError(f"Unknown chemical element symbol: {sym!r}")
        masses[i] = float(atomic_masses[z])
    return masses


def _principal_moments_amu_ang2(
    masses_amu: np.ndarray, positions_ang: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Compute sorted principal moments of inertia (amu·Å²) and linearity."""
    n_atoms = len(masses_amu)
    if n_atoms <= 1:
        return np.zeros(3, dtype=float), False

    total_mass = float(np.sum(masses_amu))
    com = np.sum(masses_amu[:, None] * positions_ang, axis=0) / total_mass
    dr = positions_ang - com

    inertia = np.zeros((3, 3), dtype=float)
    x, y, z = dr[:, 0], dr[:, 1], dr[:, 2]
    inertia[0, 0] = float(np.sum(masses_amu * (y * y + z * z)))
    inertia[1, 1] = float(np.sum(masses_amu * (x * x + z * z)))
    inertia[2, 2] = float(np.sum(masses_amu * (x * x + y * y)))
    inertia[0, 1] = inertia[1, 0] = float(-np.sum(masses_amu * x * y))
    inertia[0, 2] = inertia[2, 0] = float(-np.sum(masses_amu * x * z))
    inertia[1, 2] = inertia[2, 1] = float(-np.sum(masses_amu * y * z))

    eigvals = np.clip(np.sort(np.linalg.eigvalsh(inertia)), 0.0, None)
    if n_atoms == 2:
        return eigvals, True

    i_min, i_max = float(eigvals[0]), float(eigvals[2])
    is_linear = i_max > 0.0 and i_min <= max(1.0e-3, 1.0e-4 * i_max)
    return eigvals, is_linear


def _grimme_qrrho_entropy_j_mol_k(
    nu_cm1: float,
    temperature_k: float,
    *,
    cutoff_cm1: float = QRRHO_CUTOFF_CM1,
    alpha: float = QRRHO_ALPHA,
    b_av_kg_m2: float = QRRHO_B_AV_KG_M2,
) -> float:
    """Compute Grimme quasi-RRHO vibrational entropy (J/(mol·K)) for one real mode."""
    theta_v = (H_PLANCK * C_LIGHT_CM_S * nu_cm1) / K_BOLTZ
    x = theta_v / temperature_k

    # Harmonic oscillator entropy S_V (guarded for high frequencies)
    if x > 500.0:
        s_vib = 0.0
    else:
        expm1_pos = math.expm1(x)
        term1 = x / expm1_pos if expm1_pos > 0.0 else 1.0
        neg_expm1 = -math.expm1(-x)
        term2 = math.log(neg_expm1) if neg_expm1 > 0.0 else 0.0
        s_vib = R_GAS_J * (term1 - term2)

    # Free-rotor entropy S_R (Grimme 2012, eq. 2)
    nu_hz = nu_cm1 * C_LIGHT_CM_S
    mu = H_PLANCK / (8.0 * math.pi * math.pi * nu_hz)
    mu_prime = (mu * b_av_kg_m2) / (mu + b_av_kg_m2)
    q_rot_free = math.sqrt(
        (8.0 * (math.pi ** 3) * mu_prime * K_BOLTZ * temperature_k)
        / (H_PLANCK * H_PLANCK)
    )
    s_rot_free = R_GAS_J * (0.5 + math.log(max(q_rot_free, 1.0e-300)))

    # Smooth interpolation weight w(nu) in [0, 1]
    ratio = cutoff_cm1 / nu_cm1
    if ratio > 1.0e6:
        weight = 0.0
    else:
        weight = 1.0 / (1.0 + (ratio ** alpha))

    return weight * s_vib + (1.0 - weight) * s_rot_free


def _count_fragments(symbols: list[str], positions_ang: np.ndarray) -> int:
    """Count covalently disconnected molecular fragments using ASE covalent radii."""
    n_atoms = len(symbols)
    if n_atoms <= 1:
        return n_atoms

    radii = np.empty(n_atoms, dtype=float)
    for i, sym in enumerate(symbols):
        z = atomic_numbers.get(sym, 0)
        r = float(covalent_radii[z]) if 0 < z < len(covalent_radii) else 0.0
        radii[i] = r if r > 0.0 else 0.75

    parent = list(range(n_atoms))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            dist = float(np.linalg.norm(positions_ang[i] - positions_ang[j]))
            if dist <= 1.35 * (radii[i] + radii[j]):
                union(i, j)

    return len({find(i) for i in range(n_atoms)})


def _format_half_life(half_life_s: float) -> str:
    """Format a half-life in seconds as a concise human-readable label."""
    if half_life_s < 1.0e-9:
        return "< 1 ns"
    if half_life_s < 1.0e-6:
        return f"{half_life_s * 1.0e9:.1f} ns"
    if half_life_s < 1.0e-3:
        return f"{half_life_s * 1.0e6:.1f} µs"
    if half_life_s < 1.0:
        return f"{half_life_s * 1.0e3:.1f} ms"
    if half_life_s < 60.0:
        return f"{half_life_s:.1f} s"
    if half_life_s < 3600.0:
        return f"{half_life_s / 60.0:.1f} min"
    if half_life_s < 86400.0:
        return f"{half_life_s / 3600.0:.1f} hr"
    seconds_per_year = 86400.0 * 365.25
    if half_life_s < seconds_per_year:
        return f"{half_life_s / 86400.0:.1f} d"
    years = half_life_s / seconds_per_year
    if years < 1.0e4:
        return f"{years:.1f} yr"
    exp = int(math.floor(math.log10(years)))
    return f"> 10^{exp} yr"


def compute_rrho_thermo(
    symbols: list[str],
    positions: np.ndarray,
    freqs_cm1: list[float],
    *,
    temperature_k: float = 298.15,
    pressure_atm: float = 1.0,
    spin_multiplicity: int = 1,
    is_ts: bool = False,
) -> dict[str, Any]:
    """Compute ideal-gas RRHO thermochemical corrections with Grimme qRRHO entropy.

    Parameters
    ----------
    symbols:
        Element symbols matching the rows of ``positions``.
    positions:
        Cartesian coordinates in Ångströms, shape ``(N, 3)``.
    freqs_cm1:
        Signed harmonic vibrational frequencies in cm⁻¹ (imaginary modes negative).
    temperature_k:
        Temperature in Kelvin (default ``298.15``).
    pressure_atm:
        Standard pressure in atmospheres (default ``1.0``).
    spin_multiplicity:
        Electronic spin multiplicity ``2S + 1`` (default ``1``).
    is_ts:
        If ``True``, explicitly discards the primary reaction-coordinate imaginary
        mode in addition to skipping all remaining non-positive modes.

    Returns
    -------
    dict[str, Any]
        Keys: ``zpe_kcal``, ``enthalpy_corr_kcal``, ``entropy_cal_mol_k``,
        ``t_delta_s_kcal``, ``gibbs_corr_kcal``, ``n_real_modes``, ``is_linear``.
    """
    if temperature_k <= 0.0:
        raise ValueError("temperature_k must be positive")
    if pressure_atm <= 0.0:
        raise ValueError("pressure_atm must be positive")

    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 2 or pos.shape != (len(symbols), 3):
        raise ValueError(
            f"positions must have shape ({len(symbols)}, 3), got {pos.shape}"
        )

    masses_amu = _get_atomic_masses_amu(symbols)
    total_mass_kg = float(np.sum(masses_amu)) * AMU_TO_KG
    pressure_pa = pressure_atm * ATM_TO_PA

    # 1. Translational contribution (Sackur-Tetrode)
    q_trans = (
        ((2.0 * math.pi * total_mass_kg * K_BOLTZ * temperature_k) / (H_PLANCK * H_PLANCK)) ** 1.5
        * (K_BOLTZ * temperature_k / pressure_pa)
    )
    e_trans_j = 1.5 * R_GAS_J * temperature_k
    s_trans_j = R_GAS_J * (math.log(max(q_trans, 1.0e-300)) + 2.5)

    # 2. Rotational contribution (rigid rotor; symmetry number sigma_r = 1)
    sigma_r = 1.0
    inertia_amu_ang2, is_linear = _principal_moments_amu_ang2(masses_amu, pos)
    inertia_kg_m2 = inertia_amu_ang2 * AMU_TO_KG * (ANG_TO_M * ANG_TO_M)

    if len(symbols) <= 1 or inertia_kg_m2[2] <= 0.0:
        e_rot_j = 0.0
        s_rot_j = 0.0
    elif is_linear:
        i_lin = 0.5 * float(inertia_kg_m2[1] + inertia_kg_m2[2])
        theta_r = (H_PLANCK * H_PLANCK) / (8.0 * math.pi * math.pi * i_lin * K_BOLTZ)
        q_rot = temperature_k / (sigma_r * theta_r)
        e_rot_j = R_GAS_J * temperature_k
        s_rot_j = R_GAS_J * (math.log(max(q_rot, 1.0e-300)) + 1.0)
    else:
        i_a, i_b, i_c = (
            float(inertia_kg_m2[0]),
            float(inertia_kg_m2[1]),
            float(inertia_kg_m2[2]),
        )
        pref = (H_PLANCK * H_PLANCK) / (8.0 * math.pi * math.pi * K_BOLTZ)
        theta_a = pref / i_a
        theta_b = pref / i_b
        theta_c = pref / i_c
        q_rot = (math.sqrt(math.pi) / sigma_r) * math.sqrt(
            (temperature_k ** 3) / (theta_a * theta_b * theta_c)
        )
        e_rot_j = 1.5 * R_GAS_J * temperature_k
        s_rot_j = R_GAS_J * (math.log(max(q_rot, 1.0e-300)) + 1.5)

    # 3. Electronic spin entropy
    s_elec_j = R_GAS_J * math.log(max(1, int(spin_multiplicity)))

    # 4. Vibrational contribution (skip imaginary modes; qRRHO entropy damping)
    raw_freqs = [float(f) for f in freqs_cm1 if math.isfinite(float(f))]
    if is_ts:
        neg_indices = [i for i, f in enumerate(raw_freqs) if f < 0.0]
        if neg_indices:
            most_neg_idx = min(neg_indices, key=lambda i: raw_freqs[i])
            raw_freqs.pop(most_neg_idx)

    real_freqs = [f for f in raw_freqs if f > 0.0]

    zpe_j = 0.0
    e_vib_thermal_j = 0.0
    s_vib_j = 0.0
    for nu_cm1 in real_freqs:
        theta_v = (H_PLANCK * C_LIGHT_CM_S * nu_cm1) / K_BOLTZ
        zpe_j += 0.5 * R_GAS_J * theta_v

        x = theta_v / temperature_k
        if x <= 500.0:
            denom = math.expm1(x)
            e_vib_thermal_j += (R_GAS_J * theta_v / denom) if denom > 0.0 else (R_GAS_J * temperature_k)

        s_vib_j += _grimme_qrrho_entropy_j_mol_k(nu_cm1, temperature_k)

    # H_corr = ZPE + E_trans + E_rot + E_vib_thermal + pV (= R*T)
    enthalpy_corr_j = zpe_j + e_trans_j + e_rot_j + e_vib_thermal_j + R_GAS_J * temperature_k
    entropy_j = s_trans_j + s_rot_j + s_vib_j + s_elec_j
    t_delta_s_j = temperature_k * entropy_j
    gibbs_corr_j = enthalpy_corr_j - t_delta_s_j

    return {
        "zpe_kcal": round(zpe_j * J_MOL_TO_KCAL_MOL, 4),
        "enthalpy_corr_kcal": round(enthalpy_corr_j * J_MOL_TO_KCAL_MOL, 4),
        "entropy_cal_mol_k": round(entropy_j * J_MOL_TO_CAL_MOL, 4),
        "t_delta_s_kcal": round(t_delta_s_j * J_MOL_TO_KCAL_MOL, 4),
        "gibbs_corr_kcal": round(gibbs_corr_j * J_MOL_TO_KCAL_MOL, 4),
        "n_real_modes": len(real_freqs),
        "is_linear": bool(is_linear),
    }


def compute_eyring_kinetics(
    delta_g_ddagger_kcal: float,
    *,
    temperature_k: float = 298.15,
) -> dict[str, Any]:
    """Compute Eyring transition-state rate constant and first-order half-life.

    Uses ``k = (k_B * T / h) * exp(-ΔG‡ / (R * T))`` with diffusion-limited
    clamping for ``ΔG‡ <= 0`` and overflow/underflow-safe handling for extreme
    barriers.
    """
    if temperature_k <= 0.0:
        raise ValueError("temperature_k must be positive")

    dg = float(delta_g_ddagger_kcal)
    if dg <= 0.0:
        return {
            "k_s_inv": DIFFUSION_LIMIT_K_S_INV,
            "half_life_s": math.log(2.0) / DIFFUSION_LIMIT_K_S_INV,
            "half_life_label": DIFFUSION_LIMITED_LABEL,
        }

    prefactor = (K_BOLTZ * temperature_k) / H_PLANCK
    exponent = -dg / (R_GAS_KCAL * temperature_k)

    if exponent < -700.0:
        k_s_inv = 0.0
    else:
        k_s_inv = prefactor * math.exp(exponent)

    if k_s_inv < MIN_DISPLAY_K_S_INV:
        return {
            "k_s_inv": float(k_s_inv),
            "half_life_s": None,
            "half_life_label": "> 10^4 yr",
        }

    half_life_s = math.log(2.0) / k_s_inv
    return {
        "k_s_inv": float(k_s_inv),
        "half_life_s": float(half_life_s),
        "half_life_label": _format_half_life(half_life_s),
    }


def compute_reaction_thermochemistry(
    *,
    symbols: list[str],
    r_pos: np.ndarray,
    ts_pos: np.ndarray | None,
    p_pos: np.ndarray | None,
    r_freqs_cm1: list[float] | None,
    ts_freqs_cm1: list[float] | None,
    p_freqs_cm1: list[float] | None,
    elec_barrier_kcal: float,
    elec_rxn_energy_kcal: float,
    spin_multiplicity: int = 1,
    is_barrierless: bool = False,
    temperature_k: float = 298.15,
) -> dict[str, Any]:
    """Assemble reaction thermochemistry and Eyring kinetics matching ``ThermoReport``."""
    r_arr = np.asarray(r_pos, dtype=float)
    ts_arr = np.asarray(ts_pos, dtype=float) if ts_pos is not None else None
    p_arr = np.asarray(p_pos, dtype=float) if p_pos is not None else None

    r_th = (
        compute_rrho_thermo(
            symbols,
            r_arr,
            r_freqs_cm1,
            temperature_k=temperature_k,
            spin_multiplicity=spin_multiplicity,
            is_ts=False,
        )
        if r_freqs_cm1
        else None
    )
    ts_th = (
        compute_rrho_thermo(
            symbols,
            ts_arr,
            ts_freqs_cm1,
            temperature_k=temperature_k,
            spin_multiplicity=spin_multiplicity,
            is_ts=True,
        )
        if (ts_arr is not None and ts_freqs_cm1)
        else None
    )
    p_th = (
        compute_rrho_thermo(
            symbols,
            p_arr,
            p_freqs_cm1,
            temperature_k=temperature_k,
            spin_multiplicity=spin_multiplicity,
            is_ts=False,
        )
        if (p_arr is not None and p_freqs_cm1)
        else None
    )

    delta_g_rxn_kcal: float | None = None
    if r_th is not None and p_th is not None:
        delta_g_rxn_kcal = round(
            float(elec_rxn_energy_kcal)
            + (p_th["gibbs_corr_kcal"] - r_th["gibbs_corr_kcal"]),
            4,
        )

    # Barrierless pathway: diffusion-limited kinetics
    if is_barrierless:
        kinetics = compute_eyring_kinetics(0.0, temperature_k=temperature_k)
        rxn_note = (
            " ΔG° computed with Grimme qRRHO."
            if delta_g_rxn_kcal is not None
            else " R/P frequencies unavailable for ΔG°."
        )
        return {
            "temperature_k": float(temperature_k),
            "zpe_ts_kcal": ts_th["zpe_kcal"] if ts_th is not None else None,
            "delta_h_ddagger_kcal": 0.0,
            "t_delta_s_ddagger_kcal": 0.0,
            "delta_g_ddagger_kcal": 0.0,
            "delta_g_rxn_kcal": delta_g_rxn_kcal,
            "eyring_k_s_inv": kinetics["k_s_inv"],
            "half_life_s": kinetics["half_life_s"],
            "half_life_label": kinetics["half_life_label"],
            "estimated_from_ts_only": False,
            "method_note": (
                f"Barrierless reaction at {temperature_k:.2f} K: "
                f"diffusion-limited kinetics assumed (ΔG‡ = 0.0 kcal/mol).{rxn_note}"
            ),
        }

    # Full R + TS qRRHO barrier thermochemistry
    if r_th is not None and ts_th is not None:
        delta_h_ddagger = float(elec_barrier_kcal) + (
            ts_th["enthalpy_corr_kcal"] - r_th["enthalpy_corr_kcal"]
        )
        t_delta_s_ddagger = ts_th["t_delta_s_kcal"] - r_th["t_delta_s_kcal"]
        delta_g_ddagger = delta_h_ddagger - t_delta_s_ddagger
        kinetics = compute_eyring_kinetics(delta_g_ddagger, temperature_k=temperature_k)

        if p_th is not None:
            note = (
                f"Full Grimme qRRHO (cutoff {QRRHO_CUTOFF_CM1:.0f} cm⁻¹, "
                f"α={QRRHO_ALPHA:.0f}) at {temperature_k:.2f} K, 1 atm (σ=1)."
            )
        else:
            note = (
                f"R→TS barrier via Grimme qRRHO (cutoff {QRRHO_CUTOFF_CM1:.0f} cm⁻¹, "
                f"α={QRRHO_ALPHA:.0f}) at {temperature_k:.2f} K, 1 atm (σ=1); "
                "product frequencies unavailable for ΔG°."
            )

        return {
            "temperature_k": float(temperature_k),
            "zpe_ts_kcal": ts_th["zpe_kcal"],
            "delta_h_ddagger_kcal": round(delta_h_ddagger, 4),
            "t_delta_s_ddagger_kcal": round(t_delta_s_ddagger, 4),
            "delta_g_ddagger_kcal": round(delta_g_ddagger, 4),
            "delta_g_rxn_kcal": delta_g_rxn_kcal,
            "eyring_k_s_inv": kinetics["k_s_inv"],
            "half_life_s": kinetics["half_life_s"],
            "half_life_label": kinetics["half_life_label"],
            "estimated_from_ts_only": False,
            "method_note": note,
        }

    # TS-only fallback when R (and possibly P) frequencies are unavailable
    if ts_th is not None:
        n_reactant_frags = _count_fragments(symbols, r_arr)
        if n_reactant_frags >= 2:
            # Standard bimolecular translational/rotational entropy loss estimate
            # (~-26.8 cal/(mol·K) per association -> TΔS‡ ≈ -8.0 kcal/mol at 298.15 K)
            t_delta_s_ddagger = -8.0 * (n_reactant_frags - 1) * (temperature_k / 298.15)
            entropic_note = (
                f"estimated bimolecular TΔS‡ = {t_delta_s_ddagger:.2f} kcal/mol "
                f"({n_reactant_frags} reactant fragments)"
            )
        else:
            t_delta_s_ddagger = 0.0
            entropic_note = "unimolecular TΔS‡ ≈ 0.0 kcal/mol"

        delta_h_ddagger = float(elec_barrier_kcal)
        delta_g_ddagger = delta_h_ddagger - t_delta_s_ddagger
        kinetics = compute_eyring_kinetics(delta_g_ddagger, temperature_k=temperature_k)

        return {
            "temperature_k": float(temperature_k),
            "zpe_ts_kcal": ts_th["zpe_kcal"],
            "delta_h_ddagger_kcal": round(delta_h_ddagger, 4),
            "t_delta_s_ddagger_kcal": round(t_delta_s_ddagger, 4),
            "delta_g_ddagger_kcal": round(delta_g_ddagger, 4),
            "delta_g_rxn_kcal": delta_g_rxn_kcal,
            "eyring_k_s_inv": kinetics["k_s_inv"],
            "half_life_s": kinetics["half_life_s"],
            "half_life_label": kinetics["half_life_label"],
            "estimated_from_ts_only": True,
            "method_note": (
                f"Estimated from TS frequencies only (Grimme qRRHO ZPE at {temperature_k:.2f} K); "
                f"R/P frequencies unavailable so ΔH‡≈ΔE‡ with {entropic_note}."
            ),
        }

    # No frequencies available at all
    return {
        "temperature_k": float(temperature_k),
        "zpe_ts_kcal": None,
        "delta_h_ddagger_kcal": None,
        "t_delta_s_ddagger_kcal": None,
        "delta_g_ddagger_kcal": None,
        "delta_g_rxn_kcal": delta_g_rxn_kcal,
        "eyring_k_s_inv": None,
        "half_life_s": None,
        "half_life_label": "Unavailable",
        "estimated_from_ts_only": False,
        "method_note": "Thermochemistry unavailable: no vibrational frequencies provided.",
    }
