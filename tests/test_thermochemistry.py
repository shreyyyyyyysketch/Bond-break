"""Unit tests for RRHO thermochemistry (Grimme qRRHO) and Eyring kinetics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from backend.chem.thermochemistry import (
    C_LIGHT_CM_S,
    H_PLANCK,
    K_BOLTZ,
    R_GAS_CAL,
    compute_eyring_kinetics,
    compute_reaction_thermochemistry,
    compute_rrho_thermo,
)

THERMO_REPORT_KEYS = {
    "temperature_k",
    "zpe_ts_kcal",
    "delta_h_ddagger_kcal",
    "t_delta_s_ddagger_kcal",
    "delta_g_ddagger_kcal",
    "delta_g_rxn_kcal",
    "eyring_k_s_inv",
    "half_life_s",
    "half_life_label",
    "estimated_from_ts_only",
    "method_note",
}

RRHO_KEYS = {
    "zpe_kcal",
    "enthalpy_corr_kcal",
    "entropy_cal_mol_k",
    "t_delta_s_kcal",
    "gibbs_corr_kcal",
    "n_real_modes",
    "is_linear",
}


def _pure_harmonic_entropy_cal_mol_k(nu_cm1: float, temp_k: float = 298.15) -> float:
    """Reference unclamped harmonic oscillator entropy in cal/(mol·K)."""
    x = (H_PLANCK * C_LIGHT_CM_S * nu_cm1) / (K_BOLTZ * temp_k)
    return R_GAS_CAL * (x / math.expm1(x) - math.log(-math.expm1(-x)))


def _h2o_geometry() -> tuple[list[str], np.ndarray]:
    # Experimental H2O geometry (bond length 0.957 Å, angle 104.5°)
    r = 0.957
    half_ang = math.radians(104.5 / 2.0)
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [r * math.sin(half_ang), 0.0, r * math.cos(half_ang)],
            [-r * math.sin(half_ang), 0.0, r * math.cos(half_ang)],
        ]
    )
    return ["O", "H", "H"], pos


def _co2_geometry() -> tuple[list[str], np.ndarray]:
    # Experimental linear CO2 geometry (C=O 1.16 Å)
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.16],
            [0.0, 0.0, -1.16],
        ]
    )
    return ["C", "O", "O"], pos


def test_linear_co2_vs_nonlinear_h2o() -> None:
    co2_syms, co2_pos = _co2_geometry()
    co2_freqs = [667.0, 667.0, 1388.0, 2349.0]  # 3N-5 = 4 real modes
    co2 = compute_rrho_thermo(co2_syms, co2_pos, co2_freqs, temperature_k=298.15)

    assert set(co2.keys()) == RRHO_KEYS
    assert co2["is_linear"] is True
    assert co2["n_real_modes"] == 4
    # NIST CO2 S°(298.15 K) = 51.07 cal/(mol·K) with sigma=2; with sigma=1 add R ln 2 ≈ 1.38
    assert 51.5 < co2["entropy_cal_mol_k"] < 53.5
    # ZPE = 0.5 * sum(freqs) * (h*c/k_B * R) ≈ 7.25 kcal/mol
    assert co2["zpe_kcal"] == pytest.approx(7.25, abs=0.15)
    assert co2["gibbs_corr_kcal"] == pytest.approx(
        co2["enthalpy_corr_kcal"] - co2["t_delta_s_kcal"], abs=1e-3
    )

    h2o_syms, h2o_pos = _h2o_geometry()
    h2o_freqs = [1595.0, 3657.0, 3756.0]  # 3N-6 = 3 real modes
    h2o = compute_rrho_thermo(h2o_syms, h2o_pos, h2o_freqs, temperature_k=298.15)

    assert set(h2o.keys()) == RRHO_KEYS
    assert h2o["is_linear"] is False
    assert h2o["n_real_modes"] == 3
    # NIST H2O S°(298.15 K) = 45.13 cal/(mol·K) with sigma=2; with sigma=1 add R ln 2 ≈ 1.38 -> 46.51
    assert 45.8 < h2o["entropy_cal_mol_k"] < 47.2
    assert h2o["zpe_kcal"] == pytest.approx(12.88, abs=0.15)
    assert h2o["gibbs_corr_kcal"] == pytest.approx(
        h2o["enthalpy_corr_kcal"] - h2o["t_delta_s_kcal"], abs=1e-3
    )
    # Verify linear molecule enthalpy thermal excess differs from nonlinear by 0.5*R*T (0.296 kcal/mol)
    co2_therm = co2["enthalpy_corr_kcal"] - co2["zpe_kcal"]
    h2o_therm = h2o["enthalpy_corr_kcal"] - h2o["zpe_kcal"]
    assert co2_therm < h2o_therm


def test_monatomic_and_spin_multiplicity() -> None:
    pos = np.array([[0.0, 0.0, 0.0]])
    singlet = compute_rrho_thermo(["Ar"], pos, [], temperature_k=298.15, spin_multiplicity=1)
    triplet = compute_rrho_thermo(["Ar"], pos, [], temperature_k=298.15, spin_multiplicity=3)

    assert singlet["zpe_kcal"] == 0.0
    assert singlet["n_real_modes"] == 0
    assert singlet["is_linear"] is False
    # Sackur-Tetrode Ar at 298.15 K, 1 atm ≈ 36.99 cal/(mol·K)
    assert singlet["entropy_cal_mol_k"] == pytest.approx(36.99, abs=0.1)
    # Spin contribution: R * ln(3)
    assert triplet["entropy_cal_mol_k"] - singlet["entropy_cal_mol_k"] == pytest.approx(
        R_GAS_CAL * math.log(3.0), abs=1e-3
    )


def test_qrrho_damping_on_soft_5cm1_mode() -> None:
    syms, pos = _h2o_geometry()
    base_freqs = [1595.0, 3657.0, 3756.0]
    soft_freqs = [5.0] + base_freqs
    ultra_soft_freqs = [0.01] + base_freqs

    base = compute_rrho_thermo(syms, pos, base_freqs, temperature_k=298.15)
    soft = compute_rrho_thermo(syms, pos, soft_freqs, temperature_k=298.15)
    ultra_soft = compute_rrho_thermo(syms, pos, ultra_soft_freqs, temperature_k=298.15)

    assert soft["n_real_modes"] == 4
    qrrho_delta_s = soft["entropy_cal_mol_k"] - base["entropy_cal_mol_k"]
    unclamped_s = _pure_harmonic_entropy_cal_mol_k(5.0, 298.15)

    # Pure harmonic oscillator at 5 cm^-1 gives ~9.39 cal/(mol·K); Grimme qRRHO damps to ~5.83
    assert unclamped_s == pytest.approx(9.39, abs=0.1)
    assert qrrho_delta_s == pytest.approx(5.83, abs=0.15)
    assert qrrho_delta_s < unclamped_s - 2.5

    # Even at 0.01 cm^-1, Grimme qRRHO stays strictly bounded by free-rotor limit (~10.98 cal/(mol·K))
    ultra_delta_s = ultra_soft["entropy_cal_mol_k"] - base["entropy_cal_mol_k"]
    ultra_unclamped = _pure_harmonic_entropy_cal_mol_k(0.01, 298.15)
    assert ultra_delta_s < 11.2
    assert ultra_delta_s < ultra_unclamped - 10.0


def test_imaginary_modes_skipped_for_ts() -> None:
    syms, pos = _h2o_geometry()
    freqs_ts = [-450.0, -12.0, 0.0, 1595.0, 3657.0, 3756.0]
    freqs_clean = [1595.0, 3657.0, 3756.0]

    ts = compute_rrho_thermo(syms, pos, freqs_ts, is_ts=True)
    clean = compute_rrho_thermo(syms, pos, freqs_clean, is_ts=False)

    assert ts["n_real_modes"] == 3
    assert ts["zpe_kcal"] == pytest.approx(clean["zpe_kcal"], abs=1e-6)
    assert ts["entropy_cal_mol_k"] == pytest.approx(clean["entropy_cal_mol_k"], abs=1e-6)


def test_eyring_kinetics_benchmark_20kcal() -> None:
    res = compute_eyring_kinetics(20.0, temperature_k=298.15)
    # k = (6.212e12) * exp(-20 / 0.59248) ≈ 0.01359 s^-1; t_1/2 ≈ 51.0 s
    assert res["k_s_inv"] == pytest.approx(0.01359, rel=0.05)
    assert res["half_life_s"] == pytest.approx(51.0, rel=0.05)
    assert res["half_life_label"].endswith(" s")


def test_eyring_diffusion_limited_and_overflow_safety() -> None:
    for dg in (0.0, -3.5):
        fast = compute_eyring_kinetics(dg, temperature_k=298.15)
        assert fast["k_s_inv"] == pytest.approx(1.0e10)
        assert fast["half_life_label"] == "Diffusion-limited (<1 ns)"
        assert fast["half_life_s"] is not None and fast["half_life_s"] < 1.0e-9

    for dg in (100.0, 1000.0):
        slow = compute_eyring_kinetics(dg, temperature_k=298.15)
        assert slow["half_life_s"] is None
        assert slow["half_life_label"] == "> 10^4 yr"
        assert math.isfinite(slow["k_s_inv"])
        assert slow["k_s_inv"] < 1.0e-12


def test_eyring_label_units() -> None:
    # ~1.4 ms half-life -> k ≈ 495 s^-1 -> ΔG‡ ≈ 13.78 kcal/mol
    ms_res = compute_eyring_kinetics(13.78, temperature_k=298.15)
    assert ms_res["half_life_label"].endswith(" ms")

    # ~3.2 hr half-life -> k ≈ 6.0e-5 s^-1 -> ΔG‡ ≈ 23.21 kcal/mol
    hr_res = compute_eyring_kinetics(23.21, temperature_k=298.15)
    assert hr_res["half_life_label"].endswith(" hr")


def test_reaction_thermochemistry_full_rrho() -> None:
    syms, r_pos = _h2o_geometry()
    ts_pos = r_pos * 1.15
    p_pos = r_pos * 1.02

    r_freqs = [1500.0, 3600.0, 3700.0]
    ts_freqs = [-850.0, 1200.0, 3100.0]
    p_freqs = [1600.0, 3650.0, 3750.0]

    report = compute_reaction_thermochemistry(
        symbols=syms,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        r_freqs_cm1=r_freqs,
        ts_freqs_cm1=ts_freqs,
        p_freqs_cm1=p_freqs,
        elec_barrier_kcal=18.0,
        elec_rxn_energy_kcal=-5.0,
    )

    assert set(report.keys()) == THERMO_REPORT_KEYS
    json.dumps(report)  # Must be strictly JSON-serializable

    assert report["temperature_k"] == 298.15
    assert report["estimated_from_ts_only"] is False
    assert report["zpe_ts_kcal"] is not None
    assert report["delta_h_ddagger_kcal"] is not None
    assert report["t_delta_s_ddagger_kcal"] is not None
    assert report["delta_g_ddagger_kcal"] == pytest.approx(
        report["delta_h_ddagger_kcal"] - report["t_delta_s_ddagger_kcal"], abs=1e-3
    )
    assert report["delta_g_rxn_kcal"] is not None
    assert report["eyring_k_s_inv"] is not None
    assert "Full Grimme qRRHO" in report["method_note"]


def test_reaction_thermochemistry_ts_only_bimolecular_and_unimolecular() -> None:
    # Bimolecular SN2-like layout: CH3Br + Cl- (2 disconnected fragments)
    syms = ["C", "Br", "H", "H", "H", "Cl"]
    r_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.94],
            [1.03, 0.0, -0.36],
            [-0.51, 0.89, -0.36],
            [-0.51, -0.89, -0.36],
            [0.0, 0.0, -3.50],  # separated Cl-
        ]
    )
    ts_pos = r_pos.copy()
    ts_pos[5, 2] = -2.30

    bimol = compute_reaction_thermochemistry(
        symbols=syms,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=None,
        r_freqs_cm1=None,
        ts_freqs_cm1=[-480.0, 350.0, 900.0, 1400.0, 3000.0, 3100.0],
        p_freqs_cm1=None,
        elec_barrier_kcal=12.0,
        elec_rxn_energy_kcal=-3.0,
    )
    assert set(bimol.keys()) == THERMO_REPORT_KEYS
    json.dumps(bimol)
    assert bimol["estimated_from_ts_only"] is True
    assert bimol["t_delta_s_ddagger_kcal"] == pytest.approx(-8.0, abs=1e-3)
    assert bimol["delta_g_ddagger_kcal"] == pytest.approx(20.0, abs=1e-3)
    assert bimol["delta_g_rxn_kcal"] is None
    assert "2 reactant fragments" in bimol["method_note"]

    # Unimolecular TS-only fallback
    u_syms, u_pos = _h2o_geometry()
    unimol = compute_reaction_thermochemistry(
        symbols=u_syms,
        r_pos=u_pos,
        ts_pos=u_pos * 1.1,
        p_pos=None,
        r_freqs_cm1=None,
        ts_freqs_cm1=[-600.0, 1200.0, 3400.0],
        p_freqs_cm1=None,
        elec_barrier_kcal=20.0,
        elec_rxn_energy_kcal=-2.0,
    )
    assert unimol["estimated_from_ts_only"] is True
    assert unimol["t_delta_s_ddagger_kcal"] == 0.0
    assert unimol["delta_g_ddagger_kcal"] == pytest.approx(20.0, abs=1e-3)


def test_reaction_thermochemistry_barrierless_and_no_freqs() -> None:
    syms, pos = _h2o_geometry()
    barrierless = compute_reaction_thermochemistry(
        symbols=syms,
        r_pos=pos,
        ts_pos=None,
        p_pos=pos,
        r_freqs_cm1=None,
        ts_freqs_cm1=None,
        p_freqs_cm1=None,
        elec_barrier_kcal=0.0,
        elec_rxn_energy_kcal=-15.0,
        is_barrierless=True,
    )
    assert set(barrierless.keys()) == THERMO_REPORT_KEYS
    json.dumps(barrierless)
    assert barrierless["delta_g_ddagger_kcal"] == 0.0
    assert barrierless["half_life_label"] == "Diffusion-limited (<1 ns)"
    assert barrierless["eyring_k_s_inv"] == pytest.approx(1.0e10)

    unavailable = compute_reaction_thermochemistry(
        symbols=syms,
        r_pos=pos,
        ts_pos=None,
        p_pos=None,
        r_freqs_cm1=None,
        ts_freqs_cm1=None,
        p_freqs_cm1=None,
        elec_barrier_kcal=10.0,
        elec_rxn_energy_kcal=-2.0,
        is_barrierless=False,
    )
    assert set(unavailable.keys()) == THERMO_REPORT_KEYS
    assert unavailable["delta_g_ddagger_kcal"] is None
    assert unavailable["eyring_k_s_inv"] is None
    assert unavailable["half_life_label"] == "Unavailable"


def test_validation_errors() -> None:
    syms, pos = _h2o_geometry()
    with pytest.raises(ValueError, match="temperature_k"):
        compute_rrho_thermo(syms, pos, [1000.0], temperature_k=0.0)
    with pytest.raises(ValueError, match="pressure_atm"):
        compute_rrho_thermo(syms, pos, [1000.0], pressure_atm=-1.0)
    with pytest.raises(ValueError, match="positions must have shape"):
        compute_rrho_thermo(syms, pos[:2], [1000.0])
    with pytest.raises(ValueError, match="Unknown chemical element"):
        compute_rrho_thermo(["Xx"], np.array([[0.0, 0.0, 0.0]]), [])
    with pytest.raises(ValueError, match="temperature_k"):
        compute_eyring_kinetics(10.0, temperature_k=-5.0)
