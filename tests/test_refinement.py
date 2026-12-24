"""Unit tests for BondBreak v7.0 Phase 2 3-point refinement & provenance module."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from backend.chem import refinement
from backend.chem.calculators import EV_TO_KCAL
from backend.chem.refinement import (
    determine_confidence_tier,
    estimate_method_mae,
    refine_r_ts_p,
)

EXPECTED_KEYS = {
    "refined",
    "draft_method",
    "refined_method",
    "estimated_mae_kcal",
    "e_r_refined_kcal",
    "e_ts_refined_kcal",
    "e_p_refined_kcal",
    "refined_barrier_kcal",
    "refined_reaction_energy_kcal",
    "delta_vs_draft_kcal",
    "notes",
}


class CountingMockCalculator(Calculator):
    """Returns deterministic energies keyed by x-coordinate and records every call."""

    implemented_properties = ["energy"]

    def __init__(
        self,
        energies_ev: tuple[float, float, float],
        method_name: str = "wb97m-d4/def2-tzvp",
        raise_on_call: Exception | None = None,
    ):
        super().__init__()
        self.energies_ev = energies_ev
        self.method_name = method_name
        self.raise_on_call = raise_on_call
        self.calls: list[dict[str, Any]] = []

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties or ["energy"], system_changes)
        idx = len(self.calls)
        self.calls.append(
            {
                "properties": list(properties or []),
                "charge": self.atoms.info.get("charge"),
                "spin": self.atoms.info.get("spin"),
                "pos": self.atoms.get_positions().copy(),
            }
        )
        if self.raise_on_call is not None:
            raise self.raise_on_call
        self.results["energy"] = float(self.energies_ev[idx])


def _sample_geoms() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    symbols = ["C", "H", "O"]
    r_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    ts_pos = np.array([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [1.8, 0.0, 0.0]])
    p_pos = np.array([[0.0, 0.0, 0.0], [2.4, 0.0, 0.0], [1.4, 0.0, 0.0]])
    return symbols, r_pos, ts_pos, p_pos


def test_estimate_method_mae_tiers():
    assert estimate_method_mae("wb97m") == "±1–2 kcal/mol"
    assert estimate_method_mae("wB97M-V/def2-TZVP") == "±1–2 kcal/mol"
    assert estimate_method_mae("DFT") == "±1–2 kcal/mol"
    assert estimate_method_mae("CCSD(T)") == "±1–2 kcal/mol"

    assert estimate_method_mae("mace_omol") == "±2–4 kcal/mol"
    assert estimate_method_mae("mace_omol25+delta_xtb_alpb(acetonitrile)") == "±2–4 kcal/mol"
    assert estimate_method_mae("aimnet2") == "±2–4 kcal/mol"

    assert estimate_method_mae("xtb") == "±5–15 kcal/mol"
    assert estimate_method_mae("gfn2_xtb_fallback") == "±5–15 kcal/mol"
    assert estimate_method_mae("gfn2_xtb+sp_alpb(water)_fallback") == "±5–15 kcal/mol"

    assert estimate_method_mae("mock") == "synthetic"
    assert estimate_method_mae("mock_mlip+delta_solvation") == "synthetic"
    assert estimate_method_mae("mock_dft") == "synthetic"

    assert estimate_method_mae("") == "unknown"
    assert estimate_method_mae("mystery_method") == "unknown"


@pytest.mark.parametrize(
    ("is_barrierless", "verified_ts", "ep_verified", "is_refined", "expected"),
    [
        (False, True, True, True, "high"),
        (True, False, True, True, "high"),
        (True, True, True, True, "high"),
        (False, True, True, False, "draft"),
        (True, False, True, False, "draft"),
        (True, True, True, False, "draft"),
        (False, False, True, True, "unverified"),
        (False, False, True, False, "unverified"),
        (False, True, False, True, "unverified"),
        (True, False, False, True, "unverified"),
        (False, True, False, False, "unverified"),
        (True, True, False, False, "unverified"),
    ],
)
def test_determine_confidence_tier_truth_table(
    is_barrierless: bool,
    verified_ts: bool,
    ep_verified: bool,
    is_refined: bool,
    expected: str,
):
    assert (
        determine_confidence_tier(
            is_barrierless=is_barrierless,
            verified_ts=verified_ts,
            ep_verified=ep_verified,
            is_refined=is_refined,
        )
        == expected
    )


def test_refine_r_ts_p_custom_calculator_exact_three_calls():
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()
    e_r, e_ts, e_p = -10.0, -9.2, -10.5
    calc = CountingMockCalculator((e_r, e_ts, e_p), method_name="wb97m-d4/def2-tzvp")

    draft_barrier = 22.0
    draft_rxn = -8.0
    report = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=-1,
        spin_multiplicity=1,
        solvent="acetonitrile",
        draft_method="gfn2_xtb_fallback",
        draft_barrier_kcal=draft_barrier,
        draft_rxn_energy_kcal=draft_rxn,
        is_barrierless=False,
        custom_calculator=calc,
    )

    assert set(report.keys()) == EXPECTED_KEYS
    json.dumps(report)  # strictly JSON-serializable

    # Exact 3 single-point energy evaluations: R, TS, P (no forces requested)
    assert len(calc.calls) == 3
    for call, expected_pos in zip(calc.calls, (r_pos, ts_pos, p_pos)):
        assert call["charge"] == -1
        assert call["spin"] == 1
        assert "forces" not in call["properties"]
        np.testing.assert_allclose(call["pos"], expected_pos)

    expected_barrier = (e_ts - e_r) * EV_TO_KCAL
    expected_rxn = (e_p - e_r) * EV_TO_KCAL
    expected_delta = expected_barrier - draft_barrier

    assert report["refined"] is True
    assert report["draft_method"] == "gfn2_xtb_fallback"
    assert report["refined_method"] == "wb97m-d4/def2-tzvp"
    assert report["estimated_mae_kcal"] == "±1–2 kcal/mol"
    assert report["e_r_refined_kcal"] == pytest.approx(e_r * EV_TO_KCAL, abs=1e-5)
    assert report["e_ts_refined_kcal"] == pytest.approx(e_ts * EV_TO_KCAL, abs=1e-5)
    assert report["e_p_refined_kcal"] == pytest.approx(e_p * EV_TO_KCAL, abs=1e-5)
    assert report["refined_barrier_kcal"] == pytest.approx(expected_barrier, abs=1e-5)
    assert report["refined_reaction_energy_kcal"] == pytest.approx(expected_rxn, abs=1e-5)
    assert report["delta_vs_draft_kcal"] == pytest.approx(expected_delta, abs=1e-5)
    assert len(report["notes"]) >= 1


def test_refine_r_ts_p_barrierless_forces_zero_barrier():
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()
    e_r, e_ts, e_p = -5.0, -4.7, -5.6
    calc = CountingMockCalculator((e_r, e_ts, e_p), method_name="mace_omol25")

    report = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=-1,
        spin_multiplicity=1,
        solvent="water",
        draft_method="gfn2_xtb+sp_alpb(water)_fallback",
        draft_barrier_kcal=0.0,
        draft_rxn_energy_kcal=-10.0,
        is_barrierless=True,
        custom_calculator=calc,
    )

    assert len(calc.calls) == 3
    assert report["refined"] is True
    assert report["refined_barrier_kcal"] == 0.0
    assert report["delta_vs_draft_kcal"] == 0.0
    assert report["refined_reaction_energy_kcal"] == pytest.approx((e_p - e_r) * EV_TO_KCAL, abs=1e-5)
    assert report["estimated_mae_kcal"] == "±2–4 kcal/mol"
    assert any("barrierless" in n.lower() for n in report["notes"])


def test_refine_r_ts_p_disabled_graceful_fallback():
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()
    report = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="gfn2_xtb_fallback",
        draft_barrier_kcal=18.5,
        draft_rxn_energy_kcal=-4.2,
        refinement_backend="disabled",
    )

    assert set(report.keys()) == EXPECTED_KEYS
    json.dumps(report)
    assert report["refined"] is False
    assert report["draft_method"] == "gfn2_xtb_fallback"
    assert report["refined_method"] is None
    assert report["estimated_mae_kcal"] == "±5–15 kcal/mol"
    assert report["refined_barrier_kcal"] is None
    assert report["refined_reaction_energy_kcal"] is None
    assert report["delta_vs_draft_kcal"] is None
    assert report["e_r_refined_kcal"] is None
    assert report["e_ts_refined_kcal"] is None
    assert report["e_p_refined_kcal"] is None
    assert any("disabled" in n.lower() for n in report["notes"])


def test_refine_r_ts_p_cpu_fast_skips_mace_omol_without_loading(monkeypatch: pytest.MonkeyPatch):
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()
    load_called = {"count": 0}

    def _boom(*args: Any, **kwargs: Any):
        load_called["count"] += 1
        raise AssertionError("Should never attempt GPU mace_omol load when CUDA unavailable")

    monkeypatch.setattr(refinement, "_cuda_available", lambda: False)
    monkeypatch.setattr(refinement, "_load_mace_omol_calculator", _boom)

    report_mace = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=-1,
        spin_multiplicity=1,
        solvent="acetonitrile",
        draft_method="gfn2_xtb+sp_alpb(acetonitrile)_fallback",
        draft_barrier_kcal=17.0,
        draft_rxn_energy_kcal=-3.0,
        refinement_backend="mace_omol",
    )
    assert load_called["count"] == 0
    assert report_mace["refined"] is False
    assert report_mace["estimated_mae_kcal"] == "±5–15 kcal/mol"
    assert any("cuda" in n.lower() for n in report_mace["notes"])

    # Also check auto mode on CPU skips MACE-OMol25 cleanly and falls back gracefully
    # when aimnet2calc is absent.
    orig_find_spec = refinement.importlib.util.find_spec
    monkeypatch.setattr(
        refinement.importlib.util,
        "find_spec",
        lambda name: None if name == "aimnet2calc" else orig_find_spec(name),
    )
    report_auto = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="gfn2_xtb_fallback",
        draft_barrier_kcal=17.0,
        draft_rxn_energy_kcal=-3.0,
        refinement_backend="auto",
    )
    assert load_called["count"] == 0
    assert report_auto["refined"] is False
    assert report_auto["refined_method"] is None
    assert report_auto["estimated_mae_kcal"] == "±5–15 kcal/mol"


def test_refine_r_ts_p_handles_eval_error_and_nan_gracefully():
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()

    failing = CountingMockCalculator((0.0, 0.0, 0.0), raise_on_call=RuntimeError("SCF boom"))
    report_err = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="xtb",
        draft_barrier_kcal=12.0,
        draft_rxn_energy_kcal=-2.0,
        custom_calculator=failing,
    )
    assert report_err["refined"] is False
    assert any("SCF boom" in n for n in report_err["notes"])

    nan_calc = CountingMockCalculator((0.0, float("nan"), -1.0))
    report_nan = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="xtb",
        draft_barrier_kcal=12.0,
        draft_rxn_energy_kcal=-2.0,
        custom_calculator=nan_calc,
    )
    assert report_nan["refined"] is False
    assert any("non-finite" in n.lower() for n in report_nan["notes"])


def test_refine_r_ts_p_negative_barrier_reports_honestly_with_note():
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()
    calc = CountingMockCalculator((-10.0, -10.1, -10.5), method_name="wb97m")
    report = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="xtb",
        draft_barrier_kcal=5.0,
        draft_rxn_energy_kcal=-10.0,
        is_barrierless=False,
        custom_calculator=calc,
    )
    assert report["refined"] is True
    assert report["refined_barrier_kcal"] == pytest.approx(-0.1 * EV_TO_KCAL, abs=1e-5)
    assert any("negative" in n.lower() for n in report["notes"])


def test_refine_r_ts_p_skips_when_already_dft_tier():
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()
    report = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="wb97m-v/def2-tzvp",
        draft_barrier_kcal=20.0,
        draft_rxn_energy_kcal=-5.0,
        refinement_backend="auto",
    )
    assert report["refined"] is False
    assert report["estimated_mae_kcal"] == "±1–2 kcal/mol"
    assert any("already" in n.lower() for n in report["notes"])


def test_refine_r_ts_p_invalid_shapes_and_backend():
    symbols, r_pos, ts_pos, p_pos = _sample_geoms()
    report_shape = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos[:2],
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="xtb",
        draft_barrier_kcal=10.0,
        draft_rxn_energy_kcal=-1.0,
    )
    assert report_shape["refined"] is False
    assert any("shape" in n.lower() for n in report_shape["notes"])

    report_bad_backend = refine_r_ts_p(
        symbols=symbols,
        r_pos=r_pos,
        ts_pos=ts_pos,
        p_pos=p_pos,
        charge=0,
        spin_multiplicity=1,
        solvent="gas",
        draft_method="xtb",
        draft_barrier_kcal=10.0,
        draft_rxn_energy_kcal=-1.0,
        refinement_backend="nonexistent_backend",
    )
    assert report_bad_backend["refined"] is False
    assert any("unsupported" in n.lower() for n in report_bad_backend["notes"])
