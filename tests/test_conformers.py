"""Unit tests for backend.chem.conformers (Phase 3 conformer seeding & Boltzmann selectivity)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from backend.chem.calculators import EV_TO_KCAL
from backend.chem.conformers import (
    MIN_PAIRWISE_DIST_ANG,
    compute_boltzmann_selectivity,
    generate_conformer_seeds,
    pick_best_conformer_seed,
    rank_conformer_seeds,
    should_run_conformer_search,
)


class _MockEnergyCalculator(Calculator):
    """Fast deterministic ASE calculator scoring distance from a target geometry."""

    implemented_properties = ["energy", "forces", "free_energy"]

    def __init__(
        self,
        target_pos: np.ndarray,
        *,
        fail_on_call: set[int] | None = None,
        k_ev_ang2: float = 0.4,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.target_pos = np.asarray(target_pos, dtype=float)
        self.k = float(k_ev_ang2)
        self.fail_on_call = set(fail_on_call or ())
        self.call_count = 0

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes or all_changes)
        self.call_count += 1
        if self.call_count in self.fail_on_call:
            raise RuntimeError(f"Simulated SCF failure on call {self.call_count}")
        pos = self.atoms.get_positions()
        diff = pos - self.target_pos
        energy = 0.5 * self.k * float(np.sum(diff * diff))
        forces = -self.k * diff
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        self.results["forces"] = forces


class _AlwaysFailCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=None) -> None:
        raise RuntimeError("Calculator unavailable")


def _min_dist(pos: np.ndarray) -> float:
    diff = pos[:, None, :] - pos[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(len(pos), k=1)
    return float(np.min(d[iu]))


def _sample_hexadiene() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Simple 6-carbon non-clashing pseudo-chair reactant/product pair."""
    symbols = ["C", "C", "C", "C", "C", "C"]
    r_pos = np.array(
        [
            [-1.8, -0.7, 0.0],
            [-0.7, -1.2, 0.3],
            [0.7, -1.2, -0.2],
            [1.8, -0.6, 0.1],
            [1.1, 0.8, 0.4],
            [-1.1, 0.9, -0.3],
        ],
        dtype=float,
    )
    p_pos = np.array(
        [
            [-1.4, -0.6, 0.2],
            [-0.7, -1.3, 0.0],
            [0.7, -1.3, 0.2],
            [1.4, -0.6, -0.1],
            [1.0, 0.7, 0.1],
            [-1.0, 0.7, 0.0],
        ],
        dtype=float,
    )
    return symbols, r_pos, p_pos


# ---------------------------------------------------------------------------
# compute_boltzmann_selectivity
# ---------------------------------------------------------------------------


def test_boltzmann_two_state_136_kcal_at_298k() -> None:
    ranked = compute_boltzmann_selectivity(
        [
            {"label": "minor", "energy_kcal": -100.0 + 1.36},
            {"label": "major", "energy_kcal": -100.0, "is_verified": True},
        ],
        temperature_k=298.15,
    )
    assert [c["label"] for c in ranked] == ["major", "minor"]
    assert ranked[0]["rel_energy_kcal"] == 0.0
    assert ranked[0]["ddg_kcal"] == 0.0
    assert ranked[0]["is_verified"] is True
    assert ranked[1]["rel_energy_kcal"] == pytest.approx(1.36, abs=1e-3)
    assert ranked[1]["ddg_kcal"] == pytest.approx(1.36, abs=1e-2)
    assert ranked[0]["population_pct"] == pytest.approx(90.9, abs=0.5)
    assert ranked[1]["population_pct"] == pytest.approx(9.1, abs=0.5)
    assert sum(c["population_pct"] for c in ranked) == pytest.approx(100.0, abs=0.2)


def test_boltzmann_multi_state_sums_to_100() -> None:
    ranked = compute_boltzmann_selectivity(
        [
            {"label": "c", "energy_kcal": 2.4},
            {"label": "a", "energy_kcal": 0.0},
            {"label": "b", "energy_kcal": 0.7},
            {"label": "d", "energy_kcal": 1.1},
        ],
        temperature_k=298.15,
    )
    assert [c["label"] for c in ranked] == ["a", "b", "d", "c"]
    assert sum(c["population_pct"] for c in ranked) == pytest.approx(100.0, abs=0.2)
    assert ranked[0]["population_pct"] > ranked[1]["population_pct"] > ranked[2]["population_pct"]


def test_boltzmann_overflow_safety_at_100_kcal() -> None:
    ranked = compute_boltzmann_selectivity(
        [
            {"label": "huge", "energy_kcal": 100.0},
            {"label": "astronomic", "energy_kcal": 1000.0},
            {"label": "ground", "energy_kcal": 0.0},
        ],
        temperature_k=298.15,
    )
    assert ranked[0]["label"] == "ground"
    assert ranked[0]["population_pct"] == 100.0
    assert ranked[1]["population_pct"] == 0.0
    assert ranked[2]["population_pct"] == 0.0
    assert all(math.isfinite(c["population_pct"]) for c in ranked)


def test_boltzmann_empty_and_nonfinite_and_invalid_temp() -> None:
    assert compute_boltzmann_selectivity([]) == []
    ranked = compute_boltzmann_selectivity(
        [
            {"label": "bad_nan", "energy_kcal": float("nan")},
            {"label": "bad_inf", "energy_kcal": float("inf")},
            {"label": "ok", "energy_kcal": -5.0},
        ]
    )
    assert len(ranked) == 1
    assert ranked[0]["label"] == "ok"
    assert ranked[0]["population_pct"] == 100.0
    with pytest.raises(ValueError):
        compute_boltzmann_selectivity([{"label": "a", "energy_kcal": 0.0}], temperature_k=0.0)


def test_boltzmann_higher_temperature_flattens_distribution() -> None:
    cands = [
        {"label": "low", "energy_kcal": 0.0},
        {"label": "high", "energy_kcal": 1.36},
    ]
    cold = compute_boltzmann_selectivity(cands, temperature_k=200.0)
    hot = compute_boltzmann_selectivity(cands, temperature_k=800.0)
    assert cold[0]["population_pct"] > hot[0]["population_pct"]


# ---------------------------------------------------------------------------
# should_run_conformer_search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reaction_class,smiles,is_unimolecular,expected",
    [
        ("cope", "C=CCC=CC", True, True),
        ("claisen_33", "C=CCOC=C", True, True),
        ("diels_alder", "C=CC=C.C=C", False, True),
        ("da_endo_exo", "C1=CC=CC1.C=C", False, True),
        ("pericyclic", "C1=CCC1", True, True),
        ("cycloaddition", "C=CC=C.C=C", False, True),
        ("rearrangement", "CC(C)C", True, True),
        ("sigmatropic", "C=CCC=C", True, True),
        ("e2", "CCBr.[OH-]", False, True),
        ("E2_elim", "CCCBr.[OH-]", False, True),
        ("unclassified", "C=CCC=C", True, True),  # 5 heavy atoms, unimolecular
        ("unclassified", "C=CCC", True, False),   # 4 heavy atoms, unimolecular
        ("sn2", "CCl.[Br-]", False, False),
        ("sn2", "CBr.[OH-]", False, False),
        ("isomerization", "C#N", True, False),    # HCN (2 heavy atoms)
        ("barrierless", "C=CCC=CC", True, False),
        ("phase2_sn2", "CCl.[Br-]", False, False),  # "e2" substring guard
    ],
)
def test_should_run_conformer_search(
    reaction_class: str,
    smiles: str,
    is_unimolecular: bool,
    expected: bool,
) -> None:
    assert (
        should_run_conformer_search(
            reaction_class=reaction_class,
            reactant_smiles=smiles,
            is_unimolecular=is_unimolecular,
        )
        is expected
    )


# ---------------------------------------------------------------------------
# generate_conformer_seeds
# ---------------------------------------------------------------------------


def test_generate_conformer_seeds_anchors_and_determinism() -> None:
    symbols, r_pos, p_pos = _sample_hexadiene()
    seeds_a = generate_conformer_seeds(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        reacting_bonds=[(0, 5), (2, 3)],
        max_seeds=6,
        seed_base=42,
    )
    seeds_b = generate_conformer_seeds(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        reacting_bonds=[(0, 5), (2, 3)],
        max_seeds=6,
        seed_base=42,
    )
    assert len(seeds_a) == 6
    assert [s["label"] for s in seeds_a] == [s["label"] for s in seeds_b]
    for sa, sb in zip(seeds_a, seeds_b):
        np.testing.assert_allclose(sa["positions"], sb["positions"], atol=0.0)

    by_label = {s["label"]: s["positions"] for s in seeds_a}
    np.testing.assert_allclose(by_label["baseline_mid"], 0.45 * r_pos + 0.55 * p_pos)
    np.testing.assert_allclose(by_label["early_ts"], 0.60 * r_pos + 0.40 * p_pos)
    np.testing.assert_allclose(by_label["late_ts"], 0.30 * r_pos + 0.70 * p_pos)
    assert "chair_like" in by_label
    assert "boat_like" in by_label
    assert "endo_twist" in by_label

    # All seeds must be clash-free.
    for s in seeds_a:
        assert _min_dist(s["positions"]) >= MIN_PAIRWISE_DIST_ANG


def test_generate_conformer_seeds_filters_clashing_geometries() -> None:
    # Construct geometry where early_ts (0.6*r + 0.4*p) collides atoms 0 and 1 (< 0.65 Å),
    # while baseline_mid (0.45*r + 0.55*p) stays separated (>= 0.65 Å).
    symbols = ["C", "C"]
    r_pos = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    # Linear interpolation crosses 0 at t = 1/3 -> 0.4*p + 0.6*r = 0 when p = -1.5*r.
    p_pos = np.array([[1.5, 0.0, 0.0], [-1.5, 0.0, 0.0]], dtype=float)
    # Check setup: early_ts dist = 0.0 Å; mid dist = 0.75 Å; late dist = 1.5 Å.
    assert _min_dist(0.60 * r_pos + 0.40 * p_pos) < MIN_PAIRWISE_DIST_ANG
    assert _min_dist(0.45 * r_pos + 0.55 * p_pos) >= MIN_PAIRWISE_DIST_ANG
    assert _min_dist(0.30 * r_pos + 0.70 * p_pos) >= MIN_PAIRWISE_DIST_ANG

    seeds = generate_conformer_seeds(symbols=symbols, r_pos=r_pos, p_pos=p_pos, max_seeds=5)
    labels = [s["label"] for s in seeds]
    assert "baseline_mid" in labels
    assert "early_ts" not in labels
    assert "late_ts" in labels
    for s in seeds:
        assert _min_dist(s["positions"]) >= MIN_PAIRWISE_DIST_ANG


# ---------------------------------------------------------------------------
# rank_conformer_seeds & pick_best_conformer_seed
# ---------------------------------------------------------------------------


def test_rank_conformer_seeds_json_serializable_and_picks_minimum() -> None:
    symbols, r_pos, p_pos = _sample_hexadiene()
    # Set target exactly to early_ts so early_ts wins unambiguously.
    early_target = 0.60 * r_pos + 0.40 * p_pos
    calc = _MockEnergyCalculator(early_target)

    best_pos, report = pick_best_conformer_seed(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        calc=calc,
        charge=0,
        spin_multiplicity=1,
        reacting_bonds=None,
        max_seeds=4,
        temperature_k=298.15,
        relax_steps=0,
    )
    assert best_pos is not None
    assert best_pos.shape == (len(symbols), 3)
    assert report["best_label"] == "early_ts"
    assert report["best_ddg_kcal"] == 0.0
    assert report["n_candidates"] == 4
    assert report["temperature_k"] == 298.15
    assert "early_ts" in report["summary"]

    # Ensure strictly JSON-serializable with no numpy arrays inside candidates.
    encoded = json.dumps(report)
    decoded = json.loads(encoded)
    assert decoded["n_candidates"] == 4
    for cand in decoded["candidates"]:
        assert set(cand.keys()) == {"label", "rel_energy_kcal", "ddg_kcal", "population_pct"}

    # Wrapper matches report directly.
    report_direct = rank_conformer_seeds(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        calc=_MockEnergyCalculator(early_target),
        charge=0,
        spin_multiplicity=1,
        reacting_bonds=None,
        max_seeds=4,
        temperature_k=298.15,
        relax_steps=0,
    )
    assert report_direct == report


def test_rank_conformer_seeds_with_restrained_relaxation_and_failure_skip() -> None:
    symbols, r_pos, p_pos = _sample_hexadiene()
    mid_target = 0.45 * r_pos + 0.55 * p_pos
    calc = _MockEnergyCalculator(mid_target, fail_on_call={2})

    best_pos, report = pick_best_conformer_seed(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        calc=calc,
        charge=0,
        spin_multiplicity=1,
        reacting_bonds=[(0, 5)],
        max_seeds=4,
        temperature_k=298.15,
        relax_steps=4,
    )
    assert best_pos is not None
    assert report["n_candidates"] >= 2
    assert report["best_label"] == "baseline_mid"
    assert report["candidates"][0]["rel_energy_kcal"] == 0.0
    assert sum(c["population_pct"] for c in report["candidates"]) == pytest.approx(100.0, abs=0.2)
    assert EV_TO_KCAL > 20.0
    json.dumps(report)


def test_rank_conformer_seeds_all_failures_graceful() -> None:
    symbols, r_pos, p_pos = _sample_hexadiene()
    best_pos, report = pick_best_conformer_seed(
        symbols=symbols,
        r_pos=r_pos,
        p_pos=p_pos,
        calc=_AlwaysFailCalculator(),
        charge=0,
        spin_multiplicity=1,
        reacting_bonds=None,
        max_seeds=3,
        relax_steps=0,
    )
    assert best_pos is None
    assert report["n_candidates"] == 0
    assert report["best_label"] == "none"
    assert report["candidates"] == []
    json.dumps(report)
