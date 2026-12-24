"""Tests for BondBreak v7.0 Phase 3 benchmark CI harness and reaction suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from backend.chem.gatekeeper import validate_reaction_step
from benchmarks.run_benchmark import (
    PINNED_ENV,
    REACTIONS_PATH,
    compute_benchmark_summary,
    load_reactions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FIELDS = {
    "id",
    "subset",
    "reactant_smiles",
    "product_smiles",
    "solvent",
    "total_charge",
    "spin_multiplicity",
    "is_ionic",
    "expected",
    "lit_ea_kcal",
    "notes",
}

EXPECTED_CORE_IDS = {
    "sn2_finkelstein",
    "cyclobutene_ring",
    "acoh_barrierless",
    "sn1_tbu_trap",
    "pd_reject",
}

VALID_EXPECTED_VALUES = {"verified_ts", "barrierless", "gk_reject", "challenging"}


def _load_all_reactions() -> list[dict]:
    return json.loads(REACTIONS_PATH.read_text(encoding="utf-8"))


def test_reactions_json_schema_and_subsets():
    assert REACTIONS_PATH.exists()
    data = _load_all_reactions()
    assert isinstance(data, list)
    assert len(data) == 26

    ids = [r["id"] for r in data]
    assert len(ids) == len(set(ids)), "Duplicate reaction IDs found"

    core_ids = set()
    for entry in data:
        missing = REQUIRED_FIELDS - set(entry.keys())
        assert not missing, f"{entry.get('id')} missing fields: {missing}"
        assert entry["subset"] in ("core", "full")
        assert entry["expected"] in VALID_EXPECTED_VALUES
        assert isinstance(entry["total_charge"], int)
        assert isinstance(entry["spin_multiplicity"], int) and entry["spin_multiplicity"] >= 1
        assert isinstance(entry["is_ionic"], bool)
        assert entry["lit_ea_kcal"] is None or isinstance(entry["lit_ea_kcal"], (int, float))
        assert isinstance(entry["notes"], str) and entry["notes"].strip()
        if entry["subset"] == "core":
            core_ids.add(entry["id"])

    assert core_ids, "Core subset must be non-empty"
    assert core_ids == EXPECTED_CORE_IDS

    assert len(load_reactions(subset="core")) == 5
    assert len(load_reactions(subset="full")) == 26
    assert len(load_reactions(subset="full", limit=3)) == 3


def test_reactions_gatekeeper_alignment():
    data = _load_all_reactions()
    for entry in data:
        report = validate_reaction_step(
            entry["reactant_smiles"],
            entry["product_smiles"],
            total_charge=entry["total_charge"],
            spin_multiplicity=entry["spin_multiplicity"],
            raise_on_fail=False,
        )
        if entry["expected"] == "gk_reject":
            assert report.passed is False, f"{entry['id']} expected gk_reject but passed gatekeeper"
        else:
            assert report.passed is True, (
                f"{entry['id']} expected {entry['expected']} but failed gatekeeper: "
                f"{report.error_code}: {report.error_message}"
            )


def test_compute_benchmark_summary_metrics_and_false_positive():
    rows = [
        {
            "id": "sn2_finkelstein",
            "expected": "verified_ts",
            "status": "ok",
            "verified_ts": True,
            "ep_ok": True,
            "is_barrierless": False,
            "barrier_kcal": 16.0,
            "lit_ea_kcal": 14.0,
            "runtime_s": 2.5,
        },
        {
            "id": "acoh_barrierless",
            "expected": "barrierless",
            "status": "ok",
            "verified_ts": False,
            "ep_ok": True,
            "is_barrierless": True,
            "barrier_kcal": 0.0,
            "lit_ea_kcal": 0.0,
            "runtime_s": 1.2,
        },
        {
            "id": "bad_fp_ts",
            "expected": "challenging",
            "status": "ok",
            "verified_ts": True,
            "ep_ok": False,
            "is_barrierless": False,
            "barrier_kcal": 50.0,
            "lit_ea_kcal": 30.0,
            "stepwise_detected": True,
            "runtime_s": 3.0,
        },
        {
            "id": "pd_reject",
            "expected": "gk_reject",
            "status": "gk_reject",
            "verified_ts": False,
            "ep_ok": False,
            "is_barrierless": False,
            "barrier_kcal": 0.0,
            "lit_ea_kcal": 0.0,
            "runtime_s": 0.1,
        },
        {
            "id": "unverified_with_lit",
            "expected": "verified_ts",
            "status": "ok",
            "verified_ts": False,
            "ep_ok": False,
            "is_barrierless": False,
            "barrier_kcal": 99.0,
            "lit_ea_kcal": 20.0,
            "runtime_s": 4.0,
        },
    ]

    summary = compute_benchmark_summary(rows)
    assert summary["total"] == 5
    assert summary["crashes"] == 0
    assert summary["timeouts"] == 0
    assert summary["false_positive_ts"] == 1
    assert summary["verified_ts_count"] == 1
    assert summary["barrierless_count"] == 1
    assert summary["gk_reject_ok"] == 1
    assert summary["stepwise_detected_count"] == 1
    # MAE includes sn2_finkelstein (|16-14|=2.0), acoh_barrierless (|0-0|=0.0),
    # and bad_fp_ts (|50-30|=20.0) because verified_ts=True on non-reject OK row.
    # Excludes pd_reject (gk_reject) and unverified_with_lit (neither verified_ts nor barrierless).
    assert summary["mae_n"] == 3
    assert summary["barrier_mae_kcal"] == round((2.0 + 0.0 + 20.0) / 3.0, 3)


def test_compute_benchmark_summary_empty_and_crashes():
    empty = compute_benchmark_summary([])
    assert empty["total"] == 0
    assert empty["crashes"] == 0
    assert empty["false_positive_ts"] == 0
    assert empty["barrier_mae_kcal"] is None

    crashed = compute_benchmark_summary(
        [
            {"id": "c1", "status": "crash", "runtime_s": 0.5},
            {"id": "t1", "status": "timeout", "runtime_s": 60.0},
        ]
    )
    assert crashed["total"] == 2
    assert crashed["crashes"] == 1
    assert crashed["timeouts"] == 1
    assert crashed["pass_rate_pct"] == 0.0


def test_pinned_env_and_cli_help():
    assert PINNED_ENV["OMP_NUM_THREADS"] == "1"
    assert PINNED_ENV["OPENBLAS_NUM_THREADS"] == "1"
    assert PINNED_ENV["MKL_NUM_THREADS"] == "1"
    assert PINNED_ENV["USE_FAKEREDIS"] == "true"
    assert PINNED_ENV["WORKER_BACKEND"] == "local"
    assert PINNED_ENV["MLIP_BACKEND"] == "mace_omol"
    assert PINNED_ENV["GENERATIVE_TS_MODEL"] == "disabled"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "run_benchmark.py"), "--help"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=15,
    )
    assert proc.returncode == 0
    for flag in ("--subset", "--limit", "--timeout", "--out", "--fail-on-false-ts"):
        assert flag in proc.stdout
