#!/usr/bin/env python3
"""BondBreak v7.0 Phase 3 reproducible benchmark CI harness.

Runs curated reactions from benchmarks/reactions.json inside isolated
single-threaded subprocesses and reports Pass Rate, Crash Count,
False-Positive TS Rate (target: 0%), Barrier MAE vs literature, and runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REACTIONS_PATH = Path(__file__).resolve().parent / "reactions.json"
RESULT_SENTINEL = "BENCH_RESULT_JSON:"

PINNED_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "USE_FAKEREDIS": "true",
    "WORKER_BACKEND": "local",
    "MLIP_BACKEND": "mace_omol",
    "GENERATIVE_TS_MODEL": "disabled",
}

_WORKER_SCRIPT = r"""
import json
import sys
import time

from backend.api.schemas import ElementaryStep
from backend.chem.gatekeeper import validate_reaction_step
from backend.chem.irc_diagnostics import classify_validation_tier
from backend.config import get_settings
from backend.worker.tasks import run_simulation_pipeline

SENTINEL = "BENCH_RESULT_JSON:"

case = json.loads(sys.stdin.read())
t0 = time.perf_counter()

cfg = get_settings()
gk = validate_reaction_step(
    case["reactant_smiles"],
    case["product_smiles"],
    total_charge=case["total_charge"],
    spin_multiplicity=case["spin_multiplicity"],
    settings=cfg,
    raise_on_fail=False,
)

row = {
    "id": case["id"],
    "subset": case.get("subset", "full"),
    "expected": case.get("expected", "challenging"),
    "lit_ea_kcal": case.get("lit_ea_kcal"),
    "gk_passed": bool(gk.passed),
    "gk_error_code": gk.error_code,
    "verified_ts": False,
    "ep_ok": False,
    "is_barrierless": False,
    "barrier_kcal": None,
    "reaction_energy_kcal": None,
    "delta_g_ddagger_kcal": None,
    "primary_imag_cm1": None,
    "reaction_label": "",
    "lane_used": "",
    "confidence_tier": "",
    "validation_tier": "",
    "mismatch_reason": None,
    "no_bond_change": False,
    "unphysical_energy": False,
    "reference_mismatch": False,
    "is_smooth": True,
    "calculator_used": "",
    "stepwise_detected": False,
    "stepwise_mechanism": None,
    "error": None,
}

if not gk.passed:
    row["status"] = "gk_reject"
    row["error"] = gk.error_message
    row["runtime_s"] = round(time.perf_counter() - t0, 3)
    print(SENTINEL + json.dumps(row), flush=True)
    sys.exit(0)

step = ElementaryStep(
    step_index=1,
    name=case["id"],
    description=case.get("notes", ""),
    reactant_smiles=case["reactant_smiles"],
    product_smiles=case["product_smiles"],
    total_charge=case["total_charge"],
    spin_multiplicity=case["spin_multiplicity"],
    solvent=case["solvent"],
    reaction_class=case.get("reaction_class", "other"),
    is_ionic=bool(case.get("is_ionic", False)),
)

res = run_simulation_pipeline(
    step,
    reaction_name=case["id"],
    cache_key=f"bench_{case['id']}",
    settings=cfg,
)

freq = res.get("frequency_report") or {}
ep = res.get("endpoint_check") or {}
sanity = res.get("irc_sanity") or {}
energy_ref = res.get("energy_reference") or {}
smoothness = res.get("irc_smoothness") or {}
thermo = res.get("thermo") or {}
stepwise = res.get("stepwise_suggestion") or {}

verified_ts = bool(freq.get("verified_ts", False))
ep_ok = bool(ep.get("verified", False))
is_barrierless = bool(res.get("is_barrierless", False))
no_bond_change = bool(sanity.get("no_bond_change", False))
unphysical_energy = bool(energy_ref.get("unphysical_energy", False))
reference_mismatch = bool(energy_ref.get("reference_mismatch", False))
is_smooth = bool(smoothness.get("is_smooth", True))
mismatch_reason = ep.get("mismatch_reason")
validation_tier = res.get("validation_tier") or classify_validation_tier(
    no_bond_change=no_bond_change,
    unphysical_energy=unphysical_energy,
    reference_mismatch=reference_mismatch,
    is_smooth=is_smooth,
    verified_ts=verified_ts,
    ep_verified=ep_ok,
    is_barrierless=is_barrierless,
    mismatch_reason=mismatch_reason,
    coupled_modes_count=len(ep.get("coupled_modes") or []),
)

row.update(
    {
        "status": "ok",
        "verified_ts": verified_ts,
        "ep_ok": ep_ok,
        "is_barrierless": is_barrierless,
        "barrier_kcal": res.get("barrier_kcal"),
        "reaction_energy_kcal": res.get("reaction_energy_kcal"),
        "delta_g_ddagger_kcal": thermo.get("delta_g_ddagger_kcal"),
        "primary_imag_cm1": freq.get("primary_imaginary_cm1"),
        "reaction_label": res.get("reaction_label", ""),
        "lane_used": res.get("lane_used", ""),
        "confidence_tier": res.get("confidence_tier", ""),
        "validation_tier": validation_tier,
        "mismatch_reason": mismatch_reason,
        "no_bond_change": no_bond_change,
        "unphysical_energy": unphysical_energy,
        "reference_mismatch": reference_mismatch,
        "is_smooth": is_smooth,
        "calculator_used": res.get("calculator_used", ""),
        "stepwise_detected": bool(stepwise.get("detected", False)),
        "stepwise_mechanism": stepwise.get("mechanism_type"),
        "runtime_s": round(time.perf_counter() - t0, 3),
    }
)

print(SENTINEL + json.dumps(row), flush=True)
"""


def _resolve_validation_tier(row: dict[str, Any]) -> str:
    tier = row.get("validation_tier")
    if tier in ("clean_pass", "ambiguous_edge", "quarantine_fail"):
        return str(tier)
    no_bond_change = bool(row.get("no_bond_change", False))
    unphysical_energy = bool(row.get("unphysical_energy", False))
    reference_mismatch = bool(row.get("reference_mismatch", False))
    if no_bond_change or unphysical_energy or reference_mismatch:
        return "quarantine_fail"
    is_smooth = bool(row.get("is_smooth", True))
    verified_ts = bool(row.get("verified_ts", False))
    ep_ok = bool(row.get("ep_ok", False))
    is_barrierless = bool(row.get("is_barrierless", False))
    mismatch_reason = row.get("mismatch_reason")
    if ((verified_ts and ep_ok) or (is_barrierless and ep_ok)) and is_smooth and mismatch_reason is None:
        return "clean_pass"
    return "ambiguous_edge"


def load_reactions(
    path: Path = REACTIONS_PATH,
    *,
    subset: str = "core",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load curated benchmark reactions filtered by subset and optional limit."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}")
    if subset == "core":
        selected = [r for r in data if r.get("subset") == "core"]
    elif subset == "full":
        selected = list(data)
    else:
        raise ValueError(f"Unsupported subset '{subset}'; expected 'core' or 'full'.")
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be non-negative")
        selected = selected[:limit]
    return selected


def compute_benchmark_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate CI metrics from benchmark result rows."""
    total = len(rows)
    crashes = 0
    timeouts = 0
    false_positive_ts = 0
    verified_ts_count = 0
    barrierless_count = 0
    gk_reject_ok = 0
    stepwise_detected_count = 0
    clean_pass_count = 0
    ambiguous_edge_count = 0
    quarantine_fail_count = 0
    abs_errors: list[float] = []
    total_runtime_s = 0.0

    for row in rows:
        status = row.get("status", "ok")
        expected = row.get("expected")
        verified_ts = bool(row.get("verified_ts", False))
        ep_ok = bool(row.get("ep_ok", False))
        is_barrierless = bool(row.get("is_barrierless", False))
        no_bond_change = bool(row.get("no_bond_change", False))
        unphysical_energy = bool(row.get("unphysical_energy", False))
        reference_mismatch = bool(row.get("reference_mismatch", False))
        lit_ea = row.get("lit_ea_kcal")
        barrier = row.get("barrier_kcal")

        rt = row.get("runtime_s")
        if isinstance(rt, (int, float)):
            total_runtime_s += float(rt)

        if row.get("stepwise_detected"):
            stepwise_detected_count += 1

        if status == "crash":
            crashes += 1
        elif status == "timeout":
            timeouts += 1
        elif status == "gk_reject":
            if expected is None or expected == "gk_reject":
                gk_reject_ok += 1

        # Zero-false-positive invariant: a TS must NEVER be marked verified without verified endpoints.
        if verified_ts and not ep_ok:
            false_positive_ts += 1

        if status == "ok":
            tier = _resolve_validation_tier(row)
            is_quarantined = (
                tier == "quarantine_fail"
                or no_bond_change
                or unphysical_energy
                or reference_mismatch
            )
            if is_quarantined:
                quarantine_fail_count += 1
            elif tier == "clean_pass":
                clean_pass_count += 1
            else:
                ambiguous_edge_count += 1

            if verified_ts and ep_ok and not is_quarantined:
                verified_ts_count += 1
            if is_barrierless:
                barrierless_count += 1
            if (
                expected != "gk_reject"
                and lit_ea is not None
                and barrier is not None
                and not is_quarantined
                and (verified_ts or is_barrierless)
            ):
                abs_errors.append(abs(float(barrier) - float(lit_ea)))

    barrier_mae_kcal = round(sum(abs_errors) / len(abs_errors), 3) if abs_errors else None
    clean_runs = total - crashes - timeouts
    pass_rate_pct = round((clean_runs / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "total": total,
        "crashes": crashes,
        "timeouts": timeouts,
        "false_positive_ts": false_positive_ts,
        "verified_ts_count": verified_ts_count,
        "barrierless_count": barrierless_count,
        "gk_reject_ok": gk_reject_ok,
        "clean_pass_count": clean_pass_count,
        "ambiguous_edge_count": ambiguous_edge_count,
        "quarantine_fail_count": quarantine_fail_count,
        "barrier_mae_kcal": barrier_mae_kcal,
        "mae_n": len(abs_errors),
        "stepwise_detected_count": stepwise_detected_count,
        "pass_rate_pct": pass_rate_pct,
        "total_runtime_s": round(total_runtime_s, 3),
    }


def _build_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(PINNED_ENV)
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if existing_pp:
        parts = existing_pp.split(os.pathsep)
        if repo_str not in parts:
            env["PYTHONPATH"] = os.pathsep.join([repo_str, existing_pp])
    else:
        env["PYTHONPATH"] = repo_str
    return env


def run_single_case(case: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    """Execute one benchmark reaction in an isolated subprocess."""
    env = _build_subprocess_env()
    t0 = time.perf_counter()
    base_row: dict[str, Any] = {
        "id": case["id"],
        "subset": case.get("subset", "full"),
        "expected": case.get("expected", "challenging"),
        "lit_ea_kcal": case.get("lit_ea_kcal"),
        "gk_passed": False,
        "gk_error_code": None,
        "verified_ts": False,
        "ep_ok": False,
        "is_barrierless": False,
        "barrier_kcal": None,
        "reaction_energy_kcal": None,
        "delta_g_ddagger_kcal": None,
        "primary_imag_cm1": None,
        "reaction_label": "",
        "lane_used": "",
        "confidence_tier": "",
        "validation_tier": "",
        "mismatch_reason": None,
        "no_bond_change": False,
        "unphysical_energy": False,
        "reference_mismatch": False,
        "is_smooth": True,
        "calculator_used": "",
        "stepwise_detected": False,
        "stepwise_mechanism": None,
        "error": None,
    }

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_SCRIPT],
            input=json.dumps(case),
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(REPO_ROOT),
            env=env,
        )
    except subprocess.TimeoutExpired:
        base_row["status"] = "timeout"
        base_row["error"] = f"Timed out after {timeout:.1f}s"
        base_row["runtime_s"] = round(time.perf_counter() - t0, 3)
        return base_row

    elapsed = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        base_row["status"] = "crash"
        base_row["error"] = err_lines[-1] if err_lines else f"Exit code {proc.returncode}"
        base_row["runtime_s"] = elapsed
        return base_row

    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith(RESULT_SENTINEL):
            payload = line[len(RESULT_SENTINEL) :]
            row = json.loads(payload)
            row.setdefault("runtime_s", elapsed)
            return row

    err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
    base_row["status"] = "crash"
    base_row["error"] = err_lines[-1] if err_lines else "Missing BENCH_RESULT_JSON output"
    base_row["runtime_s"] = elapsed
    return base_row


def _fmt_num(val: Any, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{float(val):.1f}{suffix}"


def print_summary_table(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """Print a crisp tabular benchmark report and aggregate summary metrics."""
    headers = (
        "ID",
        "Expected",
        "Status",
        "Outcome",
        "Tier",
        "Barrier",
        "Lit Ea",
        "ΔG‡",
        "Imag",
        "EP",
        "Stepwise",
        "Time(s)",
    )
    widths = (22, 12, 10, 12, 15, 8, 8, 8, 8, 4, 12, 7)

    def fmt_row(cols: tuple[str, ...]) -> str:
        return "  ".join(str(c)[:w].ljust(w) for c, w in zip(cols, widths))

    sep = "  ".join("-" * w for w in widths)
    print(fmt_row(headers))
    print(sep)

    for r in rows:
        status = r.get("status", "ok")
        if status == "gk_reject":
            outcome = r.get("gk_error_code") or "rejected"
            tier_str = "—"
        elif status == "ok":
            tier_str = _resolve_validation_tier(r)
            if r.get("verified_ts") and r.get("ep_ok"):
                outcome = "verified_ts"
            elif r.get("verified_ts") and not r.get("ep_ok"):
                outcome = "FALSE_POS_TS"
            elif r.get("is_barrierless"):
                outcome = "barrierless"
            else:
                outcome = "unverified"
        else:
            outcome = status
            tier_str = "—"

        ep_str = "yes" if r.get("ep_ok") else ("—" if status != "ok" else "no")
        sw_str = (r.get("stepwise_mechanism") or "yes") if r.get("stepwise_detected") else "—"
        print(
            fmt_row(
                (
                    str(r.get("id", "")),
                    str(r.get("expected", "")),
                    str(status),
                    str(outcome),
                    str(tier_str),
                    _fmt_num(r.get("barrier_kcal")),
                    _fmt_num(r.get("lit_ea_kcal")),
                    _fmt_num(r.get("delta_g_ddagger_kcal")),
                    _fmt_num(r.get("primary_imag_cm1")),
                    ep_str,
                    sw_str,
                    _fmt_num(r.get("runtime_s")),
                )
            )
        )

    print(sep)
    mae_str = f"{summary['barrier_mae_kcal']:.3f} kcal/mol (n={summary['mae_n']})" if summary["barrier_mae_kcal"] is not None else "n/a"
    print(
        f"Summary: total={summary['total']}  "
        f"pass_rate={summary['pass_rate_pct']:.1f}%  "
        f"crashes={summary['crashes']}  "
        f"timeouts={summary['timeouts']}  "
        f"false_positive_ts={summary['false_positive_ts']}  "
        f"verified_ts={summary['verified_ts_count']}  "
        f"barrierless={summary['barrierless_count']}  "
        f"gk_reject_ok={summary['gk_reject_ok']}  "
        f"clean_pass={summary['clean_pass_count']}  "
        f"ambiguous_edge={summary['ambiguous_edge_count']}  "
        f"quarantine_fail={summary['quarantine_fail_count']}  "
        f"stepwise={summary['stepwise_detected_count']}  "
        f"mae={mae_str}  "
        f"runtime={summary['total_runtime_s']:.2f}s"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BondBreak v7.0 Phase 3 reproducible chemistry benchmark suite.",
    )
    parser.add_argument(
        "--subset",
        choices=("core", "full"),
        default="core",
        help="Benchmark subset to run: 'core' (5 fast reactions) or 'full' (all 26 reactions). Default: core.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of reactions to execute after subset filtering.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-reaction subprocess timeout in seconds. Default: 60.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report (summary + rows).",
    )
    parser.add_argument(
        "--fail-on-false-ts",
        action="store_true",
        help="Exit with non-zero status if false_positive_ts > 0.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = load_reactions(REACTIONS_PATH, subset=args.subset, limit=args.limit)
    rows: list[dict[str, Any]] = []
    for case in cases:
        rows.append(run_single_case(case, timeout=args.timeout))

    summary = compute_benchmark_summary(rows)
    print_summary_table(rows, summary)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "subset": args.subset,
            "limit": args.limit,
            "timeout": args.timeout,
            "pinned_env": PINNED_ENV,
            "summary": summary,
            "rows": rows,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.fail_on_false_ts and summary["false_positive_ts"] > 0:
        print(
            f"FAIL: detected {summary['false_positive_ts']} false-positive TS result(s).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
