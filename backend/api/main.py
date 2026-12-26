"""FastAPI application for BondBreak.

Endpoints:
- `GET  /health`                    : health check & active worker/MLIP backend metadata
- `POST /api/decompose`             : Groq Llama-3.3-70B multi-step mechanism decomposition
- `POST /api/simulate`              : Gatekeeper (400) -> Canonical Cache (200) -> Async Queue (202)
- `POST /api/audit-xyz`             : Zero-GPU IRC/bond/energy sanity auditor for any multi-frame .xyz
- `GET  /api/reactions/{cache_key}` : Permanent shareable cached reaction lookup
- `GET  /api/benchmark/summary`     : Benchmark reactions & latest core CI report
- `GET  /api/jobs/{job_id}`         : Polling fallback returning status, queue position, logs & result
- `GET  /api/jobs/{job_id}/stream`  : Resilient SSE stream backed by Redis Streams w/ Last-Event-ID resume
- `POST /api/chat`                  : Groq Q&A endpoint
- `GET  /`                          : Editorial landing page with live 3D hero
- `GET  /studio`                    : Minimalist 3Dmol.js reaction studio
- `GET  /benchmarks`                : Live benchmark results & dataset page
- `GET  /audit`                     : Standalone .xyz trajectory auditor UI
- `GET  /r/{cache_key}`             : Permanent shareable reaction links with Open Graph tags
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Callable

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from backend.api.cache import JobStore, build_canonical_cache_key, make_job_store
from backend.api.schemas import (
    ChatRequest,
    ChatResponse,
    DecomposeRequest,
    ElementaryStep,
    JobStatusResponse,
    ReactionPlan,
    SimulateAcceptedResponse,
    SimulateRequest,
)
from backend.chem.bond_tracker import track_trajectory_bonds
from backend.chem.gatekeeper import GatekeeperError, validate_reaction_step
from backend.chem.irc_diagnostics import (
    analyze_energy_sanity,
    analyze_irc_smoothness,
    analyze_trajectory_bonds,
    classify_validation_tier,
    parse_xyz_trajectory,
)
from backend.chem.llm_gateway import LLMGateway
from backend.config import Settings, get_settings
from backend.worker.tasks import execute_job_with_store

logger = logging.getLogger(__name__)


class AuditXyzRequest(BaseModel):
    xyz_text: str = Field(min_length=1, max_length=2_000_000)
    solvent: str = Field(default="gas", max_length=40)
    solvation_mode: str = Field(default="gas_only", max_length=40)
    reacting_bonds: list[tuple[int, int]] | None = None
    max_abs_de_kcal: float = Field(default=50.0, gt=0.0, le=500.0)
    max_step_jump_kcal: float = Field(default=12.0, gt=0.0, le=200.0)
    ts_frame_index: int | None = Field(default=None, ge=0)
    name: str = Field(default="Uploaded trajectory", max_length=120)

import os

FRONTEND_DIR = Path(os.getenv("BONDBREAK_FRONTEND_DIR") or (Path(__file__).resolve().parents[2] / "frontend"))


def default_dispatch_job(
    *,
    worker_backend: str,
    store: JobStore,
    job_id: str,
    step_dict: dict[str, Any],
    reaction_name: str,
    cache_key: str,
    settings: Settings,
) -> None:
    """Route job execution to Modal (`.spawn()`), Celery (`gpu` queue), or local background thread."""
    if worker_backend == "modal":
        from backend.worker.modal_worker import dispatch_modal_job

        dispatch_modal_job(job_id, step_dict, reaction_name, cache_key)
        return

    if worker_backend == "celery":
        from backend.worker.celery_worker import dispatch_celery_job

        dispatch_celery_job(job_id, step_dict, reaction_name, cache_key)
        return

    # Local async executor (for single-node dev & automated tests)
    import threading

    def _runner() -> None:
        try:
            execute_job_with_store(
                store,
                job_id,
                step_dict,
                reaction_name=reaction_name,
                cache_key=cache_key,
                settings=settings,
            )
        except Exception:
            # Error already persisted to Redis job state + SSE stream
            pass

    thread = threading.Thread(target=_runner, name=f"bondbreak-job-{job_id[:8]}", daemon=True)
    thread.start()


def create_app(
    *,
    settings: Settings | None = None,
    job_store: JobStore | None = None,
    llm_gateway: LLMGateway | None = None,
    dispatcher: Callable[..., None] | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "job_store") or app.state.job_store is None:
            app.state.job_store = make_job_store(cfg)
        yield

    app = FastAPI(
        title="BondBreak v6.1 API",
        version=cfg.pipeline_version,
        description="Async, MLIP-powered 3D chemical reaction Transition State (TS) & IRC simulation platform.",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.job_store = job_store
    app.state.llm_gateway = llm_gateway or LLMGateway(settings=cfg)
    app.state.dispatcher = dispatcher or default_dispatch_job

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_store(request: Request) -> JobStore:
        store = request.app.state.job_store
        if store is None:
            store = make_job_store(cfg)
            request.app.state.job_store = store
        return store

    def get_llm(request: Request) -> LLMGateway:
        return request.app.state.llm_gateway

    # ── Health ────────────────────────────────────────────────────────────────

    @app.get("/health")
    async def health(store: JobStore = Depends(get_store)) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": cfg.pipeline_version,
            "worker_backend": cfg.worker_backend,
            "mlip_backend": cfg.mlip_backend,
            "generative_ts_model": cfg.generative_ts_model,
            "queue_length": store.queue_length(),
        }

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    # ── Multi-Step Mechanism Decomposition ────────────────────────────────────

    @app.post("/api/decompose", response_model=ReactionPlan)
    async def decompose(req: DecomposeRequest, llm: LLMGateway = Depends(get_llm)) -> ReactionPlan:
        try:
            plan = llm.decompose_reaction(req.reaction, solvent_override=req.solvent)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"error_code": "PARSE_ERROR", "error": str(exc)})
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail={"error_code": "LLM_UNAVAILABLE", "error": str(exc)})
        return plan

    # ── Async Simulation Endpoint ─────────────────────────────────────────────

    @app.post("/api/simulate")
    async def simulate(
        req: SimulateRequest,
        store: JobStore = Depends(get_store),
        llm: LLMGateway = Depends(get_llm),
    ) -> Response:
        plan: ReactionPlan | None = None
        step: ElementaryStep

        # Option A: Explicit SMILES step supplied directly
        if req.reactant_smiles and req.product_smiles:
            charge = 0 if req.total_charge is None else req.total_charge
            if req.total_charge is None:
                from rdkit import Chem

                charge = sum(
                    Chem.GetFormalCharge(m)
                    for part in req.reactant_smiles.split(".")
                    if (m := Chem.MolFromSmiles(part.strip())) is not None
                )
            from backend.chem.calculators import detect_charge_separation
            from rdkit import Chem

            if req.spin_multiplicity is None:
                total_e = sum(
                    sum(a.GetAtomicNum() for a in Chem.AddHs(m).GetAtoms()) - Chem.GetFormalCharge(m)
                    for part in req.reactant_smiles.split(".")
                    if (m := Chem.MolFromSmiles(part.strip())) is not None
                )
                mult = 2 if (total_e % 2 == 1) else 1
            else:
                mult = req.spin_multiplicity
            charge_sep = detect_charge_separation(req.reactant_smiles, req.product_smiles)
            solvent = (req.solvent or ("water" if (charge != 0 or charge_sep) else "gas")).strip().lower()
            is_ionic = req.is_ionic if req.is_ionic is not None else (charge != 0 or charge_sep)
            step = ElementaryStep(
                step_index=req.step_index or 1,
                name="Direct Elementary Step",
                description="Explicit reactant/product SMILES submission.",
                reactant_smiles=req.reactant_smiles.strip(),
                product_smiles=req.product_smiles.strip(),
                total_charge=charge,
                spin_multiplicity=mult,
                solvent=solvent,
                reaction_class=req.reaction_class or ("sn2" if is_ionic else "other"),
                is_ionic=is_ionic,
            )
            reaction_name = req.reaction or f"{step.reactant_smiles} >> {step.product_smiles}"
        elif req.reaction:
            try:
                plan = llm.decompose_reaction(req.reaction, solvent_override=req.solvent)
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"error_code": "PARSE_ERROR", "error": str(exc)})
            except RuntimeError as exc:
                return JSONResponse(status_code=503, content={"error_code": "LLM_UNAVAILABLE", "error": str(exc)})

            if req.step_index is not None:
                matches = [s for s in plan.elementary_steps if s.step_index == req.step_index]
                if not matches:
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error_code": "INVALID_STEP_INDEX",
                            "error": f"Step {req.step_index} not found in {len(plan.elementary_steps)}-step mechanism.",
                        },
                    )
                step = matches[0]
            else:
                step = plan.elementary_steps[0]
            reaction_name = plan.reaction_name
        else:
            return JSONResponse(
                status_code=400,
                content={
                    "error_code": "MISSING_REACTION",
                    "error": "Provide either `reaction` text or both `reactant_smiles` and `product_smiles`.",
                },
            )

        # Override solvent/charge/spin if caller explicitly specified them
        if req.solvent:
            step = step.model_copy(update={"solvent": req.solvent.strip().lower()})
        if req.total_charge is not None:
            step = step.model_copy(update={"total_charge": req.total_charge})
        if req.spin_multiplicity is not None:
            step = step.model_copy(update={"spin_multiplicity": req.spin_multiplicity})
        if req.is_ionic is not None:
            step = step.model_copy(update={"is_ionic": req.is_ionic})

        # ── Strict Zero-GPU RDKit Gatekeeper (<50ms) ──────────────────────────
        try:
            gk_report = validate_reaction_step(
                step.reactant_smiles,
                step.product_smiles,
                total_charge=step.total_charge,
                spin_multiplicity=step.spin_multiplicity,
                settings=cfg,
                raise_on_fail=True,
            )
        except GatekeeperError as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "error_code": exc.error_code,
                    "error": str(exc),
                    "detail": exc.report.model_dump(),
                },
            )

        # ── Canonical SHA-256 Cache Check ─────────────────────────────────────
        cache_key, cache_preimage = build_canonical_cache_key(
            gk_report.canonical_reactant_smiles,
            gk_report.canonical_product_smiles,
            step.total_charge,
            step.spin_multiplicity,
            step.solvent,
            pipeline_version=cfg.pipeline_version,
        )

        if not req.force_recompute:
            cached = store.get_cached_result(cache_key)
            if cached is not None:
                cached["cache_hit"] = True
                cached["cache_key"] = cache_key
                cached["share_url"] = f"/r/{cache_key}"
                return JSONResponse(status_code=200, content=cached)

        # ── Enqueue Async Worker Job (202 Accepted) ───────────────────────────
        step_dump = step.model_dump()
        plan_dump = plan.model_dump() if plan is not None else None
        job_id, queue_pos, _ = store.create_job(
            cache_key=cache_key,
            worker_backend=cfg.worker_backend,
            plan=plan_dump,
            step=step_dump,
        )

        try:
            app.state.dispatcher(
                worker_backend=cfg.worker_backend,
                store=store,
                job_id=job_id,
                step_dict=step_dump,
                reaction_name=reaction_name,
                cache_key=cache_key,
                settings=cfg,
            )
        except Exception as exc:
            store.fail_job(job_id, f"Failed to dispatch worker job: {exc}", error_code="DISPATCH_ERROR")
            return JSONResponse(
                status_code=503,
                content={"error_code": "DISPATCH_ERROR", "error": f"Worker dispatch failed: {exc}"},
            )

        accepted = SimulateAcceptedResponse(
            job_id=job_id,
            status="queued",
            queue_position=queue_pos,
            cache_key=cache_key,
            cache_hit=False,
            worker_backend=cfg.worker_backend,
            step=step,
            plan=plan,
            stream_url=f"/api/jobs/{job_id}/stream",
            poll_url=f"/api/jobs/{job_id}",
        )
        return JSONResponse(status_code=202, content=accepted.model_dump())

    # ── Permanent Shareable Reaction Lookup ───────────────────────────────────

    @app.get("/api/reactions/{cache_key}")
    async def get_cached_reaction(cache_key: str, store: JobStore = Depends(get_store)) -> JSONResponse:
        cached = store.get_cached_result(cache_key)
        if cached is None:
            raise HTTPException(
                status_code=404,
                detail={"error_code": "REACTION_NOT_FOUND", "error": f"Reaction '{cache_key}' not found."},
            )
        cached["cache_hit"] = True
        cached["cache_key"] = cache_key
        cached["share_url"] = f"/r/{cache_key}"
        return JSONResponse(status_code=200, content=cached)

    @app.get("/api/reactions/{cache_key}/card")
    async def get_cached_reaction_card(cache_key: str, store: JobStore = Depends(get_store)) -> JSONResponse:
        cached = store.get_cached_result(cache_key)
        if cached is None:
            raise HTTPException(
                status_code=404,
                detail={"error_code": "REACTION_NOT_FOUND", "error": f"Reaction '{cache_key}' not found."},
            )
        thermo = cached.get("thermo") if isinstance(cached.get("thermo"), dict) else {}
        refinement = cached.get("refinement") if isinstance(cached.get("refinement"), dict) else {}
        ep = cached.get("endpoint_check") if isinstance(cached.get("endpoint_check"), dict) else {}
        sanity = cached.get("irc_sanity") if isinstance(cached.get("irc_sanity"), dict) else {}
        energy_ref = cached.get("energy_reference") if isinstance(cached.get("energy_reference"), dict) else {}
        method = (
            refinement.get("refined_method")
            if refinement.get("refined") and refinement.get("refined_method")
            else refinement.get("draft_method") or cached.get("calculator_used") or ""
        )
        card = {
            "cache_key": cache_key,
            "reaction_name": cached.get("reaction_name", ""),
            "reaction_label": cached.get("reaction_label", ""),
            "solvent": cached.get("solvent", "gas"),
            "solvation_mode": cached.get("solvation_mode", "gas_only"),
            "barrier_kcal": cached.get("barrier_kcal"),
            "delta_g_ddagger_kcal": thermo.get("delta_g_ddagger_kcal"),
            "half_life_label": thermo.get("half_life_label", ""),
            "confidence_tier": cached.get("confidence_tier", "unverified"),
            "validation_tier": cached.get("validation_tier", "clean_pass"),
            "mismatch_reason": ep.get("mismatch_reason"),
            "no_bond_change": bool(sanity.get("no_bond_change", False)),
            "unphysical_energy": bool(energy_ref.get("unphysical_energy", False)),
            "reference_mismatch": bool(energy_ref.get("reference_mismatch", False)),
            "estimated_mae_kcal": refinement.get("estimated_mae_kcal", ""),
            "method": method,
            "is_barrierless": bool(cached.get("is_barrierless", False)),
            "share_url": f"/r/{cache_key}",
        }
        return JSONResponse(status_code=200, content=card)

    @app.get("/api/benchmark/summary")
    async def get_benchmark_summary() -> JSONResponse:
        bench_dir = Path(os.getenv("BONDBREAK_BENCHMARKS_DIR") or (Path(__file__).resolve().parents[2] / "benchmarks"))
        bench_path = bench_dir / "reactions.json"
        report_path = bench_dir / "latest_core_report.json"
        latest_report: dict[str, Any] | None = None
        if report_path.exists():
            try:
                loaded_report = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(loaded_report, dict):
                    latest_report = loaded_report
            except Exception:
                logger.warning("Failed to read latest benchmark report at %s", report_path, exc_info=True)
        if not bench_path.exists():
            return JSONResponse(
                status_code=200,
                content={"total": 0, "core_count": 0, "subsets": {}, "reactions": [], "latest_core_report": latest_report},
            )
        try:
            reactions = json.loads(bench_path.read_text(encoding="utf-8"))
            if not isinstance(reactions, list):
                reactions = []
        except Exception:
            logger.warning("Failed to read benchmark reactions file at %s", bench_path, exc_info=True)
            return JSONResponse(
                status_code=200,
                content={"total": 0, "core_count": 0, "subsets": {}, "reactions": [], "latest_core_report": latest_report},
            )
        total = len(reactions)
        core_count = sum(1 for r in reactions if isinstance(r, dict) and r.get("subset") == "core")
        return JSONResponse(
            status_code=200,
            content={
                "total": total,
                "core_count": core_count,
                "subsets": {"core": core_count, "full": total - core_count},
                "reactions": reactions,
                "latest_core_report": latest_report,
            },
        )

    @app.post("/api/audit-xyz")
    async def audit_xyz_trajectory(req: AuditXyzRequest) -> JSONResponse:
        try:
            symbols, frames, energies = parse_xyz_trajectory(req.xyz_text)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "INVALID_XYZ", "error": f"Could not parse .xyz trajectory: {exc}"},
            ) from exc
        if len(frames) < 2:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "TOO_FEW_FRAMES", "error": "Upload a multi-frame .xyz trajectory (at least 2 frames)."},
            )
        if len(frames) > 500:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "TOO_MANY_FRAMES", "error": "Maximum 500 frames per audit."},
            )
        if len(symbols) > 120:
            raise HTTPException(
                status_code=400,
                detail={"error_code": "TOO_MANY_ATOMS", "error": "Maximum 120 atoms per frame for instant audit."},
            )

        e0 = float(energies[0])
        rel_energies = [round(float(e) - e0, 4) for e in energies]
        ts_idx = req.ts_frame_index if (req.ts_frame_index is not None and req.ts_frame_index < len(frames)) else int(np.argmax(rel_energies))
        norm_solvent = (req.solvent or "gas").strip().lower() or "gas"
        norm_mode = (req.solvation_mode or ("gas_only" if norm_solvent == "gas" else "alpb_xtb_fallback")).strip().lower()

        bonds_report = analyze_trajectory_bonds(
            symbols,
            frames,
            reacting_bonds=req.reacting_bonds,
            thresholds_ang=(1.8, 2.0, 2.2),
            coupled_delta_ang=0.15,
        )
        energy_report = analyze_energy_sanity(
            rel_energies,
            rel_energies,
            solvent=norm_solvent,
            solvation_mode=norm_mode,
            fragment_count_delta=int(bonds_report.get("fragment_count_delta", 0)),
            max_abs_de_kcal=req.max_abs_de_kcal,
            max_step_jump_kcal=req.max_step_jump_kcal,
        )
        smooth_report = analyze_irc_smoothness(
            symbols,
            frames,
            rel_energies,
            ts_idx,
        )
        tier = classify_validation_tier(
            no_bond_change=bool(bonds_report.get("no_bond_change", False)),
            unphysical_energy=bool(energy_report.get("unphysical_energy", False)),
            reference_mismatch=bool(energy_report.get("reference_mismatch", False)),
            is_smooth=bool(smooth_report.get("is_smooth", True)),
            verified_ts=not bool(bonds_report.get("no_bond_change", False)) and not bool(energy_report.get("unphysical_energy", False)),
            ep_verified=not bool(bonds_report.get("no_bond_change", False)) and bool(smooth_report.get("is_smooth", True)),
            mismatch_reason="no_bond_change" if bonds_report.get("no_bond_change") else None,
            coupled_modes_count=len(bonds_report.get("coupled_modes") or []),
        )
        bonds_v2, _ = track_trajectory_bonds(symbols, frames)

        return JSONResponse(
            status_code=200,
            content={
                "name": req.name,
                "atom_count": len(symbols),
                "frame_count": len(frames),
                "ts_frame_index": ts_idx,
                "barrier_kcal": round(max(rel_energies) - rel_energies[0], 3),
                "reaction_energy_kcal": round(rel_energies[-1] - rel_energies[0], 3),
                "symbols": symbols,
                "frames": [[[round(float(c), 4) for c in xyz] for xyz in fr] for fr in frames],
                "energies_kcal": rel_energies,
                "bonds_v2": [[b.model_dump() for b in frame_bonds] for frame_bonds in bonds_v2],
                "validation_tier": tier,
                "irc_sanity": bonds_report,
                "energy_reference": energy_report,
                "irc_smoothness": smooth_report,
            },
        )

    # ── Job Polling Fallback ──────────────────────────────────────────────────

    @app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job_status(job_id: str, store: JobStore = Depends(get_store)) -> JobStatusResponse:
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"error_code": "JOB_NOT_FOUND", "error": f"Job '{job_id}' not found."})
        return JobStatusResponse(
            job_id=job["job_id"],
            status=job["status"],
            stage=job["stage"],
            pct=job["pct"],
            message=job["message"],
            queue_position=job["queue_position"],
            cache_key=job["cache_key"],
            worker_backend=job["worker_backend"],
            created_at=job["created_at"],
            updated_at=job["updated_at"],
            logs=job["logs"],
            error=job["error"],
            error_code=job["error_code"],
            result=job["result"],
            plan=job["plan"],
            last_event_id=job["last_event_id"],
        )

    # ── Resilient SSE Progress Stream with Last-Event-ID Replay ───────────────

    @app.get("/api/jobs/{job_id}/stream")
    async def stream_job_events(
        job_id: str,
        request: Request,
        last_event_id_header: str | None = Header(default=None, alias="Last-Event-ID"),
        last_event_id_query: str | None = Query(default=None, alias="last_event_id"),
        once: bool = Query(default=False, description="If true, replay available events and close (useful for tests/reconnect checks)."),
        store: JobStore = Depends(get_store),
    ) -> EventSourceResponse:
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"error_code": "JOB_NOT_FOUND", "error": f"Job '{job_id}' not found."})

        cursor = last_event_id_header or last_event_id_query or "0-0"

        async def event_generator() -> AsyncGenerator[dict[str, str], None]:
            nonlocal cursor
            idle_ticks = 0
            while True:
                if await request.is_disconnected():
                    break

                events = store.read_events(job_id, last_event_id=cursor, count=100)
                if events:
                    idle_ticks = 0
                    for ev in events:
                        cursor = ev["event_id"]
                        yield {
                            "id": ev["event_id"],
                            "event": ev["status"],
                            "data": json.dumps(ev),
                        }
                        if ev["status"] in ("completed", "failed"):
                            # Send final payload event with result/error snapshot
                            final_job = store.get_job(job_id)
                            if final_job is not None:
                                yield {
                                    "id": ev["event_id"],
                                    "event": "terminal",
                                    "data": json.dumps(
                                        {
                                            "job_id": job_id,
                                            "status": final_job["status"],
                                            "error": final_job["error"],
                                            "error_code": final_job["error_code"],
                                            "has_result": final_job["result"] is not None,
                                        }
                                    ),
                                }
                            return
                else:
                    current_job = store.get_job(job_id)
                    if current_job and current_job["status"] in ("completed", "failed"):
                        yield {
                            "id": cursor,
                            "event": "terminal",
                            "data": json.dumps(
                                {
                                    "job_id": job_id,
                                    "status": current_job["status"],
                                    "error": current_job["error"],
                                    "error_code": current_job["error_code"],
                                    "has_result": current_job["result"] is not None,
                                }
                            ),
                        }
                        return
                    if once:
                        return
                    idle_ticks += 1
                    if idle_ticks % 20 == 0:
                        yield {"event": "heartbeat", "data": json.dumps({"job_id": job_id})}

                if once:
                    return
                await asyncio.sleep(0.25)

        return EventSourceResponse(event_generator(), ping=15)

    # ── Chat Endpoint (Preserved from v5.0) ───────────────────────────────────

    @app.post("/api/chat", response_model=ChatResponse)
    @app.post("/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest, llm: LLMGateway = Depends(get_llm)) -> ChatResponse:
        return llm.chat(req.messages, context=req.context)

    # ── Static Frontend Hosting ───────────────────────────────────────────────

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        def _render_shared_reaction_html(cache_key: str, store: JobStore) -> HTMLResponse | dict[str, str]:
            index_file = FRONTEND_DIR / "index.html"
            if not index_file.exists():
                return {"message": "BondBreak API running"}
            raw_html = index_file.read_text(encoding="utf-8")
            cached = store.get_cached_result(cache_key)
            if not isinstance(cached, dict):
                return HTMLResponse(content=raw_html)
            rxn_name = html.escape(str(cached.get("reaction_name") or "BondBreak Reaction"), quote=True)
            solvent = html.escape(str(cached.get("solvent") or "gas"), quote=True)
            label = html.escape(str(cached.get("reaction_label") or "Reaction Simulation"), quote=True)
            ea = cached.get("barrier_kcal")
            de = cached.get("reaction_energy_kcal")
            thermo = cached.get("thermo") if isinstance(cached.get("thermo"), dict) else {}
            dg = thermo.get("delta_g_ddagger_kcal")
            tier = html.escape(str(cached.get("validation_tier") or "clean_pass"), quote=True)
            parts = [label]
            if ea is not None:
                parts.append(f"Ea = {float(ea):.1f} kcal/mol")
            if de is not None:
                parts.append(f"ΔE = {float(de):+.1f} kcal/mol")
            if dg is not None:
                parts.append(f"ΔG‡ = {float(dg):.1f} kcal/mol")
            parts.append(f"solvent: {solvent}")
            parts.append(f"tier: {tier}")
            og_title = f"{rxn_name} — BondBreak"
            og_desc = html.escape(" · ".join(parts), quote=True)
            meta_block = (
                f'  <meta property="og:type" content="website" />\n'
                f'  <meta property="og:title" content="{og_title}" />\n'
                f'  <meta property="og:description" content="{og_desc}" />\n'
                f'  <meta name="twitter:card" content="summary" />\n'
                f'  <meta name="twitter:title" content="{og_title}" />\n'
                f'  <meta name="twitter:description" content="{og_desc}" />\n'
                f'</head>'
            )
            return HTMLResponse(content=raw_html.replace("</head>", meta_block, 1))

        @app.get("/")
        async def serve_landing():
            landing_file = FRONTEND_DIR / "landing.html"
            if landing_file.exists():
                return FileResponse(str(landing_file), headers={"Cache-Control": "no-store"})
            index_file = FRONTEND_DIR / "index.html"
            if index_file.exists():
                return FileResponse(str(index_file))
            return {"message": "BondBreak API running"}

        @app.get("/studio")
        async def serve_studio():
            index_file = FRONTEND_DIR / "index.html"
            if index_file.exists():
                return FileResponse(str(index_file))
            return {"message": "BondBreak API running"}

        @app.get("/benchmarks")
        async def serve_benchmarks():
            bench_file = FRONTEND_DIR / "benchmarks.html"
            if bench_file.exists():
                return FileResponse(str(bench_file))
            return {"message": "Benchmarks page not found"}

        @app.get("/audit")
        async def serve_audit():
            audit_file = FRONTEND_DIR / "audit.html"
            if audit_file.exists():
                return FileResponse(str(audit_file))
            return {"message": "Audit page not found"}

        @app.get("/tapestry")
        async def serve_tapestry():
            tapestry_file = FRONTEND_DIR / "tapestry_demo.html"
            if tapestry_file.exists():
                return FileResponse(str(tapestry_file), headers={"Cache-Control": "no-store"})
            return {"message": "Tapestry page not found"}

        @app.get("/r/{cache_key}")
        async def serve_shared_reaction(cache_key: str, store: JobStore = Depends(get_store)):
            return _render_shared_reaction_html(cache_key, store)

    return app


app = create_app()
