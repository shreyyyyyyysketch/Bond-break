"""FastAPI application for BondBreak v7.0 Phase 2.

Endpoints:
- `GET  /health`                    : health check & active worker/MLIP backend metadata
- `POST /api/decompose`             : Groq Llama-3.3-70B multi-step mechanism decomposition
- `POST /api/simulate`              : Gatekeeper (400) -> Canonical Cache (200) -> Async Queue (202)
- `GET  /api/reactions/{cache_key}` : Permanent shareable cached reaction lookup
- `GET  /r/{cache_key}`             : SPA entry point for permanent shareable reaction links
- `GET  /api/jobs/{job_id}`         : Polling fallback returning status, queue position, logs & result
- `GET  /api/jobs/{job_id}/stream`  : Resilient SSE stream backed by Redis Streams w/ Last-Event-ID resume
- `POST /api/chat`                  : Groq Q&A endpoint
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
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
from backend.chem.gatekeeper import GatekeeperError, validate_reaction_step
from backend.chem.llm_gateway import LLMGateway
from backend.config import Settings, get_settings
from backend.worker.tasks import execute_job_with_store

logger = logging.getLogger(__name__)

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
        bench_path = Path(__file__).resolve().parents[2] / "benchmarks" / "reactions.json"
        if not bench_path.exists():
            return JSONResponse(
                status_code=200,
                content={"total": 0, "core_count": 0, "subsets": {}, "reactions": []},
            )
        try:
            reactions = json.loads(bench_path.read_text(encoding="utf-8"))
            if not isinstance(reactions, list):
                reactions = []
        except Exception:
            logger.warning("Failed to read benchmark reactions file at %s", bench_path, exc_info=True)
            return JSONResponse(
                status_code=200,
                content={"total": 0, "core_count": 0, "subsets": {}, "reactions": []},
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

        @app.get("/")
        async def serve_index():
            index_file = FRONTEND_DIR / "index.html"
            if index_file.exists():
                return FileResponse(str(index_file))
            return {"message": "BondBreak v7.0 API running"}

        @app.get("/r/{cache_key}")
        async def serve_shared_reaction(cache_key: str):
            index_file = FRONTEND_DIR / "index.html"
            if index_file.exists():
                return FileResponse(str(index_file))
            return {"message": "BondBreak v7.0 API running"}

    return app


app = create_app()
