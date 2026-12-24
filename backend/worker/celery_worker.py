"""Celery GPU worker adapter (`--concurrency=1` dedicated GPU queue)."""

from __future__ import annotations

import os
from typing import Any

from celery import Celery

from backend.api.cache import make_job_store
from backend.config import get_settings
from backend.worker.tasks import execute_job_with_store

# Avoid OpenMP/BLAS oversubscription across tblite/ASE worker subprocesses
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

settings = get_settings()

celery_app = Celery(
    "bondbreak",
    broker=os.getenv("REDIS_URL", settings.redis_url),
    backend=os.getenv("REDIS_URL", settings.redis_url),
)

celery_app.conf.update(
    task_default_queue="gpu",
    task_routes={"bondbreak.run_simulation": {"queue": "gpu"}},
    worker_concurrency=1,             # Strictly 1 simulation per GPU worker
    worker_prefetch_multiplier=1,     # Prevent GPU queue starvation / unfair hoarding
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
)


@celery_app.task(name="bondbreak.run_simulation", bind=True)
def run_simulation_celery_task(
    self,
    job_id: str,
    step_dict: dict[str, Any],
    reaction_name: str,
    cache_key: str,
) -> dict[str, Any]:
    """Execute a BondBreak v6.1 transition state simulation on a dedicated GPU Celery worker."""
    cfg = get_settings()
    store = make_job_store(cfg)
    return execute_job_with_store(
        store,
        job_id,
        step_dict,
        reaction_name=reaction_name,
        cache_key=cache_key,
        settings=cfg,
    )


def dispatch_celery_job(
    job_id: str,
    step_dict: dict[str, Any],
    reaction_name: str,
    cache_key: str,
) -> str:
    """Enqueue job onto the Celery `gpu` queue and return Celery task ID."""
    async_res = run_simulation_celery_task.apply_async(
        args=[job_id, step_dict, reaction_name, cache_key],
        queue="gpu",
    )
    return str(async_res.id)
