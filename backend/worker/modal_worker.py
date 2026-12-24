"""Modal GPU worker adapter using `.spawn()` + `max_containers` concurrency guard."""

from __future__ import annotations

import logging
from typing import Any

from backend.config import get_settings

logger = logging.getLogger(__name__)

APP_NAME = "bondbreak-v6"
MAX_CONTAINERS = 4


def dispatch_modal_job(
    job_id: str,
    step_dict: dict[str, Any],
    reaction_name: str,
    cache_key: str,
) -> str:
    """Spawn a Modal GPU container job via `.spawn()` without blocking the FastAPI request."""
    import modal  # type: ignore

    cfg = get_settings()
    fn = modal.Function.from_name(cfg.modal_app_name, "run_simulation_gpu")
    call = fn.spawn(job_id, step_dict, reaction_name, cache_key)
    return str(getattr(call, "object_id", job_id))
