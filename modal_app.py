"""Modal deployment entrypoint for BondBreak v6.1.

Exposes:
- `fastapi_app`: Lightweight CPU ASGI app serving BOTH the FastAPI API and the
  upgraded 3Dmol.js frontend at `/` (same-origin, zero CORS issues).
- `run_simulation_gpu`: GPU container worker with `max_containers` guard,
  MACE-OMol25, GFN2-xTB/ALPB (`tblite`), Geodesic Interpolation, and Sella.

Deploy with:
    modal deploy modal_app.py
"""

from __future__ import annotations

import os
from typing import Any

APP_NAME = os.getenv("MODAL_APP_NAME", "bondbreak-v6")
GPU_TYPE: str | None = os.getenv("MODAL_GPU_TYPE", "").strip() or None
MAX_CONTAINERS = int(os.getenv("MODAL_MAX_CONTAINERS", "4"))

try:
    import modal  # type: ignore
except ImportError:
    modal = None

if modal is not None:
    # Slim CPU image for fast cold starts on API, Gatekeeper, SSE, and UI serving
    api_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libxrender1", "libxext6")
        .pip_install(
            "fastapi>=0.115.0",
            "uvicorn>=0.30.0",
            "pydantic>=2.7.0",
            "pydantic-settings>=2.3.0",
            "httpx>=0.27.0",
            "groq>=0.11.0",
            "rdkit>=2024.3.1",
            "ase>=3.23.0",
            "numpy>=1.26.0",
            "scipy>=1.13.0",
            "redis>=5.0.0",
            "sse-starlette>=2.1.0",
        )
        .add_local_python_source("backend")
        .add_local_dir("frontend", remote_path="/root/frontend")
        .add_local_dir("benchmarks", remote_path="/root/benchmarks")
    )

    # Full GPU worker image with MLIP + real xTB-ALPB (`tblite`) + Sella + Geodesic
    gpu_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libxrender1", "libxext6", "build-essential")
        .pip_install(
            "fastapi>=0.115.0",
            "pydantic>=2.7.0",
            "pydantic-settings>=2.3.0",
            "httpx>=0.27.0",
            "groq>=0.11.0",
            "rdkit>=2024.3.1",
            "ase>=3.23.0",
            "numpy>=1.26.0",
            "scipy>=1.13.0",
            "sella>=2.3.4",
            "redis>=5.0.0",
            "tblite>=0.8.0",
            "geodesic-interpolate>=0.1.0",
            "torch>=2.3.0",
            "mace-torch>=0.3.6",
        )
        .add_local_python_source("backend")
    )

    app = modal.App(APP_NAME)

    @app.function(
        image=gpu_image,
        gpu=GPU_TYPE,
        timeout=900,
        max_containers=MAX_CONTAINERS,
        env={
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        secrets=[modal.Secret.from_name("bondbreak-secrets")],
    )
    def run_simulation_gpu(
        job_id: str,
        step_dict: dict[str, Any],
        reaction_name: str,
        cache_key: str,
    ) -> dict[str, Any]:
        from backend.api.cache import make_job_store
        from backend.config import get_settings
        from backend.worker.tasks import execute_job_with_store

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

    @app.function(
        image=api_image,
        timeout=120,
        env={
            "BONDBREAK_FRONTEND_DIR": "/root/frontend",
            "BONDBREAK_BENCHMARKS_DIR": "/root/benchmarks",
        },
        secrets=[modal.Secret.from_name("bondbreak-secrets")],
    )
    @modal.asgi_app()
    def fastapi_app():
        from backend.api.main import app as api_app

        return api_app
else:
    app = None
    run_simulation_gpu = None
    fastapi_app = None
