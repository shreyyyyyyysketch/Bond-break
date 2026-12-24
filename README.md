# BondBreak v6.1

Production-grade, async, MLIP-powered 3D chemical reaction **Transition State (TS)** and **Intrinsic Reaction Coordinate (IRC)** simulation platform — upgraded from v5.0 to enforce strict computational chemistry and distributed systems invariants.

## Key Upgrades (v5.0 → v6.1)

| Subsystem | v5.0 | v6.1 |
|---|---|---|
| Mechanism Parsing | Single-step prompt | Groq (`llama-3.3-70b-versatile`) Pydantic v2 **multi-step decomposition** (`elementary_steps`, 1 TS/step) |
| Validation | Minimal | Zero-GPU RDKit Gatekeeper (<50ms): sanitization, atom/charge conservation, electron parity, ≤4 bonds changed, ≤60 atoms, ≤30 heavy atoms, MLIP element whitelist |
| Atom Mapping & 3D | `aam_element_sort` + PubChem | `RXNMapper` → topological/H-preserving `RDKit MCS/AAM` (zero element sorting), deterministic offline **ETKDGv3 + MMFF94**, bimolecular ~3.2 Å docking, proper **Kabsch SVD** alignment |
| TS Search & Refine | Direct BFGS / raw NEB | Hybrid router: **Fast Lane** (`React-OT`/`TS-DFM` adapter, neutral C/H/N/O unimolecular) → automatic **Fallback Lane** (Geodesic Interpolation → CI-NEB); **Sella** `order=1` saddle-point refinement + **Hessian 1-imaginary frequency** check (`\|ν\| > 50 cm⁻¹`) |
| IRC & Endpoints | Unverified path | Bidirectional downhill IRC along verified imaginary mode + endpoint molecular graph verification (`R ↔ P`) |
| Solvation Routing | Fixed | Neutral: gas-phase MLIP + single-point xTB-ALPB; Ionic/charge-separating: `DeltaSolvationCalculator` (`F_tot = F_MLIP_gas + (F_xTB_ALPB - F_xTB_gas)`) with ALPB-xTB fallback |
| Bond Tracking | Single cutoff | Dual-threshold **Alvarez (2008)** covalent radii: solid `< 1.15·R`, dashed/translucent partial `1.15·R – 1.40·R` |
| API & Workers | Blocking `/simulate` | Canonical SHA-256 cache (`200 OK` hit / `202 Accepted` miss), Redis Streams **SSE** w/ `Last-Event-ID` resume + polling fallback, `WORKER_BACKEND=modal\|celery\|local` |
| Frontend | Fake `setTimeout` bar | Real SSE + GPU waiting room (`"Position #X in GPU queue..."`), multi-step selector, dashed partial bonds, mobile **30 FPS** cap, client-side **`.mp4`/`.webm`**, **`.gif`**, **`.csv`**, **`.xyz`** exports |

## Directory Structure

```text
├── backend/
│   ├── config.py
│   ├── api/
│   │   ├── main.py                # FastAPI app, /api/simulate, /api/decompose, /api/jobs/{id}, SSE stream
│   │   ├── schemas.py             # Strict Pydantic v2 models
│   │   └── cache.py               # Canonical SHA-256 key builder + Redis Streams JobStore
│   ├── chem/
│   │   ├── llm_gateway.py         # Groq Llama-3.3-70B parser & multi-step decomposer
│   │   ├── gatekeeper.py          # RDKit stoichiometry, charge, parity, atom/element limits
│   │   ├── mapping_3d.py          # RXNMapper -> RDKit MCS/AAM, ETKDGv3+MMFF94, docking, Kabsch
│   │   ├── calculators.py         # MACE-OMol25 / AIMNet2 / xTB-ALPB / DeltaSolvationCalculator
│   │   ├── ts_router.py           # Hybrid Fast Lane + Fallback (Geodesic + CI-NEB)
│   │   ├── ts_refine_irc.py       # Sella order=1, Hessian 1-imag check, bidirectional IRC, endpoints
│   │   └── bond_tracker.py        # Alvarez dual-threshold bonds + cubic spline smoothing
│   └── worker/
│       ├── tasks.py               # Pipeline orchestrator emitting Redis/SSE events
│       ├── modal_worker.py        # Modal GPU worker (.spawn() + max_containers)
│       └── celery_worker.py       # Celery GPU worker (--concurrency=1, gpu queue)
├── frontend/                      # 3Dmol.js UI, SSE + fallback, mobile cap, client-side exports
├── tests/
│   ├── test_gatekeeper.py
│   ├── test_chem_pipeline.py
│   └── test_api_sse.py
├── docker-compose.yml
├── Dockerfile
├── modal_app.py
├── pyproject.toml
└── .env.example
```

## Quick Start

### Local Dev / Dry-Run (No GPU or Redis required)
```bash
cp .env.example .env
# Set USE_FAKEREDIS=true and MLIP_BACKEND=mock for local CPU testing
USE_FAKEREDIS=true MLIP_BACKEND=mock WORKER_BACKEND=local \
  .venv/bin/uvicorn backend.api.main:app --reload --port 8000
```
Open `http://localhost:8000`.

### Docker Compose (Redis + Postgres + API + Celery GPU Worker `--concurrency=1`)
```bash
cp .env.example .env
docker compose up --build
```

### Modal Serverless GPU
```bash
modal deploy modal_app.py
```

## Running Tests
```bash
.venv/bin/pytest -v
```
All 28 tests verify the Gatekeeper, canonical hashing, multi-step Aldol decomposition, RXNMapper/MCS atom mapping (zero `aam_element_sort`), bimolecular docking, Kabsch alignment, `DeltaSolvationCalculator` gradients, Sella `order=1` + Hessian 1-imaginary frequency checks, bidirectional IRC endpoint verification, Alvarez dual-threshold partial bonds, Fast Lane fallback, async `202` queue, SSE `Last-Event-ID` replay, polling fallback, and `200` canonical cache hits.
