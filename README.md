# BondBreak

> **Disclaimer:** This is a **fun side project** and it is **100% vibecoded**. Built out of curiosity to explore computational chemistry and weird web design — don't treat its barriers as publication-grade DFT.

An async, MLIP-powered 3D chemical reaction **Transition State (TS)** and **Intrinsic Reaction Coordinate (IRC)** studio that runs in your browser, wrapped in a scroll-driven woven tapestry of *The Death of Socrates*.

**Live app:** https://shreyasbestha--bondbreak-v6-fastapi-app.us-east.modal.run

---

## Pages

| Route | What it does |
|---|---|
| `/` | Scroll-driven landing page weaving *The Death of Socrates* alongside the pipeline and live benchmarks |
| `/studio` | Interactive 3Dmol.js reaction studio with SMILES / natural-language input, solvent compare, recent runs, AI Chemist drawer, and exports (`.mp4`/`.webm`, `.gif`, `.csv`, `.xyz`, shareable `/r/{key}` links) |
| `/benchmarks` | Bundled core benchmark summary (`clean_pass`, `ambiguous_edge`, `quarantine_fail`) and curated reaction dataset |
| `/audit` | Zero-GPU `.xyz` trajectory auditor with bond-change sensitivity (`1.8 / 2.0 / 2.2 Å`), energy sanity, zig-zag detection, and coupled-mode checks |
| `/tapestry` | Standalone full-screen woven tapestry experience |

---

## Under the Hood

- **Mechanism decomposition:** Groq (`llama-3.3-70b-versatile`) with Pydantic v2 structured output splits multi-step reactions into single-TS elementary steps.
- **RDKit gatekeeper (`< 50 ms`, zero GPU):** Checks sanitization, atom/charge conservation, electron parity, `≤ 60` atoms, `≤ 30` heavy atoms, `≤ 4` changed bonds/step, and supported elements.
- **Atom mapping & 3D assembly:** `RXNMapper` → `RDKit MCS/AAM` cascade (no element-sort hacks), offline **ETKDGv3 + MMFF94**, fragment-first optimization with restraints to avoid barrierless collapse, Kabsch alignment, and Hungarian equivalent-atom permutation alignment.
- **Hybrid TS search & refinement:** Fast Lane adapter (`React-OT`/`TS-DFM`) with automatic fallback to Geodesic Interpolation → CI-NEB/GSM, refined with **Sella** (`order=1`) and verified for a single imaginary frequency (`|ν| > 50 cm⁻¹`) projected onto the reacting bonds.
- **IRC, diagnostics & solvation:** Bidirectional downhill IRC with endpoint graph matching, `irc_diagnostics.py` sanity gates (flags `no_bond_change`, `unphysical_energy`, `reference_mismatch`, zig-zag oscillations, and mismatch reasons), and `xTB-ALPB` Δ-solvation for ionic/charge-separating reactions.
- **Bond tracking:** Dual-threshold **Alvarez (2008)** covalent radii (`< 1.15·R` solid, `1.15·R–1.40·R` dashed forming/breaking) so bonds transition smoothly at the TS.
- **Async execution:** Canonical SHA-256 caching (`200` hit / `202` queued), Redis Streams **SSE** with `Last-Event-ID` resume + polling fallback, selectable via `WORKER_BACKEND=modal|celery|local`.
- **Tapestry visuals:** Pre-compiled Bayeux-style coarse flax linen, matte dyed tapestry pigments, raised dark outlines, and reveal control map rendered in real time with WebGL (`scripts/compile_bayeux_tapestry.py`).

---

## Project Layout

```text
├── backend/
│   ├── config.py
│   ├── api/
│   │   ├── main.py              # FastAPI app, routes, /api/simulate, /api/audit-xyz, SSE stream
│   │   ├── schemas.py           # Pydantic v2 models
│   │   └── cache.py             # Canonical SHA-256 cache + Redis Streams JobStore
│   ├── chem/                    # llm_gateway, gatekeeper, mapping_3d, calculators, ts_router,
│   │                            # ts_refine_irc, irc_diagnostics, bond_tracker, conformers,
│   │                            # refinement, stepwise, thermochemistry
│   └── worker/                  # tasks, modal_worker, celery_worker
├── benchmarks/                  # Curated reactions, runner, latest_core_report.json
├── frontend/                    # landing.html, index.html (/studio), benchmarks.html, audit.html,
│                                # tapestry_demo.html, site.css, styles.css, app.js, assets/
├── scripts/                     # Offline tapestry texture compilers
├── tests/                       # Pytest suite (gatekeeper, pipeline, diagnostics, API/SSE, etc.)
├── docker-compose.yml
├── Dockerfile
├── modal_app.py
├── pyproject.toml
└── .env.example
```

---

## Running Locally

### Local Dry-Run (No GPU or Redis needed)
```bash
cp .env.example .env
USE_FAKEREDIS=true MLIP_BACKEND=mock WORKER_BACKEND=local \
  .venv/bin/uvicorn backend.api.main:app --reload --port 8000
```
Open `http://localhost:8000`.

### Docker Compose (Redis + Postgres + API + Celery GPU Worker)
```bash
cp .env.example .env
docker compose up --build
```

### Modal Deployment
```bash
modal deploy modal_app.py
```

### Tests
```bash
.venv/bin/pytest -v
```

---

## Credits & Contact

- **Built by:** Shreyas (completely vibecoded for fun!)
- **Instagram:** [@shrryaas](https://www.instagram.com/shrryaas/)
- **Email:** shreyasbestha@gmail.com
- **Artwork:** *The Death of Socrates*, Jacques-Louis David (1787) — The Metropolitan Museum of Art, Open Access (CC0 #436105)
