"""Async FastAPI queue, canonical cache hit, Gatekeeper HTTP 400, SSE replay (Last-Event-ID), and polling fallback tests."""

from __future__ import annotations

import json

import fakeredis
from fastapi.testclient import TestClient

from backend.api.cache import JobStore
from backend.api.main import create_app
from backend.config import Settings
from backend.worker.tasks import execute_job_with_store


def _make_test_app():
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    store = JobStore(redis_client)
    cfg = Settings(
        worker_backend="local",
        mlip_backend="mock",
        generative_ts_model="disabled",
        groq_api_key="",
        use_fakeredis=True,
    )

    def sync_dispatcher(*, worker_backend, store, job_id, step_dict, reaction_name, cache_key, settings):
        # Run synchronously inside test dispatcher so queue/SSE/cache assertions are deterministic
        execute_job_with_store(
            store,
            job_id,
            step_dict,
            reaction_name=reaction_name,
            cache_key=cache_key,
            settings=settings,
        )

    app = create_app(settings=cfg, job_store=store, dispatcher=sync_dispatcher)
    return app, store


def test_health_endpoint():
    app, _ = _make_test_app()
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["version"] == "7.0.0-p3"
    assert body["worker_backend"] == "local"


def test_decompose_aldol_returns_multistep():
    app, _ = _make_test_app()
    client = TestClient(app)
    r = client.post("/api/decompose", json={"reaction": "aldol condensation"})
    assert r.status_code == 200
    plan = r.json()
    assert plan["is_multistep"] is True
    assert len(plan["elementary_steps"]) >= 4


def test_simulate_gatekeeper_rejects_invalid_with_400():
    app, _ = _make_test_app()
    client = TestClient(app)

    # Atom non-conservation
    r = client.post(
        "/api/simulate",
        json={"reactant_smiles": "CBr.[OH-]", "product_smiles": "CO", "total_charge": -1, "spin_multiplicity": 1},
    )
    assert r.status_code == 400
    assert r.json()["error_code"] == "ATOM_CONSERVATION_VIOLATION"

    # > 4 bonds changed
    r2 = client.post(
        "/api/simulate",
        json={"reactant_smiles": "C.O=O.O=O", "product_smiles": "O=C=O.O.O", "total_charge": 0, "spin_multiplicity": 1},
    )
    assert r2.status_code == 400
    assert r2.json()["error_code"] == "TOO_MANY_BONDS_CHANGED"


def test_async_202_sse_replay_polling_and_200_canonical_cache_hit():
    app, store = _make_test_app()
    client = TestClient(app)

    # 1. First request -> cache miss -> 202 Accepted
    r1 = client.post(
        "/api/simulate",
        json={
            "reaction": "SN2 methyl bromide",
            "reactant_smiles": "CBr.[OH-]",
            "product_smiles": "CO.[Br-]",
            "total_charge": -1,
            "spin_multiplicity": 1,
            "solvent": "water",
            "is_ionic": True,
        },
    )
    assert r1.status_code == 202
    accepted = r1.json()
    assert accepted["cache_hit"] is False
    assert accepted["queue_position"] == 1
    job_id = accepted["job_id"]
    cache_key = accepted["cache_key"]

    # 2. Polling fallback returns completed job with full trajectory + Phase 2/3 metadata
    poll = client.get(f"/api/jobs/{job_id}")
    assert poll.status_code == 200
    job = poll.json()
    assert job["status"] == "completed"
    assert job["pct"] == 100
    assert len(job["logs"]) >= 5
    res = job["result"]
    assert res["pipeline_version"] == "7.0.0-p3"
    assert res["frequency_report"]["verified_ts"] is True
    assert res["endpoint_check"]["verified"] is True
    assert res["share_url"] == f"/r/{cache_key}"
    assert res["confidence_tier"] == "draft"
    assert res["thermo"] is not None
    assert "delta_g_ddagger_kcal" in res["thermo"]
    assert "half_life_label" in res["thermo"]
    assert res["refinement"] is not None
    assert res["refinement"]["refined"] is False
    assert "estimated_mae_kcal" in res["refinement"]
    assert "selectivity" in res
    assert "stepwise_suggestion" in res

    # 3. Full SSE stream replay
    sse_full = client.get(f"/api/jobs/{job_id}/stream?once=true")
    assert sse_full.status_code == 200
    assert "text/event-stream" in sse_full.headers["content-type"]
    ids = [line.split("id:", 1)[1].strip() for line in sse_full.text.splitlines() if line.startswith("id:")]
    assert len(ids) >= 5

    # 4. SSE Last-Event-ID resume skips already-seen events!
    mid_cursor = ids[2]
    sse_resume = client.get(f"/api/jobs/{job_id}/stream?once=true", headers={"Last-Event-ID": mid_cursor})
    assert sse_resume.status_code == 200
    resumed_ids = [
        line.split("id:", 1)[1].strip() for line in sse_resume.text.splitlines() if line.startswith("id:")
    ]
    assert ids[0] not in resumed_ids
    assert mid_cursor not in resumed_ids or resumed_ids[-1] == ids[-1]

    # 5. Reordered reactant/product SMILES -> instant HTTP 200 OK Canonical Cache Hit!
    r2 = client.post(
        "/api/simulate",
        json={
            "reactant_smiles": "[OH-].BrC",
            "product_smiles": "[Br-].OC",
            "total_charge": -1,
            "spin_multiplicity": 1,
            "solvent": "WATER",
            "is_ionic": True,
        },
    )
    assert r2.status_code == 200
    cached = r2.json()
    assert cached["cache_hit"] is True
    assert cached["cache_key"] == cache_key
    assert cached["share_url"] == f"/r/{cache_key}"
    assert cached["frame_count"] == res["frame_count"]

    # 6. Permanent shareable reaction API lookup (200 hit + 404 miss)
    rxn_hit = client.get(f"/api/reactions/{cache_key}")
    assert rxn_hit.status_code == 200
    hit_body = rxn_hit.json()
    assert hit_body["cache_hit"] is True
    assert hit_body["cache_key"] == cache_key
    assert hit_body["share_url"] == f"/r/{cache_key}"
    assert hit_body["thermo"] is not None
    assert hit_body["refinement"] is not None
    assert hit_body["confidence_tier"] == "draft"
    assert "selectivity" in hit_body
    assert "stepwise_suggestion" in hit_body

    rxn_miss = client.get("/api/reactions/00000000000000000000000000000000")
    assert rxn_miss.status_code == 404

    # 6b. Lightweight provenance card endpoint (200 hit + 404 miss)
    card_hit = client.get(f"/api/reactions/{cache_key}/card")
    assert card_hit.status_code == 200
    card = card_hit.json()
    for field in (
        "cache_key",
        "reaction_name",
        "reaction_label",
        "solvent",
        "barrier_kcal",
        "delta_g_ddagger_kcal",
        "half_life_label",
        "confidence_tier",
        "estimated_mae_kcal",
        "method",
        "is_barrierless",
        "share_url",
    ):
        assert field in card
    assert card["cache_key"] == cache_key
    assert card["share_url"] == f"/r/{cache_key}"
    assert card["confidence_tier"] == "draft"
    assert card["is_barrierless"] is False

    card_miss = client.get("/api/reactions/00000000000000000000000000000000/card")
    assert card_miss.status_code == 404

    # 7. Permanent shareable HTML route serves frontend SPA
    html_res = client.get(f"/r/{cache_key}")
    assert html_res.status_code == 200
    assert "text/html" in html_res.headers["content-type"]


def test_benchmark_summary_endpoint():
    app, _ = _make_test_app()
    client = TestClient(app)
    r = client.get("/api/benchmark/summary")
    assert r.status_code == 200
    body = r.json()
    for key in ("total", "core_count", "subsets", "reactions"):
        assert key in body
    assert isinstance(body["reactions"], list)
    assert body["total"] == len(body["reactions"])
    if body["total"] > 0:
        assert body["subsets"]["core"] == body["core_count"]
        assert body["subsets"]["full"] == body["total"] - body["core_count"]


def test_chat_endpoint_offline_fallback():
    app, _ = _make_test_app()
    client = TestClient(app)
    r = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Why is water important for SN2?"}], "context": "SN2"},
    )
    assert r.status_code == 200
    assert r.json()["source"] == "builtin_fallback"
    assert len(r.json()["reply"]) > 10


def test_solvent_and_card_metadata_propagation():
    app, _ = _make_test_app()
    client = TestClient(app)

    cases = [
        {
            "name": "Oxirane gas",
            "payload": {
                "reaction": "Oxirane isomerization gas",
                "reactant_smiles": "C1CO1",
                "product_smiles": "CC=O",
                "total_charge": 0,
                "spin_multiplicity": 1,
                "solvent": "gas",
                "is_ionic": False,
            },
            "expected_solvent": "gas",
            "expected_mode": "gas_only",
        },
        {
            "name": "SN2 water",
            "payload": {
                "reaction": "SN2 bromomethane water",
                "reactant_smiles": "CBr.[OH-]",
                "product_smiles": "CO.[Br-]",
                "total_charge": -1,
                "spin_multiplicity": 1,
                "solvent": "water",
                "is_ionic": True,
            },
            "expected_solvent": "water",
            "expected_mode": "delta_solvation",
        },
    ]

    for case in cases:
        r = client.post("/api/simulate", json=case["payload"])
        assert r.status_code == 202, case["name"]
        accepted = r.json()
        job_id = accepted["job_id"]
        cache_key = accepted["cache_key"]

        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        res = poll.json()["result"]
        assert res["solvent"] == case["expected_solvent"]
        assert res["solvation_mode"] == case["expected_mode"]
        assert res["energy_reference"] is not None
        assert res["energy_reference"]["solvent"] == case["expected_solvent"]
        assert res["energy_reference"]["solvation_mode"] == case["expected_mode"]
        assert res["energy_reference"]["reference_mismatch"] is False
        assert res["irc_sanity"] is not None
        assert res["irc_smoothness"] is not None
        assert res["validation_tier"] in ("clean_pass", "ambiguous_edge", "quarantine_fail")
        assert "mismatch_reason" in res["endpoint_check"]
        assert res["parsed"]["solvent"] == case["expected_solvent"]
        assert res["parsed"]["solvation_mode"] == case["expected_mode"]
        assert res["parsed"]["validation_tier"] == res["validation_tier"]

        card_res = client.get(f"/api/reactions/{cache_key}/card")
        assert card_res.status_code == 200
        card = card_res.json()
        assert card["solvent"] == case["expected_solvent"]
        assert card["solvation_mode"] == case["expected_mode"]
        assert card["validation_tier"] == res["validation_tier"]
        assert card["mismatch_reason"] == res["endpoint_check"]["mismatch_reason"]
        assert card["no_bond_change"] == res["irc_sanity"]["no_bond_change"]
        assert card["unphysical_energy"] == res["energy_reference"]["unphysical_energy"]
        assert card["reference_mismatch"] == res["energy_reference"]["reference_mismatch"]


def test_website_pages_and_no_version_badge():
    app, _ = _make_test_app()
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "heroStudioBtn" in r_home.text
    assert "socrates_bayeux_v5.webp" in r_home.text
    assert "https://www.instagram.com/shrryaas/" in r_home.text
    assert "shreyasbestha@gmail.com" in r_home.text
    assert "v6.1" not in r_home.text

    r_studio = client.get("/studio")
    assert r_studio.status_code == 200
    assert "compareSolventSelect" in r_studio.text
    assert "recentMenuBtn" in r_studio.text
    assert "v6.1" not in r_studio.text

    r_bench = client.get("/benchmarks")
    assert r_bench.status_code == 200
    assert "coreBody" in r_bench.text
    assert "shreyasbestha@gmail.com" in r_bench.text

    r_audit = client.get("/audit")
    assert r_audit.status_code == 200
    assert "xyzText" in r_audit.text
    assert "https://www.instagram.com/shrryaas/" in r_audit.text

    r_sum = client.get("/api/benchmark/summary")
    assert r_sum.status_code == 200
    assert "latest_core_report" in r_sum.json()


def test_audit_xyz_endpoint_ring_and_trap():
    app, _ = _make_test_app()
    client = TestClient(app)

    # C3H6 -78.669 kcal/mol no-bond-break zig-zag trap -> quarantine_fail
    trap_lines = []
    for k, e in enumerate([0.0, -18.0, -42.0, -64.0, -78.669]):
        zig = (1 if k % 2 == 0 else -1) * 0.28
        cc = 1.47 + (k % 2) * 0.02
        trap_lines.extend([
            "9",
            f"E={e:.3f} kcal/mol",
            "C 0.0 0.0 0.0",
            f"C {cc:.4f} 0.0 0.0",
            f"C {cc * 0.5:.4f} 1.26 0.0",
            f"H -0.55 -0.50 {0.75 + zig:.4f}",
            f"H -0.55 -0.50 {-0.75 - zig:.4f}",
            f"H {cc + 0.55:.4f} -0.50 {0.75 - zig:.4f}",
            f"H {cc + 0.55:.4f} -0.50 {-0.75 + zig:.4f}",
            f"H {cc * 0.5:.4f} 1.92 {0.78 + zig:.4f}",
            f"H {cc * 0.5:.4f} 1.92 {-0.78 - zig:.4f}",
        ])
    res_trap = client.post("/api/audit-xyz", json={"xyz_text": "\n".join(trap_lines), "solvent": "gas"})
    assert res_trap.status_code == 200
    body = res_trap.json()
    assert body["validation_tier"] == "quarantine_fail"
    assert body["irc_sanity"]["no_bond_change"] is True
    assert body["energy_reference"]["unphysical_energy"] is True
    assert body["irc_smoothness"]["zigzag_frame_count"] > 0

    # Invalid single-frame xyz -> 400
    res_bad = client.post("/api/audit-xyz", json={"xyz_text": "1\nE=0\nH 0 0 0"})
    assert res_bad.status_code == 400


def test_shared_reaction_og_meta_tags():
    app, _ = _make_test_app()
    client = TestClient(app)
    r = client.post(
        "/api/simulate",
        json={
            "reaction": "SN2 Finkelstein",
            "reactant_smiles": "CBr.[Cl-]",
            "product_smiles": "CCl.[Br-]",
            "total_charge": -1,
            "spin_multiplicity": 1,
            "solvent": "acetonitrile",
            "is_ionic": True,
        },
    )
    assert r.status_code in (200, 202)
    ck = r.json()["cache_key"]
    page = client.get(f"/r/{ck}")
    assert page.status_code == 200
    assert 'property="og:title"' in page.text
    assert 'property="og:description"' in page.text
    assert "SN2 Finkelstein" in page.text
