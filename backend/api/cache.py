"""Canonical SHA-256 caching, job state persistence, and Redis Stream event bus."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from rdkit import Chem

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Constants
CACHE_PREFIX = "bondbreak:cache:"
JOB_HASH_PREFIX = "bondbreak:job:"
JOB_STREAM_PREFIX = "bondbreak:stream:"
JOB_LOGS_PREFIX = "bondbreak:logs:"
QUEUE_KEY = "bondbreak:gpu_queue"


def canonicalize_smiles_component(smiles: str) -> str:
    """Canonicalize a dot-separated SMILES string with lexicographically sorted fragments.

    Ensures 'O=C + C' and 'C + O=C' produce identical canonical keys.
    """
    raw_parts = [p.strip() for p in smiles.replace(" ", "").split(".") if p.strip()]
    canonical_parts: list[str] = []
    for part in raw_parts:
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            raise ValueError(f"Invalid SMILES component for canonicalization: {part!r}")
        # Clear atom-map numbers so equivalent mapped/unmapped reactions share cache entries.
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.SanitizeMol(mol)
        canonical_parts.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    canonical_parts.sort()
    return ".".join(canonical_parts)


def build_canonical_cache_key(
    reactant_smiles: str,
    product_smiles: str,
    total_charge: int,
    spin_multiplicity: int,
    solvent: str,
    pipeline_version: str | None = None,
) -> tuple[str, str]:
    """Compute canonical SHA-256 cache key and its pre-image string.

    Invariant format:
        sha256(f"{sorted_canonical_reactants}>>{sorted_canonical_products}|{charge}|{mult}|{solvent}|{pipeline_version}")
    """
    version = pipeline_version or get_settings().pipeline_version
    norm_r = canonicalize_smiles_component(reactant_smiles)
    norm_p = canonicalize_smiles_component(product_smiles)
    norm_solvent = (solvent or "gas").strip().lower()
    preimage = f"{norm_r}>>{norm_p}|{int(total_charge)}|{int(spin_multiplicity)}|{norm_solvent}|{version}"
    digest = hashlib.sha256(preimage.encode("utf-8")).hexdigest()
    return digest, preimage


def create_redis_client(settings: Settings | None = None):
    """Create a sync Redis client, falling back to FakeRedis if explicitly enabled."""
    cfg = settings or get_settings()
    if cfg.use_fakeredis:
        import fakeredis

        return fakeredis.FakeRedis(decode_responses=True)

    import redis

    client = redis.from_url(cfg.redis_url, decode_responses=True, socket_connect_timeout=2)
    return client


class JobStore:
    """Unified Redis (+ optional Postgres durable cache hook) repository for jobs, SSE streams, and cache."""

    def __init__(self, redis_client: Any, cache_ttl_seconds: int = 604800, database_url: str = ""):
        self.redis = redis_client
        self.cache_ttl = cache_ttl_seconds
        self.database_url = database_url

    # ── Canonical Result Cache ────────────────────────────────────────────────

    def get_cached_result(self, cache_key: str) -> dict[str, Any] | None:
        raw = self.redis.get(f"{CACHE_PREFIX}{cache_key}")
        if raw:
            data = json.loads(raw)
            data["cache_hit"] = True
            return data
        return None

    def set_cached_result(self, cache_key: str, result: dict[str, Any]) -> None:
        payload = dict(result)
        payload["cache_hit"] = False
        self.redis.set(f"{CACHE_PREFIX}{cache_key}", json.dumps(payload), ex=self.cache_ttl)

    # ── Queue Position Tracking ───────────────────────────────────────────────

    def enqueue_job(self, job_id: str) -> int:
        """Append job to the GPU queue list and return its 1-based queue position."""
        # Avoid duplicates
        existing = self.redis.lrange(QUEUE_KEY, 0, -1)
        if job_id in existing:
            return existing.index(job_id) + 1
        length = self.redis.rpush(QUEUE_KEY, job_id)
        return int(length)

    def get_queue_position(self, job_id: str) -> int:
        """Return 1-based queue position if waiting, or 0 if dequeued/finished."""
        items = self.redis.lrange(QUEUE_KEY, 0, -1)
        try:
            return items.index(job_id) + 1
        except ValueError:
            return 0

    def dequeue_job(self, job_id: str) -> None:
        self.redis.lrem(QUEUE_KEY, 0, job_id)

    def queue_length(self) -> int:
        return int(self.redis.llen(QUEUE_KEY))

    # ── Job State & SSE Stream ────────────────────────────────────────────────

    def create_job(
        self,
        *,
        cache_key: str,
        worker_backend: str,
        plan: dict[str, Any] | None = None,
        step: dict[str, Any] | None = None,
        job_id: str | None = None,
    ) -> tuple[str, int, str]:
        jid = job_id or uuid.uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        queue_pos = self.enqueue_job(jid)
        mapping = {
            "job_id": jid,
            "status": "queued",
            "stage": "queued",
            "pct": "0",
            "message": f"Position #{queue_pos} in GPU queue...",
            "queue_position": str(queue_pos),
            "cache_key": cache_key,
            "worker_backend": worker_backend,
            "created_at": now,
            "updated_at": now,
            "error": "",
            "error_code": "",
            "result_json": "",
            "plan_json": json.dumps(plan) if plan is not None else "",
            "step_json": json.dumps(step) if step is not None else "",
        }
        self.redis.hset(f"{JOB_HASH_PREFIX}{jid}", mapping=mapping)
        self.redis.expire(f"{JOB_HASH_PREFIX}{jid}", self.cache_ttl)
        event_id = self.append_event(
            jid,
            stage="queued",
            pct=0,
            status="queued",
            message=f"Position #{queue_pos} in GPU queue...",
            queue_position=queue_pos,
        )
        return jid, queue_pos, event_id

    def append_event(
        self,
        job_id: str,
        *,
        stage: str,
        pct: int,
        status: str,
        message: str,
        queue_position: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        """Persist event to Redis Stream (for SSE Last-Event-ID replay) and update job hash."""
        now = datetime.now(timezone.utc).isoformat()
        qpos = self.get_queue_position(job_id) if queue_position is None else queue_position
        pct_clamped = max(0, min(100, int(pct)))
        stream_fields = {
            "job_id": job_id,
            "stage": stage,
            "pct": str(pct_clamped),
            "status": status,
            "message": message,
            "queue_position": str(qpos),
            "timestamp": now,
            "extra_json": json.dumps(extra or {}),
        }
        event_id = self.redis.xadd(
            f"{JOB_STREAM_PREFIX}{job_id}",
            stream_fields,
            maxlen=500,
            approximate=True,
        )
        self.redis.expire(f"{JOB_STREAM_PREFIX}{job_id}", self.cache_ttl)

        log_line = f"[{now[11:19]}] [{stage}] ({pct_clamped}%) {message}"
        self.redis.rpush(f"{JOB_LOGS_PREFIX}{job_id}", log_line)
        self.redis.ltrim(f"{JOB_LOGS_PREFIX}{job_id}", -200, -1)
        self.redis.expire(f"{JOB_LOGS_PREFIX}{job_id}", self.cache_ttl)

        self.redis.hset(
            f"{JOB_HASH_PREFIX}{job_id}",
            mapping={
                "status": status,
                "stage": stage,
                "pct": str(pct_clamped),
                "message": message,
                "queue_position": str(qpos),
                "updated_at": now,
                "last_event_id": event_id,
            },
        )
        return event_id

    def complete_job(self, job_id: str, result: dict[str, Any], cache_key: str | None = None) -> str:
        self.dequeue_job(job_id)
        now = datetime.now(timezone.utc).isoformat()
        self.redis.hset(
            f"{JOB_HASH_PREFIX}{job_id}",
            mapping={
                "status": "completed",
                "stage": "done",
                "pct": "100",
                "message": "Simulation complete!",
                "queue_position": "0",
                "updated_at": now,
                "result_json": json.dumps(result),
            },
        )
        if cache_key:
            self.set_cached_result(cache_key, result)
        return self.append_event(
            job_id,
            stage="done",
            pct=100,
            status="completed",
            message="Simulation complete!",
            queue_position=0,
            extra={
                "frame_count": result.get("frame_count"),
                "barrier_kcal": result.get("barrier_kcal"),
                "lane_used": result.get("lane_used"),
            },
        )

    def fail_job(self, job_id: str, error_message: str, error_code: str = "SIMULATION_ERROR") -> str:
        self.dequeue_job(job_id)
        now = datetime.now(timezone.utc).isoformat()
        self.redis.hset(
            f"{JOB_HASH_PREFIX}{job_id}",
            mapping={
                "status": "failed",
                "stage": "failed",
                "message": error_message,
                "queue_position": "0",
                "updated_at": now,
                "error": error_message,
                "error_code": error_code,
            },
        )
        return self.append_event(
            job_id,
            stage="failed",
            pct=int(self.redis.hget(f"{JOB_HASH_PREFIX}{job_id}", "pct") or 0),
            status="failed",
            message=error_message,
            queue_position=0,
            extra={"error_code": error_code},
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        raw = self.redis.hgetall(f"{JOB_HASH_PREFIX}{job_id}")
        if not raw:
            return None
        logs = self.redis.lrange(f"{JOB_LOGS_PREFIX}{job_id}", 0, -1) or []
        qpos = self.get_queue_position(job_id) if raw.get("status") == "queued" else 0
        return {
            "job_id": raw["job_id"],
            "status": raw.get("status", "queued"),
            "stage": raw.get("stage", "queued"),
            "pct": int(raw.get("pct", 0)),
            "message": raw.get("message", ""),
            "queue_position": qpos,
            "cache_key": raw.get("cache_key", ""),
            "worker_backend": raw.get("worker_backend", ""),
            "created_at": raw.get("created_at", ""),
            "updated_at": raw.get("updated_at", ""),
            "logs": logs,
            "error": raw.get("error") or None,
            "error_code": raw.get("error_code") or None,
            "result": json.loads(raw["result_json"]) if raw.get("result_json") else None,
            "plan": json.loads(raw["plan_json"]) if raw.get("plan_json") else None,
            "step": json.loads(raw["step_json"]) if raw.get("step_json") else None,
            "last_event_id": raw.get("last_event_id") or None,
        }

    def read_events(self, job_id: str, last_event_id: str = "0-0", count: int = 100) -> list[dict[str, Any]]:
        """Read all stream events strictly after `last_event_id` (supports SSE resume)."""
        cursor = last_event_id.strip() if last_event_id and last_event_id.strip() else "0-0"
        # Redis XRANGE with exclusive lower bound '(' is supported by redis-py & fakeredis.
        stream_key = f"{JOB_STREAM_PREFIX}{job_id}"
        try:
            start = f"({cursor}" if cursor != "0-0" else "-"
            entries = self.redis.xrange(stream_key, min=start, max="+", count=count)
        except Exception:
            # Fallback using xread if exclusive prefix isn't supported by an older driver
            raw = self.redis.xread({stream_key: cursor}, count=count)
            entries = raw[0][1] if raw else []

        events: list[dict[str, Any]] = []
        for eid, fields in entries:
            events.append(
                {
                    "event_id": eid,
                    "job_id": fields.get("job_id", job_id),
                    "stage": fields.get("stage", ""),
                    "pct": int(fields.get("pct", 0)),
                    "status": fields.get("status", "running"),
                    "message": fields.get("message", ""),
                    "queue_position": int(fields.get("queue_position", 0)),
                    "timestamp": fields.get("timestamp", ""),
                    "extra": json.loads(fields.get("extra_json", "{}")),
                }
            )
        return events


def make_job_store(settings: Settings | None = None) -> JobStore:
    cfg = settings or get_settings()
    client = create_redis_client(cfg)
    return JobStore(client, cache_ttl_seconds=cfg.cache_ttl_seconds, database_url=cfg.database_url)
