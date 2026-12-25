"""Centralized Pydantic v2 runtime settings for BondBreak v6.1."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    pipeline_version: str = "7.0.0-p3"

    # Worker backend
    worker_backend: Literal["modal", "celery", "local"] = "local"

    # Groq LLM Gateway
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Cache / Queue
    redis_url: str = "redis://localhost:6379/0"
    use_fakeredis: bool = False
    database_url: str = ""
    cache_ttl_seconds: int = 604800  # 7 days

    # MLIP & Solvation
    mlip_backend: Literal["mace_omol", "aimnet2", "mock"] = "mace_omol"
    mace_model_path: str = ""
    aimnet2_model_path: str = ""
    xtb_method: str = "GFN2-xTB"
    single_point_refinement_backend: Literal["auto", "mace_omol", "aimnet2", "disabled"] = "auto"
    temperature_k: float = 298.15

    # Conformer Search (Phase 3)
    enable_conformer_search: bool = True
    max_conformer_seeds: int = 4

    # Fast Lane Generative TS
    generative_ts_model: Literal["react_ot", "ts_dfm", "disabled"] = "react_ot"
    generative_ts_endpoint: str = ""

    # Gatekeeper Limits
    max_atoms: int = 60
    max_heavy_atoms: int = 30
    max_bonds_changed: int = 4
    ts_min_imag_freq_cm1: float = 50.0
    mapping_min_confidence: float = 0.55

    # IRC Diagnostics & Sanity Thresholds
    irc_max_abs_de_kcal: float = 50.0
    irc_max_step_jump_kcal: float = 12.0
    irc_coupled_bond_delta_ang: float = 0.15
    irc_bond_thresholds_ang_raw: str = "1.8,2.0,2.2"

    # Modal settings
    modal_app_name: str = "bondbreak-v6"
    modal_gpu_type: str = "T4"
    modal_max_containers: int = 4

    # API
    cors_origins: str = "*"

    # Supported elements for active MLIP whitelist
    allowed_elements_raw: str = "H,B,C,N,O,F,Si,P,S,Cl,Br,I"

    @property
    def allowed_elements(self) -> frozenset[str]:
        return frozenset(e.strip() for e in self.allowed_elements_raw.split(",") if e.strip())

    @property
    def irc_bond_thresholds_ang(self) -> tuple[float, ...]:
        values: list[float] = []
        for token in self.irc_bond_thresholds_ang_raw.split(","):
            token = token.strip()
            if token:
                values.append(float(token))
        return tuple(values) if values else (1.8, 2.0, 2.2)

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
