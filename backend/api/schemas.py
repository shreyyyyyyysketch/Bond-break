"""Strict Pydantic v2 schemas for BondBreak v6.1 API and chemistry pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Elementary Step & LLM Decomposition Schemas ───────────────────────────────


class ElementaryStep(BaseModel):
    """Single elementary reaction step with at most one transition state (TS)."""

    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(ge=1, description="1-based step index in the mechanism.")
    name: str = Field(min_length=1, max_length=160, description="Short descriptive step name.")
    description: str = Field(default="", max_length=600)
    reactant_smiles: str = Field(min_length=1, description="Dot-separated reactant SMILES.")
    product_smiles: str = Field(min_length=1, description="Dot-separated product SMILES.")
    total_charge: int = Field(default=0, ge=-10, le=10)
    spin_multiplicity: int = Field(default=1, ge=1, le=9)
    solvent: str = Field(default="gas", min_length=1, max_length=40)
    reaction_class: str = Field(
        default="other",
        description="e.g. sn2, diels_alder, proton_transfer, nucleophilic_addition, elimination, aldol_step, rearrangement, oxidation, other",
    )
    is_ionic: bool = Field(default=False, description="True if charged or charge-separating mechanism.")
    expected_bonds_changed: int | None = Field(default=None, ge=0, le=12)

    @field_validator("solvent")
    @classmethod
    def normalize_solvent(cls, v: str) -> str:
        s = v.strip().lower()
        return s or "gas"


class ReactionPlan(BaseModel):
    """Structured output returned by Groq Llama-3.3-70B LLM Gateway."""

    model_config = ConfigDict(extra="forbid")

    reaction_name: str = Field(min_length=1, max_length=200)
    overall_reactant_smiles: str = Field(min_length=1)
    overall_product_smiles: str = Field(min_length=1)
    total_charge: int = Field(default=0, ge=-10, le=10)
    spin_multiplicity: int = Field(default=1, ge=1, le=9)
    solvent: str = Field(default="gas")
    reaction_class: str = Field(default="other")
    is_ionic: bool = Field(default=False)
    is_multistep: bool = Field(default=False)
    rationale: str = Field(default="", max_length=1000)
    elementary_steps: list[ElementaryStep] = Field(min_length=1, max_length=12)
    source: Literal["groq", "builtin_reference", "explicit_smiles"] = "groq"


# ── Gatekeeper & Validation Schemas ───────────────────────────────────────────


class GatekeeperReport(BaseModel):
    """Result of strict zero-GPU RDKit gatekeeper validation."""

    passed: bool
    canonical_reactant_smiles: str = ""
    canonical_product_smiles: str = ""
    total_charge: int = 0
    spin_multiplicity: int = 1
    total_atoms: int = 0
    heavy_atoms: int = 0
    total_electrons: int = 0
    estimated_bonds_changed: int = 0
    elements: list[str] = Field(default_factory=list)
    is_unimolecular: bool = False
    is_bimolecular: bool = False
    elapsed_ms: float = 0.0
    error_code: str | None = None
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)


# ── Bond Tracking & Trajectory Schemas ────────────────────────────────────────


class BondRecord(BaseModel):
    """Dual-threshold Alvarez covalent-radii bond record for a single frame."""

    i: int = Field(ge=0)
    j: int = Field(ge=0)
    order: float = Field(ge=0.0, le=3.5, description="Bond order estimate (e.g. 1.0, 2.0, 3.0, or 0.1-0.9 for partial).")
    status: Literal["solid", "partial"]
    strength: float = Field(ge=0.0, le=1.0, description="1.0 for solid bond; linearly tapered in [0, 1] for partial.")
    distance: float = Field(ge=0.0, description="Interatomic distance in Angstroms.")
    ratio: float = Field(ge=0.0, description="d / (r_i + r_j) Alvarez ratio.")
    kind: Literal["persistent", "forming", "breaking", "partial"] = "persistent"


class FrequencyReport(BaseModel):
    """Hessian vibrational frequency analysis at the Sella saddle point."""

    verified_ts: bool
    imaginary_count: int
    imaginary_frequencies_cm1: list[float] = Field(default_factory=list)
    primary_imaginary_cm1: float | None = None
    min_real_frequency_cm1: float | None = None
    all_frequencies_cm1: list[float] = Field(default_factory=list)
    reacting_atom_fraction: float | None = None
    reacting_bond_projection: float | None = None
    spectator_mode_rejected: bool = False
    reason: str = ""


class EndpointCheck(BaseModel):
    """Graph isomorphism verification of IRC endpoints against target SMILES."""

    verified: bool
    forward_matches: Literal["reactant", "product", "mismatch"] = "mismatch"
    backward_matches: Literal["reactant", "product", "mismatch"] = "mismatch"
    swapped: bool = False
    details: str = ""
    mismatch_reason: (
        Literal[
            "endpoint_graph_mismatch",
            "valence_perception_ambiguity",
            "premature_irc_stop",
            "competing_edge_stretch",
            "solvent_shift",
            "no_bond_change",
        ]
        | None
    ) = None
    coupled_modes: list[dict[str, Any]] = Field(default_factory=list)
    distance_fallback_used: bool = False
    heavy_atom_match_bwd: bool | None = None
    heavy_atom_match_fwd: bool | None = None
    bwd_edge_diff: int = 0
    fwd_edge_diff: int = 0


class IRCSanityReport(BaseModel):
    """Trajectory bond-change, fragment-count, and threshold-sensitivity diagnostics."""

    no_bond_change: bool = False
    max_delta_r_ang: float = 0.0
    max_delta_r_all_ang: float = 0.0
    primary_bond: dict[str, Any] | None = None
    broken_bonds: list[dict[str, Any]] = Field(default_factory=list)
    formed_bonds: list[dict[str, Any]] = Field(default_factory=list)
    fragment_count_start: int = 1
    fragment_count_end: int = 1
    fragment_count_delta: int = 0
    threshold_sensitivity: dict[str, Any] = Field(default_factory=dict)
    coupled_modes: list[dict[str, Any]] = Field(default_factory=list)


class EnergyReferenceCheck(BaseModel):
    """Energy magnitude, continuity, and gas-vs-solvated reference consistency diagnostics."""

    unphysical_energy: bool = False
    reference_mismatch: bool = False
    reference_consistent: bool = True
    solvent: str = "gas"
    solvation_mode: str = "gas_only"
    delta_e_gas_kcal: float = 0.0
    delta_e_solv_kcal: float = 0.0
    max_step_jump_gas_kcal: float = 0.0
    max_step_jump_solv_kcal: float = 0.0
    max_solvent_shift_kcal: float = 0.0
    non_monotone_energy_jumps: int = 0
    flags: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class IRCSmoothnessReport(BaseModel):
    """IRC trajectory smoothness, zig-zag oscillation, and imaginary-mode alignment diagnostics."""

    is_smooth: bool = True
    zigzag_frame_count: int = 0
    zigzag_pairs: list[list[int]] = Field(default_factory=list)
    step_size_cv: float = 0.0
    h_oscillation_ang: float = 0.0
    branch_non_monotone_steps: int = 0
    imag_mode_alignment: float | None = None
    warnings: list[str] = Field(default_factory=list)


class ThermoReport(BaseModel):
    """RRHO / quasi-RRHO thermochemistry and Eyring kinetics report."""

    temperature_k: float = 298.15
    zpe_ts_kcal: float | None = None
    delta_h_ddagger_kcal: float | None = None
    t_delta_s_ddagger_kcal: float | None = None
    delta_g_ddagger_kcal: float | None = None
    delta_g_rxn_kcal: float | None = None
    eyring_k_s_inv: float | None = None
    half_life_s: float | None = None
    half_life_label: str = ""
    estimated_from_ts_only: bool = False
    method_note: str = ""


class RefinementReport(BaseModel):
    """Two-tier Draft -> Refine 3-point single-point energy refinement report."""

    refined: bool = False
    draft_method: str = ""
    refined_method: str | None = None
    estimated_mae_kcal: str = ""
    e_r_refined_kcal: float | None = None
    e_ts_refined_kcal: float | None = None
    e_p_refined_kcal: float | None = None
    refined_barrier_kcal: float | None = None
    refined_reaction_energy_kcal: float | None = None
    delta_vs_draft_kcal: float | None = None
    notes: list[str] = Field(default_factory=list)


class ConformerCandidate(BaseModel):
    """Single conformer TS seed ranked by Boltzmann population."""

    label: str
    rel_energy_kcal: float
    ddg_kcal: float
    population_pct: float


class SelectivityReport(BaseModel):
    """Boltzmann selectivity report across reactive conformer TS seeds."""

    temperature_k: float = 298.15
    best_label: str
    best_ddg_kcal: float = 0.0
    n_candidates: int
    summary: str = ""
    candidates: list[ConformerCandidate] = Field(default_factory=list)


class StepwiseSuggestion(BaseModel):
    """Automatic stepwise-vs-concerted intermediate split suggestion."""

    detected: bool = False
    mechanism_type: str | None = None
    intermediate_smiles: str | None = None
    reason: str = ""
    suggested_steps: list[ElementaryStep] = Field(default_factory=list)


class SimulationResult(BaseModel):
    """Complete BondBreak v7.0 Phase 3 simulation output payload."""

    pipeline_version: str = "7.0.0-p3"
    cache_key: str
    cache_hit: bool = False
    reaction_name: str
    step_name: str = ""
    step_index: int = 1
    reaction_class: str = "other"
    is_ionic: bool = False
    is_barrierless: bool = False
    reaction_label: str = "Verified TS Saddle Point"
    solvent: str = "gas"
    total_charge: int = 0
    spin_multiplicity: int = 1
    canonical_reactant_smiles: str
    canonical_product_smiles: str
    lane_used: Literal["fast_lane", "fallback_neb", "fallback_gsm", "barrierless_scan"] = "fallback_neb"
    fast_lane_model: str | None = None
    fallback_reason: str | None = None
    solvation_mode: Literal["gas_only", "gas_plus_sp_alpb", "delta_solvation", "alpb_xtb_fallback"] = "gas_only"
    calculator_used: str = ""
    mapping_method: str = ""
    mapping_confidence: float = 0.0
    atom_map: list[int] = Field(default_factory=list)
    symbols: list[str]
    frames: list[list[list[float]]]
    frame_count: int
    ts_frame_index: int
    irc_arc_length: list[float] = Field(default_factory=list)
    energies_gas_ev: list[float] = Field(default_factory=list)
    energies_solvated_ev: list[float] = Field(default_factory=list)
    energies_gas_kcal: list[float] = Field(default_factory=list)
    energies_solvated_kcal: list[float] = Field(default_factory=list)
    energies: list[float] = Field(default_factory=list, description="Relative preferred energies in eV (v5 compat).")
    barrier_ev: float = 0.0
    barrier_kcal: float = 0.0
    reaction_energy_kcal: float = 0.0
    e_react_sep_kcal: float | None = None
    e_prod_sep_kcal: float | None = None
    frequency_report: FrequencyReport
    endpoint_check: EndpointCheck
    irc_sanity: IRCSanityReport | None = None
    energy_reference: EnergyReferenceCheck | None = None
    irc_smoothness: IRCSmoothnessReport | None = None
    validation_tier: Literal["clean_pass", "ambiguous_edge", "quarantine_fail"] = "clean_pass"
    thermo: ThermoReport | None = None
    refinement: RefinementReport | None = None
    selectivity: SelectivityReport | None = None
    stepwise_suggestion: StepwiseSuggestion | None = None
    confidence_tier: Literal["high", "draft", "unverified"] = "draft"
    share_url: str | None = None
    bonds_v2: list[list[BondRecord]] = Field(default_factory=list)
    bonds: list[list[list[float]]] = Field(default_factory=list, description="Legacy [i, j, order] solid bonds per frame.")
    warnings: list[str] = Field(default_factory=list)
    parsed: dict[str, Any] = Field(default_factory=dict)
    compute_time_s: float = 0.0


# ── API Request / Response Schemas ────────────────────────────────────────────


class SimulateRequest(BaseModel):
    reaction: str | None = Field(default=None, max_length=1000, description="Natural-language reaction or SMILES reaction string.")
    reactant_smiles: str | None = Field(default=None, max_length=500)
    product_smiles: str | None = Field(default=None, max_length=500)
    total_charge: int | None = Field(default=None, ge=-10, le=10)
    spin_multiplicity: int | None = Field(default=None, ge=1, le=9)
    solvent: str | None = Field(default=None, max_length=40)
    reaction_class: str | None = None
    is_ionic: bool | None = None
    step_index: int | None = Field(default=None, ge=1, description="Selected elementary step from a multi-step decomposition.")
    force_recompute: bool = False


class DecomposeRequest(BaseModel):
    reaction: str = Field(min_length=1, max_length=1000)
    solvent: str | None = Field(default=None, max_length=40)


class SimulateAcceptedResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    queue_position: int = Field(ge=1)
    cache_key: str
    cache_hit: bool = False
    worker_backend: str
    step: ElementaryStep
    plan: ReactionPlan | None = None
    stream_url: str
    poll_url: str


class JobEvent(BaseModel):
    event_id: str
    job_id: str
    stage: str
    pct: int = Field(ge=0, le=100)
    message: str
    status: Literal["queued", "running", "completed", "failed"]
    queue_position: int = 0
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    extra: dict[str, Any] = Field(default_factory=dict)


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str = "queued"
    pct: int = Field(default=0, ge=0, le=100)
    message: str = ""
    queue_position: int = 0
    cache_key: str = ""
    worker_backend: str = ""
    created_at: str = ""
    updated_at: str = ""
    logs: list[str] = Field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    result: SimulationResult | None = None
    plan: ReactionPlan | None = None
    last_event_id: str | None = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=30)
    context: str = Field(default="", max_length=4000)


class ChatResponse(BaseModel):
    reply: str
    model: str
    source: Literal["groq", "builtin_fallback"] = "groq"


class ErrorResponse(BaseModel):
    error_code: str
    error: str
    detail: dict[str, Any] | None = None
