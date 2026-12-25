"""Core simulation pipeline orchestrator emitting real Redis/SSE progress events."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np
from ase import Atoms

from backend.api.cache import JobStore
from backend.api.schemas import (
    ElementaryStep,
    EndpointCheck,
    EnergyReferenceCheck,
    FrequencyReport,
    IRCSanityReport,
    IRCSmoothnessReport,
    RefinementReport,
    SelectivityReport,
    SimulationResult,
    StepwiseSuggestion,
    ThermoReport,
)
from backend.chem.bond_tracker import smooth_trajectory_spline, track_trajectory_bonds
from backend.chem.calculators import (
    EV_TO_KCAL,
    apply_single_point_solvation,
    build_calculator_bundle,
    detect_charge_separation,
)
from backend.chem.conformers import rank_conformer_seeds, should_run_conformer_search
from backend.chem.gatekeeper import GatekeeperError, validate_reaction_step
from backend.chem.irc_diagnostics import (
    analyze_energy_sanity,
    analyze_irc_smoothness,
    analyze_trajectory_bonds,
    classify_validation_tier,
)
from backend.chem.mapping_3d import (
    AtomMappingError,
    assemble_aligned_complexes,
    kabsch_align,
    permute_equivalent_atoms_hungarian,
)
from backend.chem.refinement import determine_confidence_tier, refine_r_ts_p
from backend.chem.stepwise import detect_stepwise_suggestion
from backend.chem.thermochemistry import compute_reaction_thermochemistry
from backend.chem.ts_refine_irc import (
    check_reactant_collapse,
    optimize_separated_fragments,
    preoptimize_restrained_complex,
    run_barrierless_scan,
    run_bidirectional_irc,
)
from backend.chem.ts_router import find_and_verify_ts
from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

BARRIERLESS_LABEL = "Barrierless / Spontaneous (No Saddle Point)"
VERIFIED_TS_LABEL = "Verified TS Saddle Point"
UNVERIFIED_TS_LABEL = "Unverified TS Candidate"


def run_simulation_pipeline(
    step: ElementaryStep,
    *,
    reaction_name: str,
    cache_key: str,
    settings: Settings | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
    fast_lane_adapter: Any = None,
) -> dict[str, Any]:
    """Execute the full BondBreak v6.1 computational chemistry pipeline for ONE elementary step."""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    emit = progress_cb or (lambda stage, pct, msg: None)
    warnings: list[str] = []

    # 1. Zero-GPU RDKit Gatekeeper safety check (defense-in-depth inside worker)
    emit("gatekeeper", 8, "Validating stoichiometry, charge, parity, and resource limits...")
    gk = validate_reaction_step(
        step.reactant_smiles,
        step.product_smiles,
        total_charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        settings=cfg,
        raise_on_fail=True,
    )
    warnings.extend(gk.warnings)

    # 2. Atom Mapping (RXNMapper -> RDKit MCS/AAM) + ETKDGv3/MMFF94 3D + Safe Docking (3.6 Å) + Kabsch + Hungarian
    emit("mapping_3d", 20, "Mapping atoms, docking at safe separation (3.6 Å), and running Hungarian alignment...")
    complex3d = assemble_aligned_complexes(
        gk.canonical_reactant_smiles,
        gk.canonical_product_smiles,
        dock_distance=3.6,
        min_confidence=cfg.mapping_min_confidence,
    )
    reacting_bonds = sorted(set(complex3d.forming_bonds) | set(complex3d.breaking_bonds))
    mapped_bonds_changed = len(reacting_bonds)
    if mapped_bonds_changed > cfg.max_bonds_changed:
        warnings.append(
            f"Mapped step changes {mapped_bonds_changed} bonds (above recommended {cfg.max_bonds_changed}); consider decomposing into smaller elementary steps."
        )

    # 3. Physics-Aware Solvation Routing & Calculator Setup (includes neutral-net zwitterions!)
    charge_separated = detect_charge_separation(gk.canonical_reactant_smiles, gk.canonical_product_smiles)
    effective_is_ionic = bool(step.is_ionic or step.total_charge != 0 or charge_separated)
    if charge_separated and step.total_charge == 0 and not step.is_ionic:
        warnings.append("Charge-separated species detected (net charge 0); routed through ionic solvation.")

    emit("calculator", 32, f"Configuring MLIP & solvation routing (solvent={step.solvent}, ionic={effective_is_ionic})...")
    calc_bundle = build_calculator_bundle(
        charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        solvent=step.solvent,
        is_ionic=effective_is_ionic,
        r_pos=complex3d.reactant_positions,
        p_pos=complex3d.product_positions,
        settings=cfg,
    )
    active_calc = calc_bundle["calculator"]
    gas_calc = calc_bundle["gas_calculator"]
    solv_mode = calc_bundle["solvation_mode"]
    calc_used = calc_bundle["calculator_used"]

    # 3b. Fragment-First Optimization (prevents spontaneous reactant collapse & gives true ΔE_sep)
    r_pos = complex3d.reactant_positions
    p_pos = complex3d.product_positions
    e_react_sep_ev: float | None = None
    e_prod_sep_ev: float | None = None
    is_barrierless = False
    collapse_reason: str | None = None

    # Only run real per-fragment optimization when using real QM/MLIP calculators (not global double-well mock)
    if cfg.mlip_backend != "mock" and gk.is_bimolecular:
        emit("calculator", 36, "Optimizing separated reactant & product fragments individually...")

        def _frag_calc_builder(q_frag: int, m_frag: int):
            fb = build_calculator_bundle(
                charge=q_frag,
                spin_multiplicity=m_frag,
                solvent=step.solvent,
                is_ionic=(q_frag != 0),
                settings=cfg,
            )
            return fb["calculator"]

        r_pos, e_react_sep_ev, _ = optimize_separated_fragments(
            complex3d.r_mol_h, r_pos, _frag_calc_builder, spin_multiplicity=step.spin_multiplicity
        )
        p_pos, e_prod_sep_ev, _ = optimize_separated_fragments(
            complex3d.p_mol_h, p_pos, _frag_calc_builder, spin_multiplicity=step.spin_multiplicity
        )

        # Re-align & re-run Hungarian permutation after individual fragment relaxations
        heavy_w = np.array([0.0 if s == "H" else 12.0 for s in complex3d.symbols], dtype=float)
        if float(heavy_w.sum()) <= 0.0:
            heavy_w = np.ones(len(complex3d.symbols), dtype=float)
        p_pos = kabsch_align(p_pos, r_pos, weights=heavy_w)
        p_pos, p_reordered, new_map, forming_b, breaking_b = permute_equivalent_atoms_hungarian(
            complex3d.r_mol_h, complex3d.p_mol_h, r_pos, p_pos, complex3d.atom_map
        )
        all_w = np.array([1.0 if s == "H" else 12.0 for s in complex3d.symbols], dtype=float)
        p_pos = kabsch_align(p_pos, r_pos, weights=all_w)
        complex3d.p_mol_h = p_reordered
        complex3d.atom_map = new_map
        complex3d.forming_bonds = forming_b
        complex3d.breaking_bonds = breaking_b
        reacting_bonds = sorted(set(forming_b) | set(breaking_b))

        # Restrained pre-optimization keeps reacting bonds intact before probing for collapse
        r_pos_restrained = preoptimize_restrained_complex(
            complex3d.symbols,
            r_pos,
            active_calc,
            reacting_bonds,
            charge=step.total_charge,
            spin_multiplicity=step.spin_multiplicity,
        )

        # Connectivity collapse probe: does unrestrained relaxation turn R straight into P?
        collapsed, collapsed_pos, c_msg = check_reactant_collapse(
            complex3d.symbols,
            r_pos_restrained,
            active_calc,
            charge=step.total_charge,
            spin_multiplicity=step.spin_multiplicity,
            r_mol_h=complex3d.r_mol_h,
            p_mol_h=complex3d.p_mol_h,
            forming_bonds=complex3d.forming_bonds,
        )
        if collapsed:
            is_barrierless = True
            collapse_reason = c_msg
            r_pos = r_pos_restrained
            p_pos = kabsch_align(collapsed_pos, r_pos, weights=all_w)
            p_pos, p_reordered, new_map, forming_b, breaking_b = permute_equivalent_atoms_hungarian(
                complex3d.r_mol_h, complex3d.p_mol_h, r_pos, p_pos, complex3d.atom_map
            )
            complex3d.p_mol_h = p_reordered
            complex3d.atom_map = new_map
            complex3d.forming_bonds = forming_b
            complex3d.breaking_bonds = breaking_b
            reacting_bonds = sorted(set(forming_b) | set(breaking_b))
            warnings.append(f"{BARRIERLESS_LABEL}: {c_msg}")
        else:
            r_pos = r_pos_restrained

    # ── Path A: Barrierless / Spontaneous Reaction (NO Fake NEB!) ─────────────
    imag_mode_cart: np.ndarray | None = None
    if is_barrierless:
        emit("irc", 68, "Barrierless reaction detected — running relaxed approach & transfer scan...")
        raw_frames, raw_active_e, raw_arc, raw_ts_idx = run_barrierless_scan(
            complex3d.symbols,
            r_pos,
            p_pos,
            active_calc,
            charge=step.total_charge,
            spin_multiplicity=step.spin_multiplicity,
            n_frames=21,
            reacting_bonds=reacting_bonds,
        )
        freq_report = FrequencyReport(
            verified_ts=False,
            imaginary_count=0,
            reason=f"{BARRIERLESS_LABEL}: no transition-state saddle point exists for a spontaneous barrierless transfer.",
        )
        ep_check = EndpointCheck(
            verified=True,
            backward_matches="reactant",
            forward_matches="product",
            swapped=False,
            details="Separated reactant complex smoothly evolves to product without passing through a saddle point.",
        )
        lane_used = "barrierless_scan"
        fast_lane_model = None
        fallback_reason = collapse_reason
        reaction_label = BARRIERLESS_LABEL
    else:
        # ── Path B: Normal Hybrid TS Engine (Fast Lane / CI-NEB -> Sella -> Reacting-Bond Hessian Check)
        ts_outcome = find_and_verify_ts(
            symbols=complex3d.symbols,
            reactant_pos=r_pos,
            product_pos=p_pos,
            calc=active_calc,
            charge=step.total_charge,
            spin_multiplicity=step.spin_multiplicity,
            is_unimolecular=gk.is_unimolecular,
            reacting_bonds=reacting_bonds,
            reactant_smiles=gk.canonical_reactant_smiles,
            product_smiles=gk.canonical_product_smiles,
            fast_lane_adapter=fast_lane_adapter,
            settings=cfg,
            progress_cb=emit,
        )
        freq_report = ts_outcome.freq_report
        lane_used = ts_outcome.lane_used
        fast_lane_model = ts_outcome.fast_lane_model
        fallback_reason = ts_outcome.fallback_reason
        if fallback_reason:
            warnings.append(fallback_reason)
        if not freq_report.verified_ts:
            warnings.append(f"TS frequency warning: {freq_report.reason}")

        # 5. Bidirectional IRC along verified imaginary vibrational mode
        emit("irc", 80, "Integrating bidirectional IRC (+mode / -mode) and verifying endpoints...")
        imag_mode_cart = ts_outcome.imag_mode_cart
        imag_mode = imag_mode_cart
        if imag_mode is None:
            vec = p_pos - r_pos
            norm = float(np.linalg.norm(vec))
            imag_mode = vec / norm if norm > 1e-12 else vec
            warnings.append("Used R->P tangent vector for IRC because Hessian verification did not yield a mode > 50 cm^-1.")

        raw_frames, raw_active_e, raw_arc, raw_ts_idx, ep_check = run_bidirectional_irc(
            ts_outcome.ts_atoms,
            active_calc,
            imag_mode,
            charge=step.total_charge,
            spin_multiplicity=step.spin_multiplicity,
            r_mol_h=complex3d.r_mol_h,
            p_mol_h=complex3d.p_mol_h,
            reacting_bonds=reacting_bonds,
            solvent=step.solvent,
        )
        if not ep_check.verified:
            warnings.append(ep_check.details)

        # If both IRC branches still fell into the product well, flag barrierless collapse honestly
        if ep_check.backward_matches == "product" and ep_check.forward_matches == "product":
            is_barrierless = True
            reaction_label = BARRIERLESS_LABEL
            warnings.append(
                f"{BARRIERLESS_LABEL}: both IRC branches relaxed to the product well."
            )
        elif freq_report.verified_ts and ep_check.verified:
            reaction_label = VERIFIED_TS_LABEL
        else:
            reaction_label = UNVERIFIED_TS_LABEL

    # 6. Compute aligned gas-phase vs solvated energies per frame
    emit("solvation_sp", 88, "Computing gas-phase and xTB-ALPB solvation energies along trajectory...")
    if solv_mode == "gas_plus_sp_alpb":
        energies_gas_ev = raw_active_e
        energies_solv_ev = apply_single_point_solvation(
            complex3d.symbols,
            raw_frames,
            energies_gas_ev,
            calc_bundle.get("sp_solv_calculator"),
            calc_bundle.get("sp_gas_calculator"),
            step.total_charge,
            step.spin_multiplicity,
        )
    elif solv_mode in ("delta_solvation", "alpb_xtb_fallback"):
        energies_solv_ev = raw_active_e
        energies_gas_ev = []
        for pos in raw_frames:
            ag = Atoms(symbols=complex3d.symbols, positions=pos)
            ag.info["charge"] = int(step.total_charge)
            ag.info["spin"] = int(step.spin_multiplicity)
            ag.calc = gas_calc
            energies_gas_ev.append(float(ag.get_potential_energy()))
    else:
        energies_gas_ev = raw_active_e
        energies_solv_ev = list(raw_active_e)

    # 7. Cubic-spline trajectory smoothing preserving endpoints and peak/TS index
    emit("smoothing", 93, "Spline-smoothing trajectory and computing Alvarez dual-threshold bonds...")
    frames, e_gas_smooth, e_solv_smooth, arc_smooth, ts_idx = smooth_trajectory_spline(
        raw_frames,
        energies_gas_ev,
        energies_solv_ev,
        raw_arc,
        raw_ts_idx,
        target_frames=41,
    )

    # 8. Dual-threshold Alvarez covalent radii bond tracking
    bonds_v2, bonds_legacy = track_trajectory_bonds(
        complex3d.symbols,
        frames,
        ref_orders_r=complex3d.reference_bond_orders_r,
        ref_orders_p=complex3d.reference_bond_orders_p,
    )

    # Relative energies anchored at reactant frame = 0.0
    g0 = e_gas_smooth[0]
    s0 = e_solv_smooth[0]
    rel_gas_ev = [round(e - g0, 6) for e in e_gas_smooth]
    rel_solv_ev = [round(e - s0, 6) for e in e_solv_smooth]
    rel_gas_kcal = [round(e * EV_TO_KCAL, 3) for e in rel_gas_ev]
    rel_solv_kcal = [round(e * EV_TO_KCAL, 3) for e in rel_solv_ev]

    preferred_ev = rel_solv_ev if solv_mode != "gas_only" else rel_gas_ev
    preferred_kcal = rel_solv_kcal if solv_mode != "gas_only" else rel_gas_kcal

    if is_barrierless and e_react_sep_ev is not None and e_prod_sep_ev is not None:
        # Use true separated-fragment thermochemistry for barrierless reactions!
        delta_sep_ev = e_prod_sep_ev - e_react_sep_ev
        rxn_energy_kcal = round(delta_sep_ev * EV_TO_KCAL, 2)
        barrier_ev = 0.0
        barrier_kcal = 0.0
        e_r_sep_kcal = round(e_react_sep_ev * EV_TO_KCAL, 2)
        e_p_sep_kcal = round(e_prod_sep_ev * EV_TO_KCAL, 2)
        ts_idx = 0
    else:
        barrier_ev = round(max(preferred_ev) - preferred_ev[0], 4)
        barrier_kcal = round(max(preferred_kcal) - preferred_kcal[0], 2)
        rxn_energy_kcal = round(preferred_kcal[-1] - preferred_kcal[0], 2)
        e_r_sep_kcal = round(e_react_sep_ev * EV_TO_KCAL, 2) if e_react_sep_ev is not None else None
        e_p_sep_kcal = round(e_prod_sep_ev * EV_TO_KCAL, 2) if e_prod_sep_ev is not None else None

        # Strict Zero-False-Positive TS gate: NEVER mark verified_ts=True if IRC failed
        # to connect R<->P or barrier collapsed onto a <0.05 kcal/mol flat shoulder!
        if freq_report.verified_ts and not ep_check.verified:
            freq_report = freq_report.model_copy(
                update={
                    "verified_ts": False,
                    "reason": f"{freq_report.reason} Downgraded: IRC endpoints did not connect R <-> P.",
                }
            )
            reaction_label = UNVERIFIED_TS_LABEL
        elif freq_report.verified_ts and barrier_kcal < 0.1 and len(raw_frames) <= 5:
            freq_report = freq_report.model_copy(
                update={
                    "verified_ts": False,
                    "reason": f"{freq_report.reason} Downgraded: trajectory stalled on flat shoulder (Ea={barrier_kcal:.2f} kcal/mol, {len(raw_frames)} frames).",
                }
            )
            reaction_label = UNVERIFIED_TS_LABEL
            warnings.append(freq_report.reason)

    # 8b. IRC Trajectory Bond-Change, Energy/Reference Consistency, and Smoothness Diagnostics
    irc_sanity_report = IRCSanityReport.model_validate(
        analyze_trajectory_bonds(
            complex3d.symbols,
            frames,
            reacting_bonds=reacting_bonds,
            thresholds_ang=cfg.irc_bond_thresholds_ang,
            coupled_delta_ang=cfg.irc_coupled_bond_delta_ang,
        )
    )
    if not ep_check.coupled_modes and irc_sanity_report.coupled_modes:
        reacting_pair_set = {(min(a, b), max(a, b)) for a, b in reacting_bonds}
        primary = irc_sanity_report.primary_bond
        primary_pair = (
            (min(int(primary["i"]), int(primary["j"])), max(int(primary["i"]), int(primary["j"])))
            if isinstance(primary, dict) and "i" in primary and "j" in primary
            else None
        )
        competing_modes = [
            mode
            for mode in irc_sanity_report.coupled_modes
            if isinstance(mode, dict)
            and "i" in mode
            and "j" in mode
            and (min(int(mode["i"]), int(mode["j"])), max(int(mode["i"]), int(mode["j"])))
            not in reacting_pair_set
            and (min(int(mode["i"]), int(mode["j"])), max(int(mode["i"]), int(mode["j"])))
            != primary_pair
        ]
        if competing_modes:
            ep_check = ep_check.model_copy(update={"coupled_modes": competing_modes})

    energy_ref_report = EnergyReferenceCheck.model_validate(
        analyze_energy_sanity(
            rel_gas_kcal,
            rel_solv_kcal,
            solvent=step.solvent,
            solvation_mode=solv_mode,
            fragment_count_delta=irc_sanity_report.fragment_count_delta,
            charge_r=step.total_charge,
            charge_ts=step.total_charge,
            charge_p=step.total_charge,
            mult_r=step.spin_multiplicity,
            mult_ts=step.spin_multiplicity,
            mult_p=step.spin_multiplicity,
            max_abs_de_kcal=cfg.irc_max_abs_de_kcal,
            max_step_jump_kcal=cfg.irc_max_step_jump_kcal,
        )
    )

    irc_smoothness_report = IRCSmoothnessReport.model_validate(
        analyze_irc_smoothness(
            complex3d.symbols,
            frames,
            preferred_kcal,
            ts_idx,
            imag_mode_cart=imag_mode_cart,
            is_barrierless=is_barrierless,
        )
    )

    for diag_warn in (*energy_ref_report.warnings, *irc_smoothness_report.warnings):
        if diag_warn and diag_warn not in warnings:
            warnings.append(diag_warn)

    is_quarantine_trigger = (
        irc_sanity_report.no_bond_change
        or energy_ref_report.unphysical_energy
        or energy_ref_report.reference_mismatch
    )
    if not is_barrierless and is_quarantine_trigger:
        q_reasons: list[str] = []
        if irc_sanity_report.no_bond_change:
            q_reasons.append("no bond change detected across IRC")
        if energy_ref_report.unphysical_energy:
            q_reasons.append("unphysical energy magnitude or step jump")
        if energy_ref_report.reference_mismatch:
            q_reasons.append("gas/solvated reference mismatch")
        q_msg = f"Quarantine gate downgraded TS candidate: {'; '.join(q_reasons)}."
        if q_msg not in warnings:
            warnings.append(q_msg)
        freq_report = freq_report.model_copy(
            update={
                "verified_ts": False,
                "reason": f"{freq_report.reason} Downgraded: {'; '.join(q_reasons)}.".strip(),
            }
        )
        reaction_label = UNVERIFIED_TS_LABEL
        if irc_sanity_report.no_bond_change and ep_check.mismatch_reason is None:
            ep_check = ep_check.model_copy(
                update={"verified": False, "mismatch_reason": "no_bond_change"}
            )

    # 9. Phase 2: Two-tier 3-point single-point refinement (R, TS, P only) + RRHO thermochemistry + confidence tier
    r_frame = np.asarray(frames[0], dtype=float)
    ts_frame = np.asarray(frames[ts_idx], dtype=float)
    p_frame = np.asarray(frames[-1], dtype=float)

    eff_refinement_backend = (
        "disabled"
        if (cfg.mlip_backend == "mock" and cfg.single_point_refinement_backend == "auto")
        else cfg.single_point_refinement_backend
    )
    refinement_report: RefinementReport | None = None
    try:
        ref_dict = refine_r_ts_p(
            symbols=complex3d.symbols,
            r_pos=r_frame,
            ts_pos=ts_frame,
            p_pos=p_frame,
            charge=step.total_charge,
            spin_multiplicity=step.spin_multiplicity,
            solvent=step.solvent,
            draft_method=calc_used,
            draft_barrier_kcal=barrier_kcal,
            draft_rxn_energy_kcal=rxn_energy_kcal,
            is_barrierless=is_barrierless,
            refinement_backend=eff_refinement_backend,
        )
        refinement_report = RefinementReport.model_validate(ref_dict)
    except Exception as exc:
        logger.warning("3-point refinement failed for %s: %s", cache_key, exc)
        warnings.append(f"Refinement skipped due to error: {exc}")

    is_refined = bool(refinement_report and refinement_report.refined)
    eff_barrier_kcal = (
        refinement_report.refined_barrier_kcal
        if (is_refined and refinement_report and refinement_report.refined_barrier_kcal is not None)
        else barrier_kcal
    )
    eff_rxn_energy_kcal = (
        refinement_report.refined_reaction_energy_kcal
        if (is_refined and refinement_report and refinement_report.refined_reaction_energy_kcal is not None)
        else rxn_energy_kcal
    )

    thermo_report: ThermoReport | None = None
    try:
        thermo_dict = compute_reaction_thermochemistry(
            symbols=complex3d.symbols,
            r_pos=r_frame,
            ts_pos=ts_frame,
            p_pos=p_frame,
            r_freqs_cm1=None,
            ts_freqs_cm1=freq_report.all_frequencies_cm1 or None,
            p_freqs_cm1=None,
            elec_barrier_kcal=eff_barrier_kcal,
            elec_rxn_energy_kcal=eff_rxn_energy_kcal,
            spin_multiplicity=step.spin_multiplicity,
            is_barrierless=is_barrierless,
            temperature_k=cfg.temperature_k,
        )
        thermo_report = ThermoReport.model_validate(thermo_dict)
    except Exception as exc:
        logger.warning("RRHO thermochemistry calculation failed for %s: %s", cache_key, exc)
        warnings.append(f"Thermochemistry skipped due to error: {exc}")

    try:
        raw_tier = determine_confidence_tier(
            is_barrierless=is_barrierless,
            verified_ts=freq_report.verified_ts,
            ep_verified=ep_check.verified,
            is_refined=is_refined,
        )
        confidence_tier = raw_tier if raw_tier in ("high", "draft", "unverified") else "unverified"
    except Exception as exc:
        logger.warning("Confidence tier check failed for %s: %s", cache_key, exc)
        confidence_tier = "draft" if ((freq_report.verified_ts and ep_check.verified) or (is_barrierless and ep_check.verified)) else "unverified"

    raw_validation_tier = classify_validation_tier(
        no_bond_change=irc_sanity_report.no_bond_change,
        unphysical_energy=energy_ref_report.unphysical_energy,
        reference_mismatch=energy_ref_report.reference_mismatch,
        is_smooth=irc_smoothness_report.is_smooth,
        verified_ts=freq_report.verified_ts,
        ep_verified=ep_check.verified,
        is_barrierless=is_barrierless,
        mismatch_reason=ep_check.mismatch_reason,
        coupled_modes_count=len(ep_check.coupled_modes),
    )
    validation_tier = (
        raw_validation_tier
        if raw_validation_tier in ("clean_pass", "ambiguous_edge", "quarantine_fail")
        else "quarantine_fail"
    )
    if not is_barrierless and validation_tier == "quarantine_fail":
        confidence_tier = "unverified"

    # 10. Phase 3: Lightweight conformer selectivity ranking (only when beneficial on real calculators)
    selectivity_report: SelectivityReport | None = None
    if (
        cfg.enable_conformer_search
        and not is_barrierless
        and cfg.mlip_backend != "mock"
        and should_run_conformer_search(
            reaction_class=step.reaction_class,
            reactant_smiles=gk.canonical_reactant_smiles,
            is_unimolecular=gk.is_unimolecular,
        )
    ):
        try:
            emit("selectivity", 96, "Ranking conformer TS seeds by Boltzmann population...")
            sel_dict = rank_conformer_seeds(
                symbols=complex3d.symbols,
                r_pos=r_frame,
                p_pos=p_frame,
                calc=active_calc,
                charge=step.total_charge,
                spin_multiplicity=step.spin_multiplicity,
                reacting_bonds=reacting_bonds,
                max_seeds=cfg.max_conformer_seeds,
                temperature_k=cfg.temperature_k,
                relax_steps=0,
            )
            selectivity_report = SelectivityReport.model_validate(sel_dict)
        except Exception as exc:
            logger.warning("Conformer selectivity ranking failed for %s: %s", cache_key, exc)
            warnings.append(f"Conformer selectivity skipped due to error: {exc}")

    # 11. Phase 3: Automatic stepwise-vs-concerted intermediate suggestion after strict TS gate
    stepwise_suggestion: StepwiseSuggestion | None = None
    if not is_barrierless and not (freq_report.verified_ts and ep_check.verified):
        try:
            sw_dict = detect_stepwise_suggestion(
                reactant_smiles=gk.canonical_reactant_smiles,
                product_smiles=gk.canonical_product_smiles,
                total_charge=step.total_charge,
                spin_multiplicity=step.spin_multiplicity,
                solvent=step.solvent,
                reaction_class=step.reaction_class,
                is_barrierless=is_barrierless,
                verified_ts=freq_report.verified_ts,
                ep_verified=ep_check.verified,
                barrier_kcal=eff_barrier_kcal,
            )
            stepwise_suggestion = StepwiseSuggestion.model_validate(sw_dict)
            if stepwise_suggestion.detected and stepwise_suggestion.reason:
                warnings.append(stepwise_suggestion.reason)
        except Exception as exc:
            logger.warning("Stepwise suggestion check failed for %s: %s", cache_key, exc)

    share_url = f"/r/{cache_key}"

    result = SimulationResult(
        pipeline_version=cfg.pipeline_version,
        cache_key=cache_key,
        cache_hit=False,
        reaction_name=reaction_name,
        step_name=step.name,
        step_index=step.step_index,
        reaction_class=step.reaction_class,
        is_ionic=effective_is_ionic,
        is_barrierless=is_barrierless,
        reaction_label=reaction_label,
        solvent=step.solvent,
        total_charge=step.total_charge,
        spin_multiplicity=step.spin_multiplicity,
        canonical_reactant_smiles=gk.canonical_reactant_smiles,
        canonical_product_smiles=gk.canonical_product_smiles,
        lane_used=lane_used,  # type: ignore[arg-type]
        fast_lane_model=fast_lane_model,
        fallback_reason=fallback_reason,
        solvation_mode=solv_mode,  # type: ignore[arg-type]
        calculator_used=calc_used,
        mapping_method=complex3d.mapping_method,
        mapping_confidence=complex3d.mapping_confidence,
        atom_map=complex3d.atom_map,
        symbols=complex3d.symbols,
        frames=[[[round(float(c), 5) for c in atom_xyz] for atom_xyz in frame] for frame in frames],
        frame_count=len(frames),
        ts_frame_index=ts_idx,
        irc_arc_length=[round(float(a), 4) for a in arc_smooth],
        energies_gas_ev=rel_gas_ev,
        energies_solvated_ev=rel_solv_ev,
        energies_gas_kcal=rel_gas_kcal,
        energies_solvated_kcal=rel_solv_kcal,
        energies=preferred_ev,
        barrier_ev=barrier_ev,
        barrier_kcal=barrier_kcal,
        reaction_energy_kcal=rxn_energy_kcal,
        e_react_sep_kcal=e_r_sep_kcal,
        e_prod_sep_kcal=e_p_sep_kcal,
        frequency_report=freq_report,
        endpoint_check=ep_check,
        irc_sanity=irc_sanity_report,
        energy_reference=energy_ref_report,
        irc_smoothness=irc_smoothness_report,
        validation_tier=validation_tier,  # type: ignore[arg-type]
        thermo=thermo_report,
        refinement=refinement_report,
        selectivity=selectivity_report,
        stepwise_suggestion=stepwise_suggestion,
        confidence_tier=confidence_tier,  # type: ignore[arg-type]
        share_url=share_url,
        bonds_v2=bonds_v2,
        bonds=bonds_legacy,
        warnings=warnings,
        parsed={
            "reactants": gk.canonical_reactant_smiles.split("."),
            "products": gk.canonical_product_smiles.split("."),
            "reaction_class": step.reaction_class,
            "is_ionic": effective_is_ionic,
            "is_barrierless": is_barrierless,
            "reaction_label": reaction_label,
            "mapped_bonds_changed": mapped_bonds_changed,
            "validation_tier": validation_tier,
            "mismatch_reason": ep_check.mismatch_reason,
            "no_bond_change": irc_sanity_report.no_bond_change,
            "unphysical_energy": energy_ref_report.unphysical_energy,
            "reference_mismatch": energy_ref_report.reference_mismatch,
            "solvent": step.solvent,
            "solvation_mode": solv_mode,
        },
        compute_time_s=round(time.perf_counter() - t0, 3),
    )
    return result.model_dump()


def execute_job_with_store(
    store: JobStore,
    job_id: str,
    step_dict: dict[str, Any],
    *,
    reaction_name: str,
    cache_key: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run a queued simulation job and persist every lifecycle transition & SSE event in Redis."""
    store.dequeue_job(job_id)
    step = ElementaryStep.model_validate(step_dict)

    def _emit(stage: str, pct: int, message: str) -> None:
        store.append_event(
            job_id,
            stage=stage,
            pct=pct,
            status="running",
            message=message,
            queue_position=0,
        )

    _emit("starting", 3, "GPU worker picked up job; initializing pipeline...")

    try:
        result = run_simulation_pipeline(
            step,
            reaction_name=reaction_name,
            cache_key=cache_key,
            settings=settings,
            progress_cb=_emit,
        )
        store.complete_job(job_id, result, cache_key=cache_key)
        return result
    except GatekeeperError as exc:
        logger.warning("Job %s rejected by gatekeeper: %s", job_id, exc)
        store.fail_job(job_id, str(exc), error_code=exc.error_code)
        raise
    except AtomMappingError as exc:
        logger.warning("Job %s failed atom mapping: %s", job_id, exc)
        store.fail_job(job_id, str(exc), error_code=exc.error_code)
        raise
    except Exception as exc:
        logger.exception("Job %s failed unexpectedly", job_id)
        store.fail_job(job_id, str(exc), error_code="SIMULATION_ERROR")
        raise
