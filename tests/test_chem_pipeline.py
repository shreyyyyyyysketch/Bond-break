"""Chemistry pipeline tests: mapping, 3D docking, Kabsch, Delta-Solvation, Fast Lane fallback,
Sella saddle-point optimization, Hessian 1-imag verification, bidirectional IRC, Alvarez bonds,
and multi-step Aldol Condensation decomposition.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from backend.api.schemas import ElementaryStep
from backend.chem.bond_tracker import compute_frame_bonds
from backend.chem.calculators import (
    DeltaSolvationCalculator,
    DoubleWellMockCalculator,
    MockSolventPerturbationCalc,
)
from backend.chem.gatekeeper import validate_reaction_step
from backend.chem.llm_gateway import LLMGateway
from backend.chem.mapping_3d import (
    COMPLEX_MAPPING_ERROR_MSG,
    AtomMappingError,
    assemble_aligned_complexes,
    kabsch_align,
    map_reaction_atoms,
)
from backend.chem.ts_router import GenerativeTSAdapter, is_fast_lane_eligible
from backend.config import Settings
from backend.worker.tasks import run_simulation_pipeline


def test_no_aam_element_sort_anywhere_in_backend():
    import ast

    backend_dir = Path(__file__).resolve().parents[1] / "backend"
    for py_file in backend_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert "aam_element_sort" not in node.name.lower(), f"Forbidden def {node.name} in {py_file}"
            elif isinstance(node, ast.Name):
                assert "aam_element_sort" not in node.id.lower(), f"Forbidden name {node.id} in {py_file}"
            elif isinstance(node, ast.Attribute):
                assert "aam_element_sort" not in node.attr.lower(), f"Forbidden attr {node.attr} in {py_file}"


def test_aldol_multistep_decomposition_and_all_steps_pass_gatekeeper():
    gw = LLMGateway(settings=Settings(groq_api_key=""))
    plan = gw.decompose_reaction("aldol condensation")
    assert plan.is_multistep is True
    assert len(plan.elementary_steps) >= 4
    assert plan.is_ionic is True
    for step in plan.elementary_steps:
        report = validate_reaction_step(
            step.reactant_smiles,
            step.product_smiles,
            total_charge=step.total_charge,
            spin_multiplicity=step.spin_multiplicity,
        )
        assert report.passed, f"Aldol step {step.step_index} failed gatekeeper: {report.error_message}"


def test_groq_structured_output_decomposition():
    payload = {
        "reaction_name": "SN2 Bromomethane",
        "overall_reactant_smiles": "CBr.[OH-]",
        "overall_product_smiles": "CO.[Br-]",
        "total_charge": -1,
        "spin_multiplicity": 1,
        "solvent": "water",
        "reaction_class": "sn2",
        "is_ionic": True,
        "is_multistep": False,
        "rationale": "Single concerted backside attack.",
        "elementary_steps": [
            {
                "step_index": 1,
                "name": "Backside attack",
                "description": "OH- displaces Br-.",
                "reactant_smiles": "CBr.[OH-]",
                "product_smiles": "CO.[Br-]",
                "total_charge": -1,
                "spin_multiplicity": 1,
                "solvent": "water",
                "reaction_class": "sn2",
                "is_ionic": True,
                "expected_bonds_changed": 2,
            }
        ],
    }

    class FakeCompletions:
        def create(self, **kwargs):
            assert kwargs["model"] == "llama-3.3-70b-versatile"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    gw = LLMGateway(settings=Settings(groq_api_key="fake"), client=fake_client)
    plan = gw.decompose_reaction("methyl bromide plus hydroxide")
    assert plan.source == "groq"
    assert plan.reaction_class == "sn2"
    assert plan.is_ionic is True
    assert len(plan.elementary_steps) == 1


def test_bimolecular_docking_and_kabsch_alignment():
    complex3d = assemble_aligned_complexes("CBr.[OH-]", "CO.[Br-]", dock_distance=3.2)
    assert len(complex3d.symbols) == 7  # C, Br, O, 4 H
    assert complex3d.mapping_method in ("rxnmapper", "rdkit_mcs_aam")
    assert complex3d.mapping_confidence >= 0.55

    # Forming bond (C-O) distance in docked pre-reaction complex should be ~3.0–3.5 Å
    assert len(complex3d.forming_bonds) >= 1
    c_idx, o_idx = next(
        (i, j) for i, j in complex3d.forming_bonds
        if {complex3d.symbols[i], complex3d.symbols[j]} == {"C", "O"}
    )
    dock_d = float(np.linalg.norm(complex3d.reactant_positions[c_idx] - complex3d.reactant_positions[o_idx]))
    assert 2.9 <= dock_d <= 3.7, f"Expected docked C...O distance near 3.2 Å, got {dock_d:.3f} Å"

    # Kabsch alignment preserves chirality (reflection guard)
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(6, 3))
    mirrored = ref * np.array([-1.0, 1.0, 1.0])
    aligned = kabsch_align(mirrored, ref)
    # Should NOT collapse mirrored image onto ref with det=-1
    assert np.linalg.norm(aligned - ref) > 0.1


def test_mapping_failure_returns_structured_message():
    # Mismatched heavy atoms cannot be mapped chemically
    with pytest.raises(AtomMappingError) as exc_info:
        map_reaction_atoms("CCC", "CCN")
    assert str(exc_info.value) == COMPLEX_MAPPING_ERROR_MSG


def test_delta_solvation_calculator_energy_and_gradient_identity():
    r = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    p = np.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]])
    mlip = DoubleWellMockCalculator(r, p)
    xtb_s = MockSolventPerturbationCalc(scale=0.05)
    xtb_g = MockSolventPerturbationCalc(scale=0.01)

    combo = DeltaSolvationCalculator(mlip, xtb_s, xtb_g, solvent="water", charge=-1, spin_multiplicity=1)
    atoms = Atoms(symbols=["C", "O"], positions=[[0.0, 0.0, 0.0], [1.65, 0.1, -0.05]])
    atoms.info["charge"] = -1
    atoms.info["spin"] = 1
    atoms.calc = combo

    e_tot = atoms.get_potential_energy()
    f_tot = atoms.get_forces()

    # Exact formula check
    a_m = atoms.copy(); a_m.calc = mlip
    a_s = atoms.copy(); a_s.calc = xtb_s
    a_g = atoms.copy(); a_g.calc = xtb_g
    assert np.isclose(e_tot, a_m.get_potential_energy() + (a_s.get_potential_energy() - a_g.get_potential_energy()))
    assert np.allclose(f_tot, a_m.get_forces() + (a_s.get_forces() - a_g.get_forces()))


def test_alvarez_dual_threshold_bond_classification():
    # Carbon covalent radius = 0.76 Å -> R(C-C) = 1.52 Å
    # 1.15 * 1.52 = 1.748 Å, 1.40 * 1.52 = 2.128 Å
    solid_bonds = compute_frame_bonds(["C", "C"], np.array([[0.0, 0.0, 0.0], [1.54, 0.0, 0.0]]))
    assert len(solid_bonds) == 1 and solid_bonds[0].status == "solid"

    partial_bonds = compute_frame_bonds(
        ["C", "C"],
        np.array([[0.0, 0.0, 0.0], [1.92, 0.0, 0.0]]),
        ref_orders_p={(0, 1): 1.0},
    )
    assert len(partial_bonds) == 1
    assert partial_bonds[0].status == "partial"
    assert partial_bonds[0].kind == "forming"
    assert 0.0 < partial_bonds[0].strength < 1.0

    no_bonds = compute_frame_bonds(["C", "C"], np.array([[0.0, 0.0, 0.0], [2.40, 0.0, 0.0]]))
    assert no_bonds == []


def test_sn2_ionic_pipeline_sella_hessian_irc_and_delta_solvation():
    cfg = Settings(mlip_backend="mock", generative_ts_model="disabled")
    step = ElementaryStep(
        step_index=1,
        name="Concerted Backside SN2",
        reactant_smiles="CBr.[OH-]",
        product_smiles="CO.[Br-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="water",
        reaction_class="sn2",
        is_ionic=True,
    )
    res = run_simulation_pipeline(step, reaction_name="SN2", cache_key="test_sn2", settings=cfg)

    assert res["solvation_mode"] == "delta_solvation"
    assert res["lane_used"] == "fallback_neb"
    assert res["frequency_report"]["verified_ts"] is True
    assert res["frequency_report"]["imaginary_count"] == 1
    assert res["frequency_report"]["primary_imaginary_cm1"] < -50.0
    assert res["endpoint_check"]["verified"] is True
    assert res["frame_count"] >= 41
    assert len(res["energies_gas_kcal"]) == res["frame_count"]
    assert len(res["energies_solvated_kcal"]) == res["frame_count"]
    # Partial dashed bonds must appear along the transition region
    has_partial = any(b["status"] == "partial" for frame in res["bonds_v2"] for b in frame)
    assert has_partial is True


def test_diels_alder_neutral_pipeline_gas_plus_sp_alpb():
    cfg = Settings(mlip_backend="mock", generative_ts_model="disabled")
    step = ElementaryStep(
        step_index=1,
        name="Concerted [4+2] Cycloaddition",
        reactant_smiles="C=CC=C.C=C",
        product_smiles="C1CC=CCC1",
        total_charge=0,
        spin_multiplicity=1,
        solvent="toluene",
        reaction_class="diels_alder",
        is_ionic=False,
    )
    res = run_simulation_pipeline(step, reaction_name="Diels-Alder", cache_key="test_da", settings=cfg)
    assert res["solvation_mode"] == "gas_plus_sp_alpb"
    assert res["lane_used"] == "fallback_neb"
    assert res["frequency_report"]["verified_ts"] is True
    assert res["frequency_report"]["imaginary_count"] == 1
    assert res["endpoint_check"]["verified"] is True


def test_fast_lane_routing_and_automatic_fallback_on_bad_ts():
    ok, _ = is_fast_lane_eligible(symbols=["H", "C", "N"], total_charge=0, spin_multiplicity=1, is_unimolecular=True)
    assert ok is True
    bad_el, _ = is_fast_lane_eligible(symbols=["H", "C", "Br"], total_charge=0, spin_multiplicity=1, is_unimolecular=True)
    assert bad_el is False
    bad_q, _ = is_fast_lane_eligible(symbols=["H", "C", "O"], total_charge=-1, spin_multiplicity=1, is_unimolecular=True)
    assert bad_q is False

    class GoodMidpointAdapter(GenerativeTSAdapter):
        model_name = "react_ot"

        def predict_ts(self, symbols, r_pos, p_pos, **kwargs):
            return 0.5 * (r_pos + p_pos)

    class FailingMinimumAdapter(GenerativeTSAdapter):
        model_name = "react_ot"

        def predict_ts(self, symbols, r_pos, p_pos, **kwargs):
            # Returns reactant minimum -> Sella converges to minimum (0 imag modes) -> MUST fallback!
            return r_pos.copy()

    cfg = Settings(mlip_backend="mock", generative_ts_model="react_ot")
    step = ElementaryStep(
        step_index=1,
        name="HCN -> HNC",
        reactant_smiles="C#N",
        product_smiles="[C-]#[NH+]",
        total_charge=0,
        spin_multiplicity=1,
        solvent="gas",
        reaction_class="rearrangement",
        is_ionic=False,
    )

    res_fast = run_simulation_pipeline(
        step,
        reaction_name="HCN isomerization",
        cache_key="test_hcn_fast",
        settings=cfg,
        fast_lane_adapter=GoodMidpointAdapter(),
    )
    assert res_fast["lane_used"] == "fast_lane"
    assert res_fast["fast_lane_model"] == "react_ot"
    assert res_fast["frequency_report"]["verified_ts"] is True

    res_fb = run_simulation_pipeline(
        step,
        reaction_name="HCN isomerization",
        cache_key="test_hcn_fb",
        settings=cfg,
        fast_lane_adapter=FailingMinimumAdapter(),
    )
    assert res_fb["lane_used"] == "fallback_neb"
    assert res_fb["fallback_reason"] is not None
    assert "Hessian" in res_fb["fallback_reason"]
    assert res_fb["frequency_report"]["verified_ts"] is True
