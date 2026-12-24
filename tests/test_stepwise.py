"""Unit tests for BondBreak v7.0 Phase 3 stepwise intermediate detector."""

from __future__ import annotations

import json

import pytest

from backend.api.schemas import ElementaryStep
from backend.chem.gatekeeper import validate_reaction_step
from backend.chem.stepwise import detect_stepwise_suggestion

_EXPECTED_TOP_KEYS = {
    "detected",
    "mechanism_type",
    "intermediate_smiles",
    "reason",
    "suggested_steps",
}

_EXPECTED_STEP_KEYS = {
    "step_index",
    "name",
    "description",
    "reactant_smiles",
    "product_smiles",
    "total_charge",
    "spin_multiplicity",
    "solvent",
    "reaction_class",
    "is_ionic",
}


def _assert_valid_suggestion(
    result: dict,
    *,
    expected_mechanism: str,
    expected_charge: int,
    expected_spin: int = 1,
    expected_solvent: str = "water",
) -> None:
    assert set(result.keys()) == _EXPECTED_TOP_KEYS
    # Must be strictly JSON-serializable
    json.dumps(result)

    assert result["detected"] is True
    assert result["mechanism_type"] == expected_mechanism
    assert isinstance(result["intermediate_smiles"], str) and len(result["intermediate_smiles"]) > 0
    assert isinstance(result["reason"], str) and len(result["reason"]) > 10

    steps = result["suggested_steps"]
    assert len(steps) == 2
    assert steps[0]["step_index"] == 1
    assert steps[1]["step_index"] == 2
    assert steps[0]["product_smiles"] == steps[1]["reactant_smiles"]

    for step in steps:
        assert set(step.keys()) == _EXPECTED_STEP_KEYS
        assert step["total_charge"] == expected_charge
        assert step["spin_multiplicity"] == expected_spin
        assert step["solvent"] == expected_solvent.strip().lower()
        # Strict ElementaryStep schema validation (extra="forbid")
        parsed = ElementaryStep.model_validate(step)
        assert parsed.step_index == step["step_index"]
        # Strict RDKit Gatekeeper validation on every proposed elementary step
        report = validate_reaction_step(
            step["reactant_smiles"],
            step["product_smiles"],
            total_charge=step["total_charge"],
            spin_multiplicity=step["spin_multiplicity"],
            raise_on_fail=False,
        )
        assert report.passed is True, f"Step {step['step_index']} failed gatekeeper: {report.error_code} - {report.error_message}"


def _assert_not_detected(result: dict) -> None:
    assert set(result.keys()) == _EXPECTED_TOP_KEYS
    json.dumps(result)
    assert result == {
        "detected": False,
        "mechanism_type": None,
        "intermediate_smiles": None,
        "reason": "",
        "suggested_steps": [],
    }


def test_sn1_tbu_bromide_detected_and_validated():
    res = detect_stepwise_suggestion(
        reactant_smiles="CC(C)(C)Br.[OH-]",
        product_smiles="CC(C)(C)O.[Br-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="Water",
        verified_ts=False,
        ep_verified=False,
        barrier_kcal=42.3,
    )
    _assert_valid_suggestion(res, expected_mechanism="sn1", expected_charge=-1, expected_solvent="water")
    assert res["intermediate_smiles"] == "C[C+](C)C"
    assert "42.3 kcal/mol" in res["reason"]
    assert res["suggested_steps"][0]["is_ionic"] is True
    assert res["suggested_steps"][1]["is_ionic"] is True
    assert res["suggested_steps"][0]["product_smiles"] == "C[C+](C)C.[Br-].[OH-]"
    assert res["suggested_steps"][1]["product_smiles"] == "CC(C)(C)O.[Br-]"


@pytest.mark.parametrize(
    "reactants,products,charge,expected_int_substr",
    [
        ("CC(C)(Cl)CC.[OH-]", "CC(C)(O)CC.[Cl-]", -1, "[C+]"),
        ("CC(Br)c1ccccc1.[OH-]", "CC(O)c1ccccc1.[Br-]", -1, "[CH+]"),
        ("C=CCBr.[OH-]", "C=CCO.[Br-]", -1, "[CH2+]"),
        ("CC(C)(C)Br.O", "CC(C)(C)[OH2+].[Br-]", 0, "C[C+](C)C"),
    ],
)
def test_sn1_smarts_generalization(reactants, products, charge, expected_int_substr):
    res = detect_stepwise_suggestion(
        reactant_smiles=reactants,
        product_smiles=products,
        total_charge=charge,
        spin_multiplicity=1,
        solvent="water",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_valid_suggestion(res, expected_mechanism="sn1", expected_charge=charge)
    assert expected_int_substr in res["intermediate_smiles"]
    # Even neutral solvolysis creates an ionic carbocation/halide pair
    assert res["suggested_steps"][0]["is_ionic"] is True


def test_sn1_primary_halide_not_flagged():
    res = detect_stepwise_suggestion(
        reactant_smiles="CBr.[OH-]",
        product_smiles="CO.[Br-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="acetonitrile",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_not_detected(res)


def test_snar_para_nitro_fluorobenzene_detected_and_validated():
    res = detect_stepwise_suggestion(
        reactant_smiles="O=[N+]([O-])c1ccc(F)cc1.[OH-]",
        product_smiles="O=[N+]([O-])c1ccc(O)cc1.[F-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="dmso",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_valid_suggestion(
        res,
        expected_mechanism="snar_meisenheimer",
        expected_charge=-1,
        expected_solvent="dmso",
    )
    assert "para-NO2" in res["reason"]
    assert res["suggested_steps"][0]["is_ionic"] is True
    assert res["suggested_steps"][1]["product_smiles"] == "O=[N+]([O-])c1ccc(O)cc1.[F-]"


@pytest.mark.parametrize(
    "reactants,products,expected_pos_ewg",
    [
        ("O=[N+]([O-])c1ccccc1F.[OH-]", "O=[N+]([O-])c1ccccc1O.[F-]", "ortho-NO2"),
        ("N#Cc1ccc(F)cc1.C[O-]", "COc1ccc(C#N)cc1.[F-]", "para-CN"),
        ("CC(=O)c1ccc(Cl)cc1.[OH-]", "CC(=O)c1ccc(O)cc1.[Cl-]", "para-C=O"),
    ],
)
def test_snar_ortho_para_ewg_generalization(reactants, products, expected_pos_ewg):
    res = detect_stepwise_suggestion(
        reactant_smiles=reactants,
        product_smiles=products,
        total_charge=-1,
        spin_multiplicity=1,
        solvent="dmso",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_valid_suggestion(
        res,
        expected_mechanism="snar_meisenheimer",
        expected_charge=-1,
        expected_solvent="dmso",
    )
    assert expected_pos_ewg in res["reason"]


def test_snar_meta_ewg_and_unactivated_aryl_halide_not_flagged():
    meta = detect_stepwise_suggestion(
        reactant_smiles="O=[N+]([O-])c1cccc(F)c1.[OH-]",
        product_smiles="O=[N+]([O-])c1cccc(O)c1.[F-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="dmso",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_not_detected(meta)

    unactivated = detect_stepwise_suggestion(
        reactant_smiles="Fc1ccccc1.[OH-]",
        product_smiles="Oc1ccccc1.[F-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="dmso",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_not_detected(unactivated)


@pytest.mark.parametrize(
    "reactants,products",
    [
        ("CC(=O)Cl.[OH-]", "CC(=O)O.[Cl-]"),
        ("CC(=O)OC.[OH-]", "CC(=O)O.C[O-]"),
        ("CC(=O)OC.[OH-]", "CC(=O)[O-].CO"),
        ("CC(=O)N.[OH-]", "CC(=O)O.[NH2-]"),
    ],
)
def test_acyl_substitution_tetrahedral_intermediate(reactants, products):
    res = detect_stepwise_suggestion(
        reactant_smiles=reactants,
        product_smiles=products,
        total_charge=-1,
        spin_multiplicity=1,
        solvent="water",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_valid_suggestion(res, expected_mechanism="acyl_substitution", expected_charge=-1)
    assert "[O-]" in res["intermediate_smiles"]


def test_acyl_alpha_deprotonation_not_flagged():
    res = detect_stepwise_suggestion(
        reactant_smiles="CC(=O)OC.[OH-]",
        product_smiles="[CH2-]C(=O)OC.O",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="water",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_not_detected(res)


def test_verified_concerted_sn2_returns_false():
    res = detect_stepwise_suggestion(
        reactant_smiles="CC(C)(C)Br.[OH-]",
        product_smiles="CC(C)(C)O.[Br-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="water",
        verified_ts=True,
        ep_verified=True,
    )
    _assert_not_detected(res)

    sn2 = detect_stepwise_suggestion(
        reactant_smiles="CBr.[Cl-]",
        product_smiles="CCl.[Br-]",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="acetonitrile",
        verified_ts=True,
        ep_verified=True,
    )
    _assert_not_detected(sn2)


def test_barrierless_returns_false():
    res = detect_stepwise_suggestion(
        reactant_smiles="CC(=O)O.[OH-]",
        product_smiles="CC(=O)[O-].O",
        total_charge=-1,
        spin_multiplicity=1,
        solvent="water",
        is_barrierless=True,
        verified_ts=False,
        ep_verified=False,
    )
    _assert_not_detected(res)


def test_unknown_unverified_reaction_returns_false():
    res = detect_stepwise_suggestion(
        reactant_smiles="C=CC=C.C=C",
        product_smiles="C1CC=CCC1",
        total_charge=0,
        spin_multiplicity=1,
        solvent="gas",
        verified_ts=False,
        ep_verified=False,
    )
    _assert_not_detected(res)


def test_invalid_smiles_and_open_shell_and_unbalanced_return_false():
    _assert_not_detected(
        detect_stepwise_suggestion(
            reactant_smiles="NOT_A_SMILES",
            product_smiles="CO",
            total_charge=0,
            spin_multiplicity=1,
            solvent="gas",
        )
    )
    _assert_not_detected(
        detect_stepwise_suggestion(
            reactant_smiles="CC(C)(C)Br.[OH-]",
            product_smiles="CC(C)(C)O.[Br-]",
            total_charge=-1,
            spin_multiplicity=2,
            solvent="water",
        )
    )
    # Wrong declared charge fails gatekeeper validation -> gracefully skipped
    _assert_not_detected(
        detect_stepwise_suggestion(
            reactant_smiles="CC(C)(C)Br.[OH-]",
            product_smiles="CC(C)(C)O.[Br-]",
            total_charge=0,
            spin_multiplicity=1,
            solvent="water",
        )
    )
