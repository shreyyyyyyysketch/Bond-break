"""Tests for strict zero-GPU RDKit Gatekeeper and canonical SHA-256 cache keys."""

from __future__ import annotations

import pytest

from backend.api.cache import build_canonical_cache_key
from backend.chem.gatekeeper import GatekeeperError, validate_reaction_step


def test_valid_sn2_ionic_passes_under_50ms():
    report = validate_reaction_step("CBr.[OH-]", "CO.[Br-]", total_charge=-1, spin_multiplicity=1)
    assert report.passed is True
    assert report.total_charge == -1
    assert report.is_bimolecular is True
    assert report.estimated_bonds_changed == 2
    assert report.elapsed_ms < 50.0


def test_valid_diels_alder_neutral_passes():
    report = validate_reaction_step("C=CC=C.C=C", "C1CC=CCC1", total_charge=0, spin_multiplicity=1)
    assert report.passed is True
    assert report.is_bimolecular is True
    assert report.estimated_bonds_changed <= 4
    assert report.elapsed_ms < 50.0


def test_valid_open_shell_triplet_passes():
    report = validate_reaction_step("C.O=O", "[CH3].O[O]", total_charge=0, spin_multiplicity=3)
    assert report.passed is True
    assert report.spin_multiplicity == 3


def test_reject_atom_conservation_violation():
    report = validate_reaction_step("CBr.[OH-]", "CO", total_charge=-1, spin_multiplicity=1)
    assert report.passed is False
    assert report.error_code == "ATOM_CONSERVATION_VIOLATION"


def test_reject_charge_conservation_violation():
    report = validate_reaction_step("CBr.[OH-]", "CO.[Br]", total_charge=-1, spin_multiplicity=1)
    assert report.passed is False
    assert report.error_code in ("CHARGE_CONSERVATION_VIOLATION", "ATOM_CONSERVATION_VIOLATION")


def test_reject_declared_charge_mismatch():
    report = validate_reaction_step("CBr.[OH-]", "CO.[Br-]", total_charge=0, spin_multiplicity=1)
    assert report.passed is False
    assert report.error_code == "DECLARED_CHARGE_MISMATCH"


def test_reject_electron_parity_violation():
    # Even electrons (SN2) cannot be a doublet (mult=2)
    report = validate_reaction_step("CBr.[OH-]", "CO.[Br-]", total_charge=-1, spin_multiplicity=2)
    assert report.passed is False
    assert report.error_code == "ELECTRON_PARITY_VIOLATION"

    # Odd electrons (methyl radical) cannot be a singlet (mult=1)
    report2 = validate_reaction_step("[CH3].O", "C.[OH]", total_charge=0, spin_multiplicity=1)
    assert report2.passed is False
    assert report2.error_code == "ELECTRON_PARITY_VIOLATION"


def test_reject_exceeds_60_atoms():
    # C20H42 has 62 atoms (> 60 limit)
    alkane_a = "C" * 20
    alkane_b = "CC" + "C" * 18  # different connectivity
    # Use constitutional isomer: linear C20 vs branched C20 (62 atoms each)
    branched = "CC(C)" + "C" * 17
    report = validate_reaction_step(alkane_a, branched, total_charge=0, spin_multiplicity=1)
    assert report.passed is False
    assert report.error_code == "MAX_ATOMS_EXCEEDED"


def test_reject_exceeds_30_heavy_atoms():
    # 31-carbon ring/alkyne chain (> 30 heavy atoms, <= 60 total atoms via polyyne)
    r = "C#C" * 15 + "C"   # 31 carbons, only 2 hydrogens = 33 atoms!
    p = "C" + "C#C" * 15   # shift terminal hydrogen
    p_iso = "C#C" * 14 + "C=C=C"  # 31 carbons, 2 hydrogens -> constitutional isomer
    report = validate_reaction_step(r, p_iso, total_charge=0, spin_multiplicity=1)
    assert report.passed is False
    assert report.error_code == "MAX_HEAVY_ATOMS_EXCEEDED"


def test_reject_unsupported_element():
    report = validate_reaction_step("[Au+].[Cl-]", "[Au]Cl", total_charge=0, spin_multiplicity=1)
    assert report.passed is False
    assert report.error_code == "UNSUPPORTED_ELEMENT"


def test_reject_more_than_4_bonds_changed():
    # Full methane combustion: CH4 + 2 O2 -> CO2 + 2 H2O (12 sigma bond changes!)
    with pytest.raises(GatekeeperError) as exc_info:
        validate_reaction_step(
            "C.O=O.O=O",
            "O=C=O.O.O",
            total_charge=0,
            spin_multiplicity=1,
            raise_on_fail=True,
        )
    assert exc_info.value.error_code == "TOO_MANY_BONDS_CHANGED"


def test_reject_invalid_and_identity_smiles():
    bad = validate_reaction_step("NOT_A_SMILES", "C", total_charge=0, spin_multiplicity=1)
    assert bad.passed is False
    assert bad.error_code == "INVALID_REACTANT_SMILES"

    same = validate_reaction_step("CCO", "OCC", total_charge=0, spin_multiplicity=1)
    assert same.passed is False
    assert same.error_code == "IDENTITY_REACTION"


def test_canonical_cache_key_order_solvent_and_version_invariants():
    k1, pre1 = build_canonical_cache_key("CC=O.[OH-]", "O.[CH2-]C=O", -1, 1, "water", "6.1.0")
    k2, pre2 = build_canonical_cache_key("[OH-].O=CC", "[CH2-]C=O.O", -1, 1, "WATER", "6.1.0")
    # Atom-mapped equivalent must hash identically
    k3, _ = build_canonical_cache_key("[CH3:1][CH:2]=[O:3].[OH-:4]", "[OH2:4].[CH2-:1][CH:2]=[O:3]", -1, 1, "water", "6.1.0")
    assert k1 == k2 == k3
    assert pre1 == pre2
    assert len(k1) == 64

    # Different solvent or pipeline version MUST change cache key
    k_dmso, _ = build_canonical_cache_key("CC=O.[OH-]", "O.[CH2-]C=O", -1, 1, "dmso", "6.1.0")
    k_ver, _ = build_canonical_cache_key("CC=O.[OH-]", "O.[CH2-]C=O", -1, 1, "water", "6.2.0")
    assert k1 != k_dmso
    assert k1 != k_ver
