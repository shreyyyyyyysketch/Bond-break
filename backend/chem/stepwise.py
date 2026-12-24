"""BondBreak v7.0 Phase 3 — Automatic stepwise-vs-concerted intermediate detector.

Detects classic stepwise reaction pathways using RDKit substructure/SMARTS matching
and constructs atom-, charge-, and spin-balanced 2-step mechanisms (R -> INT -> P):

1. SN1 via tertiary, benzylic, or allylic carbocation (heterolysis + nucleophilic capture)
2. SNAr via anionic cyclohexadienyl Meisenheimer complex (addition + leaving-group expulsion)
3. Carbonyl acyl substitution via tetrahedral intermediate (addition + tetrahedral collapse)

Every proposed elementary step is strictly validated with
``backend.chem.gatekeeper.validate_reaction_step`` before returning ``detected=True``
so invalid or unbalanced suggestions are never emitted.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from rdkit import Chem

from backend.api.schemas import ElementaryStep
from backend.chem.gatekeeper import validate_reaction_step

# ── Compiled SMARTS patterns ──────────────────────────────────────────────────

# SN1 substrates (ordered by carbocation stability label priority)
_SN1_PATTERNS: list[tuple[str, Chem.Mol]] = [
    ("tertiary", Chem.MolFromSmarts("[C;X4;H0]([#6])([#6])([#6])[Cl,Br,I]")),
    ("benzylic", Chem.MolFromSmarts("[C;X4;H2,H1,H0](c)[Cl,Br,I]")),
    ("allylic", Chem.MolFromSmarts("[C;X4;H2,H1,H0]([C;X3]=[C;X3])[Cl,Br,I]")),
]

# SNAr: aromatic carbon bearing a single-bonded halide leaving group
_SNAR_IPSO_SMARTS = Chem.MolFromSmarts("[c;R]([F,Cl,Br,I;X1;+0])")

# Electron-withdrawing groups directly attached to a ring carbon (ortho/para activating)
_EWG_SMARTS: list[tuple[str, Chem.Mol]] = [
    ("NO2", Chem.MolFromSmarts("[$([N+](=O)[O-]),$([N](=O)=O)]")),
    ("CN", Chem.MolFromSmarts("[CX2]#[NX1]")),
    ("C=O", Chem.MolFromSmarts("[CX3]=[OX1]")),
]

# Carbonyl acyl substitution substrates (deliberately excludes carboxylic acids,
# carboxylates, aldehydes, and ketones so proton transfers / additions do not misfire)
_ACYL_PATTERNS: list[tuple[str, Chem.Mol]] = [
    ("acyl halide", Chem.MolFromSmarts("[C;X3](=[OX1;+0])[F,Cl,Br,I;X1;+0]")),
    ("ester", Chem.MolFromSmarts("[C;X3](=[OX1;+0])[O;X2;H0;+0][#6]")),
    ("amide", Chem.MolFromSmarts("[C;X3](=[OX1;+0])[N;X3;+0]")),
    ("anhydride", Chem.MolFromSmarts("[C;X3](=[OX1;+0])[O;X2;+0][C;X3]=[OX1]")),
]

# Recognized polar nucleophile fragments (anionic and neutral lone-pair donors)
_NUCLEOPHILE_PATTERNS: list[Chem.Mol] = [
    Chem.MolFromSmarts("[OH-;X1]"),
    Chem.MolFromSmarts("[O-;X1][#6]"),
    Chem.MolFromSmarts("[SH-;X1]"),
    Chem.MolFromSmarts("[S-;X1][#6]"),
    Chem.MolFromSmarts("[N-;X2]"),
    Chem.MolFromSmarts("[F-,Cl-,Br-,I-]"),
    Chem.MolFromSmarts("[C-;X1]#[NX1]"),
    Chem.MolFromSmarts("[OX2H2;+0]"),
    Chem.MolFromSmarts("[OX2H1;+0][#6]"),
    Chem.MolFromSmarts("[NX3;+0;H3,H2,H1,H0]"),
]

_HALIDE_SYMBOLS = frozenset({"F", "Cl", "Br", "I"})
_HEAVY_HALIDE_SYMBOLS = frozenset({"Cl", "Br", "I"})
_NU_PRIORITY_ANIONS = ("O", "S", "N", "C", "F", "Cl", "Br", "I")


# ── Helpers ───────────────────────────────────────────────────────────────────


def _empty_result() -> dict[str, Any]:
    return {
        "detected": False,
        "mechanism_type": None,
        "intermediate_smiles": None,
        "reason": "",
        "suggested_steps": [],
    }


def _normalize_solvent(solvent: str) -> str:
    s = (solvent or "gas").strip().lower()
    return s or "gas"


def _parse_fragments(smiles: str) -> list[Chem.Mol] | None:
    """Parse dot-separated SMILES fragments, sanitize, and clear atom-map numbers."""
    if not smiles or not isinstance(smiles, str):
        return None
    raw_parts = [p.strip() for p in smiles.replace(" ", "").split(".") if p.strip()]
    if not raw_parts:
        return None
    mols: list[Chem.Mol] = []
    for part in raw_parts:
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            return None
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        mols.append(mol)
    return mols


def _canonical_smiles(mol: Chem.Mol) -> str:
    copy = Chem.Mol(mol)
    for atom in copy.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True)


def _canonical_join(mols: list[Chem.Mol]) -> str:
    parts = sorted(_canonical_smiles(m) for m in mols)
    return ".".join(parts)


def _total_charge(mols: list[Chem.Mol]) -> int:
    return sum(Chem.GetFormalCharge(m) for m in mols)


def _has_charged_fragment(mols: list[Chem.Mol]) -> bool:
    return any(Chem.GetFormalCharge(m) != 0 for m in mols)


def _find_nucleophile_atom(mol: Chem.Mol) -> int | None:
    """Identify the attacking atom index on a candidate nucleophile fragment."""
    if not any(pat is not None and mol.HasSubstructMatch(pat) for pat in _NUCLEOPHILE_PATTERNS):
        return None

    # 1. Prefer a formally negative atom (e.g. OH-, CH3O-, CN-, Cl-, NH2-)
    neg_atoms = [a for a in mol.GetAtoms() if a.GetFormalCharge() < 0]
    if neg_atoms:
        # Exclude negatively charged nitro oxygens or carboxylates if a better site exists
        for sym in _NU_PRIORITY_ANIONS:
            for atom in neg_atoms:
                if atom.GetSymbol() == sym:
                    return atom.GetIdx()
        return neg_atoms[0].GetIdx()

    # 2. Neutral lone-pair donor heteroatom (e.g. H2O, MeOH, NH3, amines)
    if mol.GetNumAtoms() == 1:
        atom = mol.GetAtomWithIdx(0)
        if atom.GetSymbol() in ("O", "N", "S"):
            return 0
    for sym in ("N", "S", "O"):
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == sym and atom.GetFormalCharge() == 0:
                if sym == "O" and atom.GetDegree() <= 2 and all(
                    b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds()
                ):
                    return atom.GetIdx()
                if sym == "S" and atom.GetDegree() <= 2:
                    return atom.GetIdx()
                if sym == "N" and atom.GetDegree() <= 3 and all(
                    b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds()
                ):
                    return atom.GetIdx()
    return None


def _combine_mols(a: Chem.Mol, b: Chem.Mol) -> Chem.Mol:
    return Chem.CombineMols(a, b)


def _validate_and_build_response(
    *,
    mechanism_type: str,
    intermediate_smiles: str,
    reason: str,
    steps: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Strictly validate every step with RDKit Gatekeeper and ElementaryStep schema."""
    if len(steps) != 2:
        return None
    validated_steps: list[dict[str, Any]] = []
    for step in steps:
        report = validate_reaction_step(
            step["reactant_smiles"],
            step["product_smiles"],
            total_charge=step["total_charge"],
            spin_multiplicity=step["spin_multiplicity"],
            raise_on_fail=False,
        )
        if not report.passed:
            return None
        try:
            # Confirm strict compatibility with ElementaryStep (extra="forbid")
            ElementaryStep.model_validate(step)
        except Exception:
            return None
        validated_steps.append(step)

    return {
        "detected": True,
        "mechanism_type": mechanism_type,
        "intermediate_smiles": intermediate_smiles,
        "reason": reason,
        "suggested_steps": validated_steps,
    }


def _barrier_context_note(barrier_kcal: float | None, verified_ts: bool, ep_verified: bool) -> str:
    parts: list[str] = []
    if not verified_ts:
        parts.append("no verified single-TS saddle point was found")
    elif not ep_verified:
        parts.append("IRC endpoints did not match reactant/product")
    if barrier_kcal is not None and barrier_kcal >= 35.0:
        parts.append(f"concerted barrier is elevated ({barrier_kcal:.1f} kcal/mol)")
    if not parts:
        return ""
    return " (" + "; ".join(parts) + ")"


# ── Detector 1: SN1 via carbocation ──────────────────────────────────────────


def _try_sn1(
    r_mols: list[Chem.Mol],
    p_mols: list[Chem.Mol],
    *,
    total_charge: int,
    spin_multiplicity: int,
    solvent: str,
    barrier_kcal: float | None,
    verified_ts: bool,
    ep_verified: bool,
) -> dict[str, Any] | None:
    if len(r_mols) < 2:
        return None

    product_smis = {_canonical_smiles(m) for m in p_mols}

    for sub_idx, sub_mol in enumerate(r_mols):
        match_label: str | None = None
        c_idx = -1
        x_idx = -1
        for label, pat in _SN1_PATTERNS:
            if pat is None:
                continue
            matches = sub_mol.GetSubstructMatches(pat)
            if not matches:
                continue
            for match in matches:
                # Locate the bonded heavy halide inside the matched atoms
                cand_x = None
                cand_c = None
                for idx in match:
                    atom = sub_mol.GetAtomWithIdx(idx)
                    if atom.GetSymbol() in _HEAVY_HALIDE_SYMBOLS and atom.GetDegree() == 1 and atom.GetFormalCharge() == 0:
                        nbrs = atom.GetNeighbors()
                        if len(nbrs) == 1 and nbrs[0].GetSymbol() == "C":
                            cand_x = idx
                            cand_c = nbrs[0].GetIdx()
                            break
                if cand_x is not None and cand_c is not None:
                    match_label = label
                    c_idx = cand_c
                    x_idx = cand_x
                    break
            if match_label is not None:
                break

        if match_label is None:
            continue

        x_sym = sub_mol.GetAtomWithIdx(x_idx).GetSymbol()
        # Require a leaving halide anion (or neutral HX) in products so we confirm substitution/loss
        expected_lg_anion = f"[{x_sym}-]"
        expected_lg_acid = x_sym
        if expected_lg_anion not in product_smis and expected_lg_acid not in product_smis:
            continue

        # Require at least one nucleophile fragment among the remaining reactants
        other_r = [m for i, m in enumerate(r_mols) if i != sub_idx]
        if not any(_find_nucleophile_atom(m) is not None for m in other_r):
            continue

        # Heterolytically cleave the C-X bond using RWMol
        rw = Chem.RWMol(Chem.Mol(sub_mol))
        if rw.GetBondBetweenAtoms(c_idx, x_idx) is None:
            continue
        rw.RemoveBond(c_idx, x_idx)
        c_atom = rw.GetAtomWithIdx(c_idx)
        x_atom = rw.GetAtomWithIdx(x_idx)
        c_atom.SetFormalCharge(c_atom.GetFormalCharge() + 1)
        x_atom.SetFormalCharge(x_atom.GetFormalCharge() - 1)
        try:
            frags = list(Chem.GetMolFrags(rw.GetMol(), asMols=True, sanitizeFrags=True))
        except Exception:
            continue
        if len(frags) != 2:
            continue

        # Identify carbocation intermediate fragment
        carbocation: Chem.Mol | None = None
        for frag in frags:
            if Chem.GetFormalCharge(frag) > 0:
                carbocation = frag
                break
        if carbocation is None:
            continue

        int_smi = _canonical_smiles(carbocation)
        step1_r_smi = _canonical_join(r_mols)
        step1_p_mols = frags + other_r
        step1_p_smi = _canonical_join(step1_p_mols)
        step2_p_smi = _canonical_join(p_mols)

        is_ionic = (
            total_charge != 0
            or _has_charged_fragment(r_mols)
            or _has_charged_fragment(step1_p_mols)
            or _has_charged_fragment(p_mols)
        )
        ctx = _barrier_context_note(barrier_kcal, verified_ts, ep_verified)
        reason = (
            f"Substrate contains a {match_label} C-{x_sym} bond capable of forming the "
            f"stabilized carbocation intermediate ({int_smi}){ctx}. "
            f"Try splitting this reaction into a 2-step SN1 pathway (heterolysis followed by nucleophilic capture)."
        )

        steps = [
            {
                "step_index": 1,
                "name": f"SN1 heterolysis ({x_sym}- departure)",
                "description": (
                    f"Rate-determining C-{x_sym} bond ionization to form the {match_label} "
                    f"carbocation {int_smi} and leaving halide [{x_sym}-]."
                ),
                "reactant_smiles": step1_r_smi,
                "product_smiles": step1_p_smi,
                "total_charge": total_charge,
                "spin_multiplicity": spin_multiplicity,
                "solvent": solvent,
                "reaction_class": "sn1_heterolysis",
                "is_ionic": is_ionic,
            },
            {
                "step_index": 2,
                "name": "Nucleophilic capture of carbocation",
                "description": (
                    f"Nucleophilic trapping of the {match_label} carbocation intermediate "
                    f"{int_smi} to yield the substitution product."
                ),
                "reactant_smiles": step1_p_smi,
                "product_smiles": step2_p_smi,
                "total_charge": total_charge,
                "spin_multiplicity": spin_multiplicity,
                "solvent": solvent,
                "reaction_class": "nucleophilic_capture",
                "is_ionic": is_ionic,
            },
        ]
        result = _validate_and_build_response(
            mechanism_type="sn1",
            intermediate_smiles=int_smi,
            reason=reason,
            steps=steps,
        )
        if result is not None:
            return result

    return None


# ── Detector 2: SNAr via Meisenheimer complex ────────────────────────────────


def _order_six_ring_from(mol: Chem.Mol, ring: tuple[int, ...], start_idx: int) -> list[int] | None:
    """Return cyclic atom ordering [r0, r1, r2, r3, r4, r5] starting at ``start_idx``."""
    if len(ring) != 6 or start_idx not in ring:
        return None
    pos = ring.index(start_idx)
    return list(ring[pos:]) + list(ring[:pos])


def _ring_carbon_ewg_label(mol: Chem.Mol, ring_atom_idx: int, ring_set: set[int]) -> str | None:
    """Return EWG label (NO2, CN, C=O) if an activating group is directly bonded to ``ring_atom_idx``."""
    atom = mol.GetAtomWithIdx(ring_atom_idx)
    for nbr in atom.GetNeighbors():
        if nbr.GetIdx() in ring_set:
            continue
        for label, pat in _EWG_SMARTS:
            if pat is None:
                continue
            for match in mol.GetSubstructMatches(pat):
                if nbr.GetIdx() == match[0]:
                    return label
    return None


def _build_meisenheimer_intermediate(
    sub_mol: Chem.Mol,
    ipso_idx: int,
    ring_ordered: list[int],
    nu_mol: Chem.Mol,
    nu_atom_idx: int,
    target_k: int,
) -> Chem.Mol | None:
    """Build sanitized cyclohexadienyl Meisenheimer complex using RDKit RWMol.

    Ensures bond(r0, r1) is DOUBLE after kekulization, breaks r0=r1, shifts
    conjugated pi bonds up to the ortho/para EWG-bearing carbon ``target_k``
    (in {1, 3, 5}), and places the formal negative charge on ``r[target_k]``.
    """
    sub_copy = Chem.Mol(sub_mol)
    try:
        Chem.Kekulize(sub_copy, clearAromaticFlags=True)
    except Exception:
        return None

    r = list(ring_ordered)
    bond_01 = sub_copy.GetBondBetweenAtoms(r[0], r[1])
    if bond_01 is None:
        return None
    if bond_01.GetBondType() != Chem.BondType.DOUBLE:
        # Reverse ring direction so double bonds sit at (0,1), (2,3), (4,5)
        r = [r[0], r[5], r[4], r[3], r[2], r[1]]
        target_k = 6 - target_k
        bond_01 = sub_copy.GetBondBetweenAtoms(r[0], r[1])
        if bond_01 is None or bond_01.GetBondType() != Chem.BondType.DOUBLE:
            return None

    if target_k not in (1, 3, 5):
        return None

    offset = sub_copy.GetNumAtoms()
    combined = _combine_mols(sub_copy, Chem.Mol(nu_mol))
    rw = Chem.RWMol(combined)

    # Form new C(ipso)-Nu sigma bond and update nucleophile formal charge (+1)
    nu_global = offset + nu_atom_idx
    rw.AddBond(ipso_idx, nu_global, Chem.BondType.SINGLE)
    nu_atom = rw.GetAtomWithIdx(nu_global)
    nu_atom.SetFormalCharge(nu_atom.GetFormalCharge() + 1)

    # Rearrange ring pi system and localize negative charge on EWG-stabilized ring carbon
    b01 = rw.GetBondBetweenAtoms(r[0], r[1])
    if b01 is None:
        return None
    b01.SetBondType(Chem.BondType.SINGLE)

    for j in range(1, target_k, 2):
        b_double = rw.GetBondBetweenAtoms(r[j], r[j + 1])
        b_single = rw.GetBondBetweenAtoms(r[j + 1], r[j + 2])
        if b_double is None or b_single is None:
            return None
        b_double.SetBondType(Chem.BondType.DOUBLE)
        b_single.SetBondType(Chem.BondType.SINGLE)

    c_neg = rw.GetAtomWithIdx(r[target_k])
    c_neg.SetFormalCharge(c_neg.GetFormalCharge() - 1)

    try:
        mol_out = rw.GetMol()
        Chem.SanitizeMol(mol_out)
    except Exception:
        return None
    return mol_out


def _try_snar_meisenheimer(
    r_mols: list[Chem.Mol],
    p_mols: list[Chem.Mol],
    *,
    total_charge: int,
    spin_multiplicity: int,
    solvent: str,
    barrier_kcal: float | None,
    verified_ts: bool,
    ep_verified: bool,
) -> dict[str, Any] | None:
    if len(r_mols) < 2 or _SNAR_IPSO_SMARTS is None:
        return None

    product_smis = {_canonical_smiles(m) for m in p_mols}

    for sub_idx, sub_mol in enumerate(r_mols):
        matches = sub_mol.GetSubstructMatches(_SNAR_IPSO_SMARTS)
        if not matches:
            continue

        ring_info = sub_mol.GetRingInfo()
        atom_rings = ring_info.AtomRings()

        for ipso_idx, lg_idx in matches:
            x_sym = sub_mol.GetAtomWithIdx(lg_idx).GetSymbol()
            if x_sym not in _HALIDE_SYMBOLS:
                continue
            if f"[{x_sym}-]" not in product_smis:
                continue

            # Find a 6-membered aromatic ring containing ipso_idx with an o/p EWG
            selected_ring: list[int] | None = None
            target_k: int | None = None
            ewg_label: str | None = None
            for ring in atom_rings:
                if len(ring) != 6 or ipso_idx not in ring:
                    continue
                if not all(sub_mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                    continue
                ordered = _order_six_ring_from(sub_mol, ring, ipso_idx)
                if ordered is None:
                    continue
                ring_set = set(ordered)
                # Prefer para (k=3), then ortho (k=1, 5); meta (k=2, 4) does NOT activate SNAr
                for k in (3, 1, 5):
                    label = _ring_carbon_ewg_label(sub_mol, ordered[k], ring_set)
                    if label is not None:
                        selected_ring = ordered
                        target_k = k
                        ewg_label = label
                        break
                if selected_ring is not None:
                    break

            if selected_ring is None or target_k is None or ewg_label is None:
                continue

            pos_label = "para" if target_k == 3 else "ortho"

            # Try each non-substrate nucleophile fragment (preferring anionic O/S/N/C donors)
            other_indices = [i for i in range(len(r_mols)) if i != sub_idx]
            other_indices.sort(key=lambda idx: (0 if Chem.GetFormalCharge(r_mols[idx]) < 0 else 1, idx))

            for nu_idx in other_indices:
                nu_mol = r_mols[nu_idx]
                nu_atom_idx = _find_nucleophile_atom(nu_mol)
                if nu_atom_idx is None:
                    continue
                # Avoid fluoride-replacing-fluoride or halide-self-exchange noise if halide is same
                if nu_mol.GetNumAtoms() == 1 and nu_mol.GetAtomWithIdx(0).GetSymbol() == x_sym:
                    continue

                intermediate = _build_meisenheimer_intermediate(
                    sub_mol, ipso_idx, selected_ring, nu_mol, nu_atom_idx, target_k
                )
                if intermediate is None:
                    continue

                spectators = [r_mols[i] for i in range(len(r_mols)) if i not in (sub_idx, nu_idx)]
                int_smi = _canonical_smiles(intermediate)
                step1_r_smi = _canonical_join(r_mols)
                step1_p_mols = [intermediate] + spectators
                step1_p_smi = _canonical_join(step1_p_mols)
                step2_p_smi = _canonical_join(p_mols)

                is_ionic = (
                    total_charge != 0
                    or _has_charged_fragment(r_mols)
                    or _has_charged_fragment(step1_p_mols)
                    or _has_charged_fragment(p_mols)
                )
                ctx = _barrier_context_note(barrier_kcal, verified_ts, ep_verified)
                reason = (
                    f"Electron-deficient aryl halide with a {pos_label}-{ewg_label} group and "
                    f"leaving {x_sym}- typically proceeds via a stepwise SNAr Meisenheimer "
                    f"intermediate ({int_smi}){ctx}. Try splitting into nucleophilic addition "
                    f"followed by leaving-group expulsion."
                )
                steps = [
                    {
                        "step_index": 1,
                        "name": "Meisenheimer complex formation",
                        "description": (
                            f"Nucleophilic ipso attack on the {pos_label}-{ewg_label}-activated "
                            f"aryl halide to form the cyclohexadienyl Meisenheimer intermediate {int_smi}."
                        ),
                        "reactant_smiles": step1_r_smi,
                        "product_smiles": step1_p_smi,
                        "total_charge": total_charge,
                        "spin_multiplicity": spin_multiplicity,
                        "solvent": solvent,
                        "reaction_class": "nucleophilic_addition",
                        "is_ionic": is_ionic,
                    },
                    {
                        "step_index": 2,
                        "name": f"Leaving-group expulsion ({x_sym}-)",
                        "description": (
                            f"Rearomatization of the Meisenheimer intermediate {int_smi} "
                            f"with expulsion of [{x_sym}-] to yield the substituted arene."
                        ),
                        "reactant_smiles": step1_p_smi,
                        "product_smiles": step2_p_smi,
                        "total_charge": total_charge,
                        "spin_multiplicity": spin_multiplicity,
                        "solvent": solvent,
                        "reaction_class": "elimination",
                        "is_ionic": is_ionic,
                    },
                ]
                result = _validate_and_build_response(
                    mechanism_type="snar_meisenheimer",
                    intermediate_smiles=int_smi,
                    reason=reason,
                    steps=steps,
                )
                if result is not None:
                    return result

    return None


# ── Detector 3: Carbonyl acyl substitution via tetrahedral intermediate ──────


def _build_tetrahedral_intermediate(
    sub_mol: Chem.Mol,
    c_idx: int,
    o_idx: int,
    nu_mol: Chem.Mol,
    nu_atom_idx: int,
) -> Chem.Mol | None:
    """Build sanitized tetrahedral intermediate from acyl C=O + nucleophile."""
    offset = sub_mol.GetNumAtoms()
    combined = _combine_mols(Chem.Mol(sub_mol), Chem.Mol(nu_mol))
    rw = Chem.RWMol(combined)

    co_bond = rw.GetBondBetweenAtoms(c_idx, o_idx)
    if co_bond is None or co_bond.GetBondType() != Chem.BondType.DOUBLE:
        return None
    co_bond.SetBondType(Chem.BondType.SINGLE)
    o_atom = rw.GetAtomWithIdx(o_idx)
    o_atom.SetFormalCharge(o_atom.GetFormalCharge() - 1)

    nu_global = offset + nu_atom_idx
    rw.AddBond(c_idx, nu_global, Chem.BondType.SINGLE)
    nu_atom = rw.GetAtomWithIdx(nu_global)
    nu_atom.SetFormalCharge(nu_atom.GetFormalCharge() + 1)

    try:
        mol_out = rw.GetMol()
        Chem.SanitizeMol(mol_out)
    except Exception:
        return None
    return mol_out


def _leaving_group_departed(
    sub_mol: Chem.Mol,
    c_idx: int,
    lg_idx: int,
    p_mols: list[Chem.Mol],
    acyl_pattern: Chem.Mol,
) -> bool:
    """Confirm the acyl leaving group actually left rather than undergoing deprotonation."""
    lg_atom = sub_mol.GetAtomWithIdx(lg_idx)
    lg_sym = lg_atom.GetSymbol()
    p_smis = {_canonical_smiles(m) for m in p_mols}

    # For halides, look directly for departed halide anion or HX
    if lg_sym in _HALIDE_SYMBOLS:
        return f"[{lg_sym}-]" in p_smis or lg_sym in p_smis

    # For esters/amides/anhydrides, require the exact reactant acyl fragment not to remain
    # intact as the same SMILES in products.
    sub_smi = _canonical_smiles(sub_mol)
    if sub_smi in p_smis:
        return False

    # If the acyl-LG motif disappeared (e.g. hydrolysis to acid/carboxylate), LG definitely left.
    r_matches = len(sub_mol.GetSubstructMatches(acyl_pattern))
    p_matches = sum(len(pm.GetSubstructMatches(acyl_pattern)) for pm in p_mols)
    if p_matches < r_matches:
        return True

    # For transesterification/amidation (where acyl motif count stays equal), confirm a
    # separate non-acyl product fragment matches the cleaved leaving-group heavy-atom formula.
    rw = Chem.RWMol(Chem.Mol(sub_mol))
    if rw.GetBondBetweenAtoms(c_idx, lg_idx) is None:
        return False
    rw.RemoveBond(c_idx, lg_idx)
    try:
        frag_indices = Chem.GetMolFrags(rw.GetMol(), asMols=False)
    except Exception:
        return False
    lg_frag = next((idxs for idxs in frag_indices if lg_idx in idxs), None)
    if lg_frag is None:
        return False
    lg_heavy = Counter(sub_mol.GetAtomWithIdx(i).GetSymbol() for i in lg_frag)

    return any(
        not pm.HasSubstructMatch(acyl_pattern)
        and Counter(a.GetSymbol() for a in pm.GetAtoms()) == lg_heavy
        for pm in p_mols
    )


def _try_acyl_substitution(
    r_mols: list[Chem.Mol],
    p_mols: list[Chem.Mol],
    *,
    total_charge: int,
    spin_multiplicity: int,
    solvent: str,
    barrier_kcal: float | None,
    verified_ts: bool,
    ep_verified: bool,
) -> dict[str, Any] | None:
    if len(r_mols) < 2:
        return None

    for sub_idx, sub_mol in enumerate(r_mols):
        for acyl_label, pat in _ACYL_PATTERNS:
            if pat is None:
                continue
            matches = sub_mol.GetSubstructMatches(pat)
            if not matches:
                continue

            for match in matches:
                c_idx, o_idx, lg_idx = match[0], match[1], match[2]
                if not _leaving_group_departed(sub_mol, c_idx, lg_idx, p_mols, pat):
                    continue

                lg_sym = sub_mol.GetAtomWithIdx(lg_idx).GetSymbol()
                other_indices = [i for i in range(len(r_mols)) if i != sub_idx]
                other_indices.sort(
                    key=lambda idx: (0 if Chem.GetFormalCharge(r_mols[idx]) < 0 else 1, idx)
                )

                for nu_idx in other_indices:
                    nu_mol = r_mols[nu_idx]
                    nu_atom_idx = _find_nucleophile_atom(nu_mol)
                    if nu_atom_idx is None:
                        continue
                    # Do not propose self-exchange of an identical halide ion
                    if (
                        lg_sym in _HALIDE_SYMBOLS
                        and nu_mol.GetNumAtoms() == 1
                        and nu_mol.GetAtomWithIdx(0).GetSymbol() == lg_sym
                    ):
                        continue

                    intermediate = _build_tetrahedral_intermediate(
                        sub_mol, c_idx, o_idx, nu_mol, nu_atom_idx
                    )
                    if intermediate is None:
                        continue

                    spectators = [r_mols[i] for i in range(len(r_mols)) if i not in (sub_idx, nu_idx)]
                    int_smi = _canonical_smiles(intermediate)
                    step1_r_smi = _canonical_join(r_mols)
                    step1_p_mols = [intermediate] + spectators
                    step1_p_smi = _canonical_join(step1_p_mols)
                    step2_p_smi = _canonical_join(p_mols)

                    is_ionic = (
                        total_charge != 0
                        or _has_charged_fragment(r_mols)
                        or _has_charged_fragment(step1_p_mols)
                        or _has_charged_fragment(p_mols)
                    )
                    ctx = _barrier_context_note(barrier_kcal, verified_ts, ep_verified)
                    reason = (
                        f"Carbonyl substitution on this {acyl_label} normally proceeds through a "
                        f"stepwise tetrahedral intermediate ({int_smi}){ctx}. Try splitting into "
                        f"nucleophilic acyl addition followed by tetrahedral collapse."
                    )
                    steps = [
                        {
                            "step_index": 1,
                            "name": "Nucleophilic addition (tetrahedral intermediate)",
                            "description": (
                                f"Attack on the {acyl_label} carbonyl carbon to generate the "
                                f"tetrahedral intermediate {int_smi}."
                            ),
                            "reactant_smiles": step1_r_smi,
                            "product_smiles": step1_p_smi,
                            "total_charge": total_charge,
                            "spin_multiplicity": spin_multiplicity,
                            "solvent": solvent,
                            "reaction_class": "nucleophilic_addition",
                            "is_ionic": is_ionic,
                        },
                        {
                            "step_index": 2,
                            "name": "Tetrahedral intermediate collapse",
                            "description": (
                                f"Collapse of {int_smi} with C=O reformation and expulsion "
                                f"of the leaving group to afford the acyl product."
                            ),
                            "reactant_smiles": step1_p_smi,
                            "product_smiles": step2_p_smi,
                            "total_charge": total_charge,
                            "spin_multiplicity": spin_multiplicity,
                            "solvent": solvent,
                            "reaction_class": "elimination",
                            "is_ionic": is_ionic,
                        },
                    ]
                    result = _validate_and_build_response(
                        mechanism_type="acyl_substitution",
                        intermediate_smiles=int_smi,
                        reason=reason,
                        steps=steps,
                    )
                    if result is not None:
                        return result

    return None


# ── Public API ────────────────────────────────────────────────────────────────


def detect_stepwise_suggestion(
    *,
    reactant_smiles: str,
    product_smiles: str,
    total_charge: int,
    spin_multiplicity: int,
    solvent: str,
    reaction_class: str = "",
    is_barrierless: bool = False,
    verified_ts: bool = False,
    ep_verified: bool = False,
    barrier_kcal: float | None = None,
) -> dict[str, Any]:
    """Detect whether a failed/unverified single-step reaction likely proceeds stepwise.

    Returns a JSON-serializable dict matching ``StepwiseSuggestion``. When
    ``detected`` is ``True``, every step in ``suggested_steps`` has already passed
    ``validate_reaction_step`` and ``ElementaryStep`` schema validation.
    """
    _ = reaction_class  # retained for explicit caller contract / future routing

    if is_barrierless or (verified_ts and ep_verified):
        return _empty_result()

    # The stepwise templates below are closed-shell polar mechanisms.
    if spin_multiplicity != 1:
        return _empty_result()

    r_mols = _parse_fragments(reactant_smiles)
    p_mols = _parse_fragments(product_smiles)
    if not r_mols or not p_mols:
        return _empty_result()

    norm_solvent = _normalize_solvent(solvent)

    for detector in (_try_sn1, _try_snar_meisenheimer, _try_acyl_substitution):
        suggestion = detector(
            r_mols,
            p_mols,
            total_charge=total_charge,
            spin_multiplicity=spin_multiplicity,
            solvent=norm_solvent,
            barrier_kcal=barrier_kcal,
            verified_ts=verified_ts,
            ep_verified=ep_verified,
        )
        if suggestion is not None:
            return suggestion

    return _empty_result()
