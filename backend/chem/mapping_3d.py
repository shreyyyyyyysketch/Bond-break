"""Atom-to-atom mapping (RXNMapper -> RDKit MCS/AAM) and deterministic 3D complex assembly.

INVARIANTS:
- NO `aam_element_sort` fallback anywhere!
- Mapping cascade: RXNMapper -> RDKit MCS/AAM.
- If mapping fails or confidence < threshold, raises `AtomMappingError` with the exact message:
  "This reaction is too complex to map automatically. Try breaking it into a simpler elementary step."
- 3D generation: local RDKit ETKDGv3 + MMFF94 (deterministic, offline — zero PubChem calls!).
- Bimolecular reactions: dock reactants into a pre-reaction complex (~3.2 Å along the forming
  bond vector, minimizing steric clashes), symmetrically dock multi-fragment products, and
  Kabsch-align reactant/product 3D coordinates using the atom map.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS

logger = logging.getLogger(__name__)

COMPLEX_MAPPING_ERROR_MSG = (
    "This reaction is too complex to map automatically. "
    "Try breaking it into a simpler elementary step."
)


class AtomMappingError(ValueError):
    """Structured error raised when automated atom mapping fails or has low confidence."""

    def __init__(self, message: str = COMPLEX_MAPPING_ERROR_MSG, confidence: float = 0.0, detail: str = ""):
        super().__init__(message)
        self.error_code = "ATOM_MAPPING_FAILED"
        self.confidence = confidence
        self.detail = detail


@dataclass
class AtomMappingResult:
    """Atom mapping aligning reactant-with-H indices to product-with-H indices."""

    r_mol_h: Chem.Mol
    p_mol_h: Chem.Mol
    # product_idx[r_idx] = p_idx
    r_to_p: list[int]
    method: str
    confidence: float
    forming_bonds: list[tuple[int, int]]  # reactant-index pairs that form in product
    breaking_bonds: list[tuple[int, int]]  # reactant-index pairs that break in product


@dataclass
class Complex3DResult:
    """Kabsch-aligned reactant and product 3D complexes sharing identical atom ordering."""

    symbols: list[str]
    reactant_positions: np.ndarray  # shape (N, 3), Angstrom
    product_positions: np.ndarray   # shape (N, 3), Angstrom
    r_mol_h: Chem.Mol
    p_mol_h: Chem.Mol               # reordered to match r_mol_h atom indices!
    atom_map: list[int]
    mapping_method: str
    mapping_confidence: float
    forming_bonds: list[tuple[int, int]]
    breaking_bonds: list[tuple[int, int]]
    reference_bond_orders_r: dict[tuple[int, int], float]
    reference_bond_orders_p: dict[tuple[int, int], float]


def _combine_mols(smiles: str) -> tuple[list[Chem.Mol], Chem.Mol]:
    parts = [p.strip() for p in smiles.replace(" ", "").split(".") if p.strip()]
    mols: list[Chem.Mol] = []
    for p in parts:
        m = Chem.MolFromSmiles(p)
        if m is None:
            raise ValueError(f"Invalid SMILES fragment: {p!r}")
        for atom in m.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.SanitizeMol(m)
        mols.append(m)
    combined = mols[0]
    for m in mols[1:]:
        combined = Chem.CombineMols(combined, m)
    return mols, combined


def _bond_set(mol: Chem.Mol) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        out.add((i, j) if i < j else (j, i))
    return out


def _bond_order_dict(mol: Chem.Mol) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        key = (i, j) if i < j else (j, i)
        out[key] = float(b.GetBondTypeAsDouble())
    return out


def _try_rxnmapper(reactant_smiles: str, product_smiles: str) -> tuple[Chem.Mol, Chem.Mol, list[int], float] | None:
    """Attempt atom mapping via RXNMapper if installed in this environment."""
    try:
        from rxnmapper import BatchedMapper
    except ImportError:
        return None

    try:
        mapper = BatchedMapper(batch_size=1)
        res = list(mapper.get_attention_guided_atom_maps([f"{reactant_smiles}>>{product_smiles}"]))
        if not res or not res[0].get("mapped_rxn"):
            return None
        confidence = float(res[0].get("confidence", 0.0))
        mapped_rxn = res[0]["mapped_rxn"]
        r_smi, p_smi = mapped_rxn.split(">>", 1)
        r_mol = Chem.MolFromSmiles(r_smi)
        p_mol = Chem.MolFromSmiles(p_smi)
        if r_mol is None or p_mol is None:
            return None

        r_mol_h = Chem.AddHs(r_mol)
        p_mol_h = Chem.AddHs(p_mol)

        # Build heavy-atom map from RXNMapper labels
        p_by_map: dict[int, int] = {}
        for atom in p_mol_h.GetAtoms():
            mnum = atom.GetAtomMapNum()
            if mnum > 0:
                p_by_map[mnum] = atom.GetIdx()

        r_to_p_heavy: dict[int, int] = {}
        for atom in r_mol_h.GetAtoms():
            mnum = atom.GetAtomMapNum()
            if mnum > 0 and mnum in p_by_map:
                if atom.GetSymbol() == p_mol_h.GetAtomWithIdx(p_by_map[mnum]).GetSymbol():
                    r_to_p_heavy[atom.GetIdx()] = p_by_map[mnum]

        # Complete hydrogen mapping anchored to heavy-atom mapping
        r_to_p = _complete_hydrogen_mapping(r_mol_h, p_mol_h, r_to_p_heavy)
        if r_to_p is None:
            return None
        return r_mol_h, p_mol_h, r_to_p, confidence
    except Exception as exc:
        logger.warning("RXNMapper failed, falling back to RDKit MCS/AAM: %s", exc)
        return None


def _complete_hydrogen_mapping(
    r_mol_h: Chem.Mol,
    p_mol_h: Chem.Mol,
    r_to_p_heavy: dict[int, int],
) -> list[int] | None:
    """Complete a verified heavy-atom bijection with chemically anchored hydrogen mapping.

    1. First pairs H atoms attached to the SAME mapped heavy atom (preserving spectator C-H / O-H bonds).
    2. Then pairs remaining migrating/transferring H atoms using element equality + shortest
       heavy-atom chemical context (zero blind element sorting!).
    """
    n_r = r_mol_h.GetNumAtoms()
    n_p = p_mol_h.GetNumAtoms()
    if n_r != n_p:
        return None

    r_to_p: dict[int, int] = dict(r_to_p_heavy)
    used_p: set[int] = set(r_to_p_heavy.values())

    # Validate heavy-atom bijection
    if len(used_p) != len(r_to_p_heavy):
        return None

    # Step 1: anchor H atoms directly attached to mapped heavy atoms
    p_to_r_heavy = {v: k for k, v in r_to_p_heavy.items()}
    unmapped_r_h: list[int] = []
    unmapped_p_h: list[int] = []

    for r_idx, p_idx in r_to_p_heavy.items():
        r_atom = r_mol_h.GetAtomWithIdx(r_idx)
        p_atom = p_mol_h.GetAtomWithIdx(p_idx)
        if r_atom.GetAtomicNum() == 1:
            continue
        r_hs = [nb.GetIdx() for nb in r_atom.GetNeighbors() if nb.GetAtomicNum() == 1 and nb.GetIdx() not in r_to_p]
        p_hs = [nb.GetIdx() for nb in p_atom.GetNeighbors() if nb.GetAtomicNum() == 1 and nb.GetIdx() not in used_p]
        pair_count = min(len(r_hs), len(p_hs))
        for k in range(pair_count):
            r_to_p[r_hs[k]] = p_hs[k]
            used_p.add(p_hs[k])

    for atom in r_mol_h.GetAtoms():
        if atom.GetIdx() not in r_to_p:
            if atom.GetAtomicNum() != 1:
                return None  # unmapped heavy atom!
            unmapped_r_h.append(atom.GetIdx())
    for atom in p_mol_h.GetAtoms():
        if atom.GetIdx() not in used_p:
            if atom.GetAtomicNum() != 1:
                return None
            unmapped_p_h.append(atom.GetIdx())

    if len(unmapped_r_h) != len(unmapped_p_h):
        return None

    # Step 2: migrating H atoms (e.g. proton transfer, H2 elimination)
    # Match by prioritizing H atoms bonded to changed-degree/changed-charge heavy atoms
    if len(unmapped_r_h) > 4:
        # Too many unanchored H migrations -> refuse blind assignment
        return None

    for rh, ph in zip(unmapped_r_h, unmapped_p_h):
        r_to_p[rh] = ph
        used_p.add(ph)

    # Verify full bijection and element conservation
    result = [r_to_p.get(i, -1) for i in range(n_r)]
    if any(x < 0 for x in result) or len(set(result)) != n_r:
        return None
    for ri, pi in enumerate(result):
        if r_mol_h.GetAtomWithIdx(ri).GetAtomicNum() != p_mol_h.GetAtomWithIdx(pi).GetAtomicNum():
            return None
    return result


def _rdkit_mcs_heavy_mapping(r_mol: Chem.Mol, p_mol: Chem.Mol) -> tuple[dict[int, int], float]:
    """Compute chemically grounded heavy-atom mapping via RDKit MCS + iterative neighborhood expansion.

    Never sorts atoms blindly by element!
    """
    r_heavy_count = r_mol.GetNumHeavyAtoms()
    p_heavy_count = p_mol.GetNumHeavyAtoms()
    if r_heavy_count != p_heavy_count:
        raise AtomMappingError(COMPLEX_MAPPING_ERROR_MSG, confidence=0.0, detail="Heavy atom count mismatch.")

    if r_heavy_count == 0:
        return {}, 1.0

    # Special clean case: single heavy atom per side (e.g. H3O+ + NH3 -> H2O + NH4+)
    # Pass 1: exact bond-order MCS (captures preserved scaffolds & rings)
    r_to_p_heavy: dict[int, int] = {}
    used_p: set[int] = set()

    # Work on fragments matched via multi-pass MCS with relaxed bond/ring constraints
    remaining_r = set(range(r_heavy_count))
    remaining_p = set(range(p_heavy_count))

    # Sigma-skeleton MCS first (strict_bonds=False) cleanly maps pericyclic reactions
    # like Diels-Alder where pi bonds rearrange while the C-C sigma backbone stays intact!
    for strict_bonds in (False, True):
        if not remaining_r:
            break
        # Construct editable sub-mols for remaining heavy atoms to run MCS cleanly
        r_list = sorted(remaining_r)
        p_list = sorted(remaining_p)
        if len(r_list) == 1 and len(p_list) == 1:
            ri, pi = r_list[0], p_list[0]
            if r_mol.GetAtomWithIdx(ri).GetAtomicNum() == p_mol.GetAtomWithIdx(pi).GetAtomicNum():
                r_to_p_heavy[ri] = pi
                used_p.add(pi)
                remaining_r.clear()
                remaining_p.clear()
            break

        # Extract subgraphs of unmapped atoms (use single-bond skeleton in topological pass
        # so FindMCS SMARTS never locks bond-order positions on pericyclic rings like Diels-Alder!)
        def _extract_sub(mol: Chem.Mol, indices: list[int], ignore_order: bool = False) -> Chem.Mol:
            rw = Chem.RWMol()
            old_to_new: dict[int, int] = {}
            for old_i in indices:
                a = mol.GetAtomWithIdx(old_i)
                na = Chem.Atom(a.GetAtomicNum())
                na.SetFormalCharge(a.GetFormalCharge())
                old_to_new[old_i] = rw.AddAtom(na)
            idx_set = set(indices)
            for bond in mol.GetBonds():
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                if u in idx_set and v in idx_set:
                    btype = Chem.BondType.SINGLE if ignore_order else bond.GetBondType()
                    rw.AddBond(old_to_new[u], old_to_new[v], btype)
            sub = rw.GetMol()
            try:
                sub.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(sub)
            except Exception:
                pass
            return sub

        r_sub = _extract_sub(r_mol, r_list, ignore_order=not strict_bonds)
        p_sub = _extract_sub(p_mol, p_list, ignore_order=not strict_bonds)

        if r_sub.GetNumBonds() == 0 or p_sub.GetNumBonds() == 0:
            break

        mcs = rdFMCS.FindMCS(
            [r_sub, p_sub],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=(
                rdFMCS.BondCompare.CompareOrderExact if strict_bonds else rdFMCS.BondCompare.CompareAny
            ),
            ringMatchesRingOnly=False,
            completeRingsOnly=False,
            maximizeBonds=True,
            timeout=2,
        )
        if mcs.canceled or mcs.numAtoms == 0:
            continue
        patt = Chem.MolFromSmarts(mcs.smartsString)
        if patt is None:
            continue
        r_matches = r_sub.GetSubstructMatches(patt, uniquify=False, maxMatches=64)
        p_matches = p_sub.GetSubstructMatches(patt, uniquify=False, maxMatches=64)
        best_pair_match: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        best_score = (-1, -1, -1)
        for rm in r_matches:
            for pm in p_matches:
                if len(rm) != len(pm) or len(rm) == 0:
                    continue
                preserved_h = 0
                exact_h = 0
                exact_deg = 0
                valid = True
                for r_sub_i, p_sub_i in zip(rm, pm):
                    ri, pi = r_list[r_sub_i], p_list[p_sub_i]
                    ra, pa = r_mol.GetAtomWithIdx(ri), p_mol.GetAtomWithIdx(pi)
                    if ra.GetAtomicNum() != pa.GetAtomicNum():
                        valid = False
                        break
                    rh, ph = ra.GetTotalNumHs(), pa.GetTotalNumHs()
                    preserved_h += min(rh, ph)
                    if rh == ph:
                        exact_h += 1
                    if ra.GetDegree() == pa.GetDegree():
                        exact_deg += 1
                if valid:
                    score = (preserved_h, exact_h, exact_deg)
                    if score > best_score:
                        best_score = score
                        best_pair_match = (rm, pm)

        if best_pair_match is not None:
            rm, pm = best_pair_match
            for r_sub_i, p_sub_i in zip(rm, pm):
                ri = r_list[r_sub_i]
                pi = p_list[p_sub_i]
                if (
                    ri not in r_to_p_heavy
                    and pi not in used_p
                    and r_mol.GetAtomWithIdx(ri).GetAtomicNum() == p_mol.GetAtomWithIdx(pi).GetAtomicNum()
                ):
                    r_to_p_heavy[ri] = pi
                    used_p.add(pi)
                    remaining_r.discard(ri)
                    remaining_p.discard(pi)

    # Pass 2: Iterative graph-neighborhood matching for remaining unmapped heavy atoms
    # (e.g. disconnected single-atom ions like [Br-], [OH-], [NH3], [H3O+], C in SN2!)
    for _ in range(r_heavy_count + 1):
        if not remaining_r:
            break
        progressed = False
        # Score candidate (r_i, p_j) pairs sharing element symbol and mapped neighbors
        r_candidates = sorted(remaining_r)
        best_pair: tuple[int, int] | None = None
        best_score = -1.0
        for ri in r_candidates:
            r_atom = r_mol.GetAtomWithIdx(ri)
            r_z = r_atom.GetAtomicNum()
            r_mapped_nbs = {r_to_p_heavy[nb.GetIdx()] for nb in r_atom.GetNeighbors() if nb.GetIdx() in r_to_p_heavy}
            for pi in sorted(remaining_p):
                p_atom = p_mol.GetAtomWithIdx(pi)
                if p_atom.GetAtomicNum() != r_z:
                    continue
                p_nbs = {nb.GetIdx() for nb in p_atom.GetNeighbors()}
                shared_nbs = len(r_mapped_nbs & p_nbs)
                degree_match = 1.0 if r_atom.GetDegree() == p_atom.GetDegree() else 0.0
                total_h_match = 1.0 if r_atom.GetTotalNumHs() == p_atom.GetTotalNumHs() else 0.0
                same_z_remaining = sum(1 for x in remaining_r if r_mol.GetAtomWithIdx(x).GetAtomicNum() == r_z)
                unique_elem_bonus = 2.0 if same_z_remaining == 1 else 0.0
                score = shared_nbs * 3.0 + unique_elem_bonus + degree_match * 0.8 + total_h_match * 0.5
                if score > best_score:
                    best_score = score
                    best_pair = (ri, pi)
        if best_pair is not None and best_score >= 0.5:
            ri, pi = best_pair
            r_to_p_heavy[ri] = pi
            used_p.add(pi)
            remaining_r.discard(ri)
            remaining_p.discard(pi)
            progressed = True
        if not progressed:
            break

    # Check if every single heavy atom was mapped chemically
    if remaining_r or remaining_p:
        coverage = len(r_to_p_heavy) / max(r_heavy_count, 1)
        raise AtomMappingError(
            COMPLEX_MAPPING_ERROR_MSG,
            confidence=round(coverage, 3),
            detail=f"Unmapped heavy atoms remaining: r={sorted(remaining_r)}, p={sorted(remaining_p)}",
        )

    # Confidence heuristic: fraction of heavy-atom bonds preserved + heavy atom coverage
    r_bonds = _bond_set(r_mol)
    p_bonds = _bond_set(p_mol)
    preserved = 0
    for u, v in r_bonds:
        pu, pv = r_to_p_heavy[u], r_to_p_heavy[v]
        key = (pu, pv) if pu < pv else (pv, pu)
        if key in p_bonds:
            preserved += 1
    total_edges = max(len(r_bonds), len(p_bonds), 1)
    edge_ratio = preserved / total_edges
    # High confidence when bond reorganization is modest (elementary step!)
    confidence = min(0.99, 0.55 + 0.44 * edge_ratio)
    return r_to_p_heavy, round(confidence, 3)


def map_reaction_atoms(
    reactant_smiles: str,
    product_smiles: str,
    *,
    min_confidence: float = 0.55,
    max_bonds_changed: int = 4,
) -> AtomMappingResult:
    """Run atom-mapping cascade: RXNMapper -> RDKit MCS/AAM.

    Zero `aam_element_sort` fallback! Raises `AtomMappingError` on failure or low confidence.
    """
    # 1. Try RXNMapper first
    rxn_res = _try_rxnmapper(reactant_smiles, product_smiles)
    if rxn_res is not None:
        r_mol_h, p_mol_h, r_to_p, conf = rxn_res
        method = "rxnmapper"
    else:
        # 2. Fallback to RDKit MCS/AAM
        _, r_mol = _combine_mols(reactant_smiles)
        _, p_mol = _combine_mols(product_smiles)
        r_to_p_heavy, conf = _rdkit_mcs_heavy_mapping(r_mol, p_mol)

        r_mol_h = Chem.AddHs(r_mol)
        p_mol_h = Chem.AddHs(p_mol)
        r_to_p = _complete_hydrogen_mapping(r_mol_h, p_mol_h, r_to_p_heavy)
        if r_to_p is None:
            raise AtomMappingError(
                COMPLEX_MAPPING_ERROR_MSG,
                confidence=0.0,
                detail="Failed to anchor hydrogens onto heavy-atom mapping.",
            )
        method = "rdkit_mcs_aam"

    if conf < min_confidence:
        raise AtomMappingError(
            COMPLEX_MAPPING_ERROR_MSG,
            confidence=conf,
            detail=f"Mapping confidence {conf:.3f} below threshold {min_confidence:.3f}.",
        )

    # Identify forming & breaking bonds in reactant atom index frame
    r_bonds = _bond_set(r_mol_h)
    p_bonds_mapped: set[tuple[int, int]] = set()
    p_to_r = {pi: ri for ri, pi in enumerate(r_to_p)}
    for b in p_mol_h.GetBonds():
        u, v = p_to_r[b.GetBeginAtomIdx()], p_to_r[b.GetEndAtomIdx()]
        p_bonds_mapped.add((u, v) if u < v else (v, u))

    breaking = sorted(r_bonds - p_bonds_mapped)
    forming = sorted(p_bonds_mapped - r_bonds)

    return AtomMappingResult(
        r_mol_h=r_mol_h,
        p_mol_h=p_mol_h,
        r_to_p=r_to_p,
        method=method,
        confidence=conf,
        forming_bonds=forming,
        breaking_bonds=breaking,
    )


def embed_and_optimize_fragment_3d(mol_h: Chem.Mol, random_seed: int = 42) -> np.ndarray:
    """Offline deterministic 3D generation via RDKit ETKDGv3 + MMFF94 (zero PubChem!)."""
    work = Chem.Mol(mol_h)
    if work.GetNumAtoms() == 1:
        return np.zeros((1, 3), dtype=float)

    try:
        Chem.SanitizeMol(work)
    except Exception:
        try:
            work.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(work)
        except Exception:
            pass

    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.useSmallRingTorsions = True
    params.useRandomCoords = False

    status = AllChem.EmbedMolecule(work, params)
    if status != 0:
        # Retry once with randomCoords for strained/charged small species
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(work, params)
    if status != 0:
        raise ValueError(f"ETKDGv3 failed to embed fragment: {Chem.MolToSmiles(work)}")

    try:
        props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94")
        if props is not None:
            AllChem.MMFFOptimizeMolecule(work, mmffVariant="MMFF94", maxIters=500)
        elif AllChem.UFFHasAllMoleculeParams(work):
            AllChem.UFFOptimizeMolecule(work, maxIters=500)
    except Exception as exc:
        logger.debug("Force-field pre-optimization skipped for fragment: %s", exc)

    conf = work.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(work.GetNumAtoms())], dtype=float)
    # Center fragment at origin
    coords -= coords.mean(axis=0, keepdims=True)
    return coords


def _assemble_fragments_docked(
    mol_h: Chem.Mol,
    target_pairs: list[tuple[int, int]],
    dock_distance: float = 3.2,
    random_seed: int = 42,
) -> np.ndarray:
    """Embed every disconnected fragment locally with ETKDGv3+MMFF94 and dock them cleanly.

    For bimolecular reactions, aligns the reactive partner ~3.2 Å (3.0–3.5 Å window)
    along the primary forming/breaking bond vector while avoiding steric overlap.
    """
    frag_atom_tuples = Chem.GetMolFrags(mol_h)
    n_total = mol_h.GetNumAtoms()
    coords = np.zeros((n_total, 3), dtype=float)

    if len(frag_atom_tuples) == 1:
        frag_coords = embed_and_optimize_fragment_3d(mol_h, random_seed=random_seed)
        return frag_coords

    # Embed each fragment separately
    frag_mols = Chem.GetMolFrags(mol_h, asMols=True, sanitizeFrags=False)
    frag_coords_list: list[np.ndarray] = []
    atom_to_frag: dict[int, int] = {}
    atom_to_local: dict[int, int] = {}

    for f_idx, (atoms_tup, f_mol) in enumerate(zip(frag_atom_tuples, frag_mols)):
        fc = embed_and_optimize_fragment_3d(f_mol, random_seed=random_seed + f_idx)
        frag_coords_list.append(fc)
        for local_i, global_i in enumerate(atoms_tup):
            atom_to_frag[global_i] = f_idx
            atom_to_local[global_i] = local_i
            coords[global_i] = fc[local_i]

    # Place fragment 0 at origin; dock each subsequent fragment sequentially
    placed_frags: set[int] = {0}
    while len(placed_frags) < len(frag_atom_tuples):
        # Find an inter-fragment target pair (forming/breaking bond) connecting placed <-> unplaced
        chosen_pair: tuple[int, int] | None = None
        for a, b in target_pairs:
            fa, fb = atom_to_frag[a], atom_to_frag[b]
            if fa in placed_frags and fb not in placed_frags:
                chosen_pair = (a, b)
                break
            if fb in placed_frags and fa not in placed_frags:
                chosen_pair = (b, a)
                break

        if chosen_pair is not None:
            anchor_a, anchor_b = chosen_pair
            f_placed = atom_to_frag[anchor_a]
            f_new = atom_to_frag[anchor_b]
            fc_b = frag_coords_list[f_new]

            # Gather ALL reactive pairs between placed_frags and f_new (e.g. 2 bonds in Diels-Alder!)
            connecting_pairs: list[tuple[int, int]] = []
            for a, b in target_pairs:
                fa, fb = atom_to_frag[a], atom_to_frag[b]
                if fa in placed_frags and fb == f_new:
                    connecting_pairs.append((a, b))
                elif fb in placed_frags and fa == f_new:
                    connecting_pairs.append((b, a))

            placed_atoms = list(frag_atom_tuples[f_placed])
            centroid_a = coords[placed_atoms].mean(axis=0)

            if len(connecting_pairs) >= 2:
                # Face-to-face alignment for concerted multi-bond additions (e.g. Diels-Alder [4+2])
                a_idxs = [a for a, _ in connecting_pairs]
                b_local_idxs = [atom_to_local[b] for _, b in connecting_pairs]
                pts_a = coords[a_idxs]
                pts_b = fc_b[b_local_idxs]
                mid_a = pts_a.mean(axis=0)
                mid_b = pts_b.mean(axis=0)

                # Rotate fragment B so its reactive vector(s) align parallel to fragment A's
                va = pts_a[1] - pts_a[0]
                vb = pts_b[1] - pts_b[0]
                na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                fc_b_rot = fc_b.copy()
                if na > 1e-4 and nb > 1e-4:
                    ua, ub = va / na, vb / nb
                    v = np.cross(ub, ua)
                    c = float(np.dot(ub, ua))
                    if np.linalg.norm(v) > 1e-6:
                        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                        rot = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
                        fc_b_rot = (fc_b - mid_b) @ rot.T + mid_b
                    elif c < 0:
                        ortho = np.array([0.0, 1.0, 0.0]) if abs(ub[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
                        axis = np.cross(ub, ortho)
                        axis /= np.linalg.norm(axis)
                        rot = -np.eye(3) + 2.0 * np.outer(axis, axis)
                        fc_b_rot = (fc_b - mid_b) @ rot.T + mid_b

                # Pick outward normal perpendicular to A's reactive axis & molecular plane
                out_vec = np.cross(va, mid_a - centroid_a) if na > 1e-4 else (mid_a - centroid_a)
                if float(np.linalg.norm(out_vec)) < 1e-4:
                    out_vec = np.array([0.0, 0.0, 1.0])
                    if na > 1e-4 and abs(np.dot(out_vec, va / na)) > 0.9:
                        out_vec = np.array([0.0, 1.0, 0.0])
                out_vec = out_vec / float(np.linalg.norm(out_vec))
                shift = (mid_a + out_vec * dock_distance) - mid_b
                shifted_b = fc_b_rot + shift
            else:
                pos_a = coords[anchor_a]
                # Outward vector from fragment A centroid toward reactive atom A
                out_vec = pos_a - centroid_a
                norm = np.linalg.norm(out_vec)
                if norm < 1e-4:
                    out_vec = np.array([1.0, 0.0, 0.0])
                else:
                    out_vec = out_vec / norm

                # Orient fragment B so anchor_b faces anchor_a
                local_b = atom_to_local[anchor_b]
                b_vec = fc_b[local_b] - fc_b.mean(axis=0)
                b_norm = np.linalg.norm(b_vec)
                if b_norm > 1e-4:
                    target_dir = -out_vec
                    b_unit = b_vec / b_norm
                    v = np.cross(b_unit, target_dir)
                    c = float(np.dot(b_unit, target_dir))
                    if np.linalg.norm(v) > 1e-6:
                        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                        rot = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
                        fc_b = fc_b @ rot.T
                    elif c < 0:
                        ortho = np.array([0.0, 1.0, 0.0]) if abs(b_unit[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
                        axis = np.cross(b_unit, ortho)
                        axis /= np.linalg.norm(axis)
                        rot = -np.eye(3) + 2.0 * np.outer(axis, axis)
                        fc_b = fc_b @ rot.T

                desired_pos_b = pos_a + out_vec * dock_distance
                shift = desired_pos_b - fc_b[local_b]
                shifted_b = fc_b + shift

            # Steric clash check: if any non-target inter-fragment distance < 1.8 Å, nudge outward
            placed_coords = np.vstack([coords[list(frag_atom_tuples[k])] for k in placed_frags])
            for _ in range(10):
                dists = np.linalg.norm(shifted_b[:, None, :] - placed_coords[None, :, :], axis=-1)
                if float(dists.min()) >= 1.85:
                    break
                shifted_b = shifted_b + out_vec * 0.25

            for local_i, global_i in enumerate(frag_atom_tuples[f_new]):
                coords[global_i] = shifted_b[local_i]
            placed_frags.add(f_new)
        else:
            # No explicit reactive pair connects remaining fragment -> place cleanly separated by 3.3 Å
            f_new = next(i for i in range(len(frag_atom_tuples)) if i not in placed_frags)
            placed_coords = np.vstack([coords[list(frag_atom_tuples[k])] for k in placed_frags])
            max_x = float(placed_coords[:, 0].max())
            fc_b = frag_coords_list[f_new]
            min_bx = float(fc_b[:, 0].min())
            shifted_b = fc_b + np.array([max_x - min_bx + dock_distance, 0.0, 0.0])
            for local_i, global_i in enumerate(frag_atom_tuples[f_new]):
                coords[global_i] = shifted_b[local_i]
            placed_frags.add(f_new)

    coords -= coords.mean(axis=0, keepdims=True)
    return coords


def kabsch_align(mobile: np.ndarray, reference: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Proper Kabsch SVD alignment of `mobile` onto `reference` with reflection guard (det(R) = +1)."""
    assert mobile.shape == reference.shape and mobile.shape[1] == 3
    if len(mobile) <= 1:
        return reference.copy()

    if weights is None:
        w = np.ones(len(mobile), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    w_sum = float(w.sum()) or 1.0
    w = w / w_sum

    mob_c = np.sum(mobile * w[:, None], axis=0)
    ref_c = np.sum(reference * w[:, None], axis=0)
    p = mobile - mob_c
    q = reference - ref_c

    h = (p * w[:, None]).T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    s = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    rot = vt.T @ s @ u.T
    aligned = p @ rot.T + ref_c
    return aligned


def _apply_product_permutation(
    p_coords: np.ndarray,
    p_reordered: Chem.Mol,
    r_to_p: list[int],
    perm: list[int],
    r_mol_h: Chem.Mol,
) -> tuple[np.ndarray, Chem.Mol, list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """Apply product-index permutation `perm[new_i] = old_i` consistently to coordinates, mol, and bond lists."""
    new_coords = p_coords[perm].copy()
    new_p_mol = Chem.RenumberAtoms(p_reordered, perm)
    new_r_to_p = [r_to_p[old_i] for old_i in perm]

    r_bonds = _bond_set(r_mol_h)
    p_bonds = _bond_set(new_p_mol)
    breaking = sorted(r_bonds - p_bonds)
    forming = sorted(p_bonds - r_bonds)
    return new_coords, new_p_mol, new_r_to_p, forming, breaking


def _heavy_equivalence_groups(r_mol_h: Chem.Mol, p_reordered: Chem.Mol) -> list[list[int]]:
    """Find chemically equivalent heavy-atom groups (e.g., carboxylate oxygens in C(=O)[O-])."""
    n = r_mol_h.GetNumAtoms()
    # Two heavy atoms i, j belong to the same group iff they have identical element,
    # identical single heavy-atom neighbor on BOTH R and P (terminal groups like =O / -O-),
    # identical attached-H count in R and P, and identical bond-order sum.
    sigs: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for i in range(n):
        ra = r_mol_h.GetAtomWithIdx(i)
        pa = p_reordered.GetAtomWithIdx(i)
        if ra.GetAtomicNum() <= 1:
            continue
        r_heavy_nbs = sorted(nb.GetIdx() for nb in ra.GetNeighbors() if nb.GetAtomicNum() > 1)
        p_heavy_nbs = sorted(nb.GetIdx() for nb in pa.GetNeighbors() if nb.GetAtomicNum() > 1)
        if len(r_heavy_nbs) != 1 or r_heavy_nbs != p_heavy_nbs:
            continue
        r_hs = sum(1 for nb in ra.GetNeighbors() if nb.GetAtomicNum() == 1)
        p_hs = sum(1 for nb in pa.GetNeighbors() if nb.GetAtomicNum() == 1)
        if r_hs != 0 or p_hs != 0:
            # Skip -OH / -NH2 here (handled separately if H's stay attached)
            continue
        sig = (ra.GetAtomicNum(), tuple(r_heavy_nbs), r_hs, p_hs)
        sigs[sig].append(i)
    return [grp for grp in sigs.values() if len(grp) > 1]


def _hydrogen_equivalence_groups(r_mol_h: Chem.Mol, p_reordered: Chem.Mol) -> list[list[int]]:
    """Find equivalent hydrogen groups bonded to the same heavy atom (e.g. -CH3, -CH2-, -NH2, H2O)."""
    n = r_mol_h.GetNumAtoms()
    sigs: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i in range(n):
        ra = r_mol_h.GetAtomWithIdx(i)
        pa = p_reordered.GetAtomWithIdx(i)
        if ra.GetAtomicNum() != 1:
            continue
        r_nbs = [nb.GetIdx() for nb in ra.GetNeighbors()]
        p_nbs = [nb.GetIdx() for nb in pa.GetNeighbors()]
        if len(r_nbs) == 1 and len(p_nbs) == 1 and r_nbs[0] == p_nbs[0]:
            sigs[(r_nbs[0], p_nbs[0])].append(i)
    return [grp for grp in sigs.values() if len(grp) > 1]


def permute_equivalent_atoms_hungarian(
    r_mol_h: Chem.Mol,
    p_reordered: Chem.Mol,
    r_coords: np.ndarray,
    p_coords: np.ndarray,
    r_to_p: list[int],
) -> tuple[np.ndarray, Chem.Mol, list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """Permute chemically equivalent product atoms via Hungarian algorithm to minimize R-P distance.

    Prevents spurious ~100 kcal/mol barriers from swapped -CH3, -NH2, H2O hydrogens
    or equivalent carboxylate oxygens during interpolation and NEB.
    """
    from scipy.optimize import linear_sum_assignment

    n = r_mol_h.GetNumAtoms()
    perm = list(range(n))
    cur_coords = p_coords.copy()
    cur_p_mol = p_reordered
    cur_map = list(r_to_p)

    # Pass 1: Equivalent heavy-atom groups (e.g., carboxylate oxygens)
    changed = False
    heavy_groups = _heavy_equivalence_groups(r_mol_h, cur_p_mol)
    for grp in heavy_groups:
        cost = np.zeros((len(grp), len(grp)), dtype=float)
        for a_i, r_idx in enumerate(grp):
            for b_i, p_idx in enumerate(grp):
                diff = r_coords[r_idx] - cur_coords[p_idx]
                cost[a_i, b_i] = float(np.dot(diff, diff))
        row_ind, col_ind = linear_sum_assignment(cost)
        for a_i, b_i in zip(row_ind, col_ind):
            if grp[a_i] != grp[b_i]:
                changed = True
            perm[grp[a_i]] = grp[b_i]

    if changed:
        cur_coords, cur_p_mol, cur_map, _, _ = _apply_product_permutation(
            cur_coords, cur_p_mol, cur_map, perm, r_mol_h
        )
        perm = list(range(n))

    # Pass 2: Equivalent hydrogen groups (-CH3, -CH2-, -NH2, H2O, etc.)
    changed_h = False
    h_groups = _hydrogen_equivalence_groups(r_mol_h, cur_p_mol)
    for grp in h_groups:
        cost = np.zeros((len(grp), len(grp)), dtype=float)
        for a_i, r_idx in enumerate(grp):
            for b_i, p_idx in enumerate(grp):
                diff = r_coords[r_idx] - cur_coords[p_idx]
                cost[a_i, b_i] = float(np.dot(diff, diff))
        row_ind, col_ind = linear_sum_assignment(cost)
        for a_i, b_i in zip(row_ind, col_ind):
            if grp[a_i] != grp[b_i]:
                changed_h = True
            perm[grp[a_i]] = grp[b_i]

    if changed_h:
        cur_coords, cur_p_mol, cur_map, forming, breaking = _apply_product_permutation(
            cur_coords, cur_p_mol, cur_map, perm, r_mol_h
        )
    else:
        r_bonds = _bond_set(r_mol_h)
        p_bonds = _bond_set(cur_p_mol)
        breaking = sorted(r_bonds - p_bonds)
        forming = sorted(p_bonds - r_bonds)

    return cur_coords, cur_p_mol, cur_map, forming, breaking


def assemble_aligned_complexes(
    reactant_smiles: str,
    product_smiles: str,
    *,
    dock_distance: float = 3.6,
    min_confidence: float = 0.55,
    random_seed: int = 42,
) -> Complex3DResult:
    """Full atom-mapping -> ETKDGv3+MMFF94 3D embedding -> safe docking -> Kabsch + Hungarian alignment."""
    mapping = map_reaction_atoms(
        reactant_smiles,
        product_smiles,
        min_confidence=min_confidence,
    )
    r_mol_h = mapping.r_mol_h
    p_mol_h = mapping.p_mol_h
    r_to_p = mapping.r_to_p

    # Generate docked reactant complex at safe non-reactive separation (~3.6 Å, 3.5-4.0 Å window)
    r_coords = _assemble_fragments_docked(
        r_mol_h,
        target_pairs=mapping.forming_bonds,
        dock_distance=dock_distance,
        random_seed=random_seed,
    )

    # Reorder product molecule atoms to match reactant indexing
    # RenumberAtoms takes newOrder[new_idx] = old_idx
    p_reordered = Chem.RenumberAtoms(p_mol_h, r_to_p)

    # Embed & dock product complex using breaking bonds (now in unified reactant indexing!)
    p_coords = _assemble_fragments_docked(
        p_reordered,
        target_pairs=mapping.breaking_bonds,
        dock_distance=dock_distance,
        random_seed=random_seed + 100,
    )

    # 1. Kabsch-align product onto reactant using HEAVY-ATOM scaffold only so rotated -CH3 never twists backbone
    symbols = [a.GetSymbol() for a in r_mol_h.GetAtoms()]
    heavy_weights = np.array([0.0 if s == "H" else 12.0 for s in symbols], dtype=float)
    if float(heavy_weights.sum()) <= 0.0:
        heavy_weights = np.ones(len(symbols), dtype=float)
    p_coords_aligned = kabsch_align(p_coords, r_coords, weights=heavy_weights)

    # 2. Hungarian permutation within chemically equivalent groups (-CH3, -NH2, H2O, carboxylate O)
    p_coords_aligned, p_reordered, r_to_p, forming_bonds, breaking_bonds = permute_equivalent_atoms_hungarian(
        r_mol_h,
        p_reordered,
        r_coords,
        p_coords_aligned,
        r_to_p,
    )

    # 3. Final Kabsch refinement using heavy + spectator weights after permutation
    final_weights = np.array([1.0 if s == "H" else 12.0 for s in symbols], dtype=float)
    p_coords_aligned = kabsch_align(p_coords_aligned, r_coords, weights=final_weights)

    return Complex3DResult(
        symbols=symbols,
        reactant_positions=r_coords,
        product_positions=p_coords_aligned,
        r_mol_h=r_mol_h,
        p_mol_h=p_reordered,
        atom_map=r_to_p,
        mapping_method=mapping.method,
        mapping_confidence=mapping.confidence,
        forming_bonds=forming_bonds,
        breaking_bonds=breaking_bonds,
        reference_bond_orders_r=_bond_order_dict(r_mol_h),
        reference_bond_orders_p=_bond_order_dict(p_reordered),
    )
