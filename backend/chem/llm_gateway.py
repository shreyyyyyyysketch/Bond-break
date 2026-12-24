"""Groq Llama-3.3-70B LLM Gateway for multi-step mechanism decomposition and chat.

Enforces strict Pydantic v2 structured output (`ReactionPlan` with `elementary_steps`).
Multi-step mechanisms (e.g. Aldol Condensation) are ALWAYS decomposed into individual
single-TS elementary steps — never collapsed into one bogus concerted TS.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from backend.api.schemas import ChatMessage, ChatResponse, ElementaryStep, ReactionPlan
from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

SYSTEM_DECOMPOSE_PROMPT = """You are an expert computational organic & physical chemist.
Given a chemical reaction description (natural language or SMILES), return ONLY a valid JSON object matching this exact schema:

{
  "reaction_name": "string",
  "overall_reactant_smiles": "dot.separated.SMILES",
  "overall_product_smiles": "dot.separated.SMILES",
  "total_charge": integer,
  "spin_multiplicity": integer (>= 1),
  "solvent": "lowercase solvent name or gas",
  "reaction_class": "sn2 | diels_alder | proton_transfer | nucleophilic_addition | elimination | aldol_step | rearrangement | oxidation | substitution | pericyclic | other",
  "is_ionic": boolean,
  "is_multistep": boolean,
  "rationale": "concise mechanistic explanation",
  "elementary_steps": [
    {
      "step_index": 1,
      "name": "short step name",
      "description": "single-TS elementary step description",
      "reactant_smiles": "dot.separated.SMILES",
      "product_smiles": "dot.separated.SMILES",
      "total_charge": integer,
      "spin_multiplicity": integer,
      "solvent": "lowercase solvent or gas",
      "reaction_class": "string",
      "is_ionic": boolean,
      "expected_bonds_changed": integer
    }
  ]
}

CRITICAL RULES:
1. Every entry in `elementary_steps` MUST be a SINGLE elementary step with exactly ONE transition state and AT MOST 4 bonds broken/formed.
2. NEVER collapse multi-step reactions (like Aldol condensation, Fisher esterification, E1, SN1, Grignard, Diels-Alder with subsequent elimination) into a single concerted step!
3. Strictly conserve EVERY atom (including implicit/explicit H) and formal charge between `reactant_smiles` and `product_smiles` in every single elementary step!
4. Keep `spin_multiplicity` parity consistent with electron count (closed-shell singlet = 1 for even electrons, doublet = 2 for odd electrons).
5. Use standard valid RDKit SMILES with explicit charges (e.g. `[OH-]`, `[Br-]`, `[Cl-]`, `[CH2-]C=O`, `[NH4+]`).
6. Output ONLY raw JSON, no markdown code fences or prose outside JSON.
"""

SYSTEM_CHAT_PROMPT = """You are BondBreak v6.1, an expert computational chemistry assistant.
Explain transition states, IRC pathways, imaginary frequencies, solvation effects (Delta-Solvation xTB-ALPB vs gas-phase MLIP), bond breaking/forming geometry, activation barriers (kcal/mol & eV), and stereochemistry clearly and concisely."""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Safely extract and parse a JSON object from an LLM reply."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"LLM did not return a JSON object: {raw_text[:200]}")
        return json.loads(match.group(0))


def _builtin_reference_plans() -> list[tuple[tuple[str, ...], ReactionPlan]]:
    """Curated, strictly atom- & charge-balanced reference reactions for offline dev/testing.

    Only used when GROQ_API_KEY is unset and input matches a canonical reaction name.
    """
    return [
        (
            ("aldol",),
            ReactionPlan(
                reaction_name="Base-Catalyzed Aldol Condensation of Acetaldehyde",
                overall_reactant_smiles="CC=O.CC=O.[OH-]",
                overall_product_smiles="CC=CC=O.O.[OH-]",
                total_charge=-1,
                spin_multiplicity=1,
                solvent="water",
                reaction_class="aldol_step",
                is_ionic=True,
                is_multistep=True,
                rationale=(
                    "Aldol condensation proceeds through 4 distinct elementary transition states "
                    "(deprotonation to enolate, C-C nucleophilic addition, protonation to aldol, "
                    "and E1cb dehydration). Decomposed into 1-TS steps to obey transition-state theory."
                ),
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="Deprotonation to Enolate",
                        description="Hydroxide abstracts an alpha-proton from acetaldehyde to generate the enolate anion and water.",
                        reactant_smiles="CC=O.[OH-]",
                        product_smiles="[CH2-]C=O.O",
                        total_charge=-1,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="proton_transfer",
                        is_ionic=True,
                        expected_bonds_changed=2,
                    ),
                    ElementaryStep(
                        step_index=2,
                        name="Nucleophilic C-C Addition",
                        description="Enolate alpha-carbon attacks the electrophilic carbonyl carbon of a second acetaldehyde.",
                        reactant_smiles="[CH2-]C=O.CC=O",
                        product_smiles="CC([O-])CC=O",
                        total_charge=-1,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="nucleophilic_addition",
                        is_ionic=True,
                        expected_bonds_changed=2,
                    ),
                    ElementaryStep(
                        step_index=3,
                        name="Alkoxide Protonation (Beta-Hydroxy Aldehyde)",
                        description="Water protonates the tetrahedral alkoxide intermediate to yield 3-hydroxybutanal and regenerate OH-.",
                        reactant_smiles="CC([O-])CC=O.O",
                        product_smiles="CC(O)CC=O.[OH-]",
                        total_charge=-1,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="proton_transfer",
                        is_ionic=True,
                        expected_bonds_changed=2,
                    ),
                    ElementaryStep(
                        step_index=4,
                        name="Enolate Formation for Dehydration",
                        description="Hydroxide abstracts an alpha-proton from 3-hydroxybutanal prior to hydroxide elimination.",
                        reactant_smiles="CC(O)CC=O.[OH-]",
                        product_smiles="CC(O)[CH-]C=O.O",
                        total_charge=-1,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="proton_transfer",
                        is_ionic=True,
                        expected_bonds_changed=2,
                    ),
                    ElementaryStep(
                        step_index=5,
                        name="E1cb Hydroxide Elimination (Crotonaldehyde)",
                        description="Elimination of OH- forms the conjugated enone (but-2-enal).",
                        reactant_smiles="CC(O)[CH-]C=O",
                        product_smiles="CC=CC=O.[OH-]",
                        total_charge=-1,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="elimination",
                        is_ionic=True,
                        expected_bonds_changed=2,
                    ),
                ],
                source="builtin_reference",
            ),
        ),
        (
            ("sn2", "methyl bromide", "bromomethane", "walden"),
            ReactionPlan(
                reaction_name="SN2 Substitution: Methyl Bromide + Hydroxide",
                overall_reactant_smiles="CBr.[OH-]",
                overall_product_smiles="CO.[Br-]",
                total_charge=-1,
                spin_multiplicity=1,
                solvent="water",
                reaction_class="sn2",
                is_ionic=True,
                is_multistep=False,
                rationale="Concerted backside nucleophilic substitution proceeding through a trigonal bipyramidal pentacoordinate carbon TS with Walden inversion.",
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="Concerted Backside SN2",
                        description="HO- attacks methyl carbon 180 deg opposite C-Br, forming C-O while breaking C-Br.",
                        reactant_smiles="CBr.[OH-]",
                        product_smiles="CO.[Br-]",
                        total_charge=-1,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="sn2",
                        is_ionic=True,
                        expected_bonds_changed=2,
                    )
                ],
                source="builtin_reference",
            ),
        ),
        (
            ("diels-alder", "diels alder", "butadiene"),
            ReactionPlan(
                reaction_name="Diels-Alder [4+2] Cycloaddition",
                overall_reactant_smiles="C=CC=C.C=C",
                overall_product_smiles="C1CC=CCC1",
                total_charge=0,
                spin_multiplicity=1,
                solvent="toluene",
                reaction_class="diels_alder",
                is_ionic=False,
                is_multistep=False,
                rationale="Concerted neutral [4+2] pericyclic cycloaddition of 1,3-butadiene and ethylene yielding cyclohexene via an aromatic 6-electron TS.",
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="Concerted [4+2] Cycloaddition",
                        description="Two new C-C sigma bonds form synchronously as pi bonds reorganize to yield cyclohexene.",
                        reactant_smiles="C=CC=C.C=C",
                        product_smiles="C1CC=CCC1",
                        total_charge=0,
                        spin_multiplicity=1,
                        solvent="toluene",
                        reaction_class="diels_alder",
                        is_ionic=False,
                        expected_bonds_changed=4,
                    )
                ],
                source="builtin_reference",
            ),
        ),
        (
            ("proton transfer", "ammonium", "ammonia"),
            ReactionPlan(
                reaction_name="Proton Transfer: Hydronium + Ammonia",
                overall_reactant_smiles="[OH3+].N",
                overall_product_smiles="O.[NH4+]",
                total_charge=1,
                spin_multiplicity=1,
                solvent="water",
                reaction_class="proton_transfer",
                is_ionic=True,
                is_multistep=False,
                rationale="Fast ionic proton transfer along a strong O-H...N hydrogen bond.",
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="O-to-N Proton Transfer",
                        description="Transfer of H+ from H3O+ to NH3 generating H2O and NH4+.",
                        reactant_smiles="[OH3+].N",
                        product_smiles="O.[NH4+]",
                        total_charge=1,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="proton_transfer",
                        is_ionic=True,
                        expected_bonds_changed=2,
                    )
                ],
                source="builtin_reference",
            ),
        ),
        (
            ("isomeriz", "hcn", "hnc"),
            ReactionPlan(
                reaction_name="HCN to HNC Unimolecular Isomerization",
                overall_reactant_smiles="C#N",
                overall_product_smiles="[C-]#[NH+]",
                total_charge=0,
                spin_multiplicity=1,
                solvent="gas",
                reaction_class="rearrangement",
                is_ionic=False,
                is_multistep=False,
                rationale="Neutral unimolecular C/H/N 1,2-hydrogen shift ideal for the Generative TS Fast Lane.",
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="1,2-H Shift (HCN -> HNC)",
                        description="Hydrogen migrates from carbon to nitrogen via a 3-membered cyclic TS.",
                        reactant_smiles="C#N",
                        product_smiles="[C-]#[NH+]",
                        total_charge=0,
                        spin_multiplicity=1,
                        solvent="gas",
                        reaction_class="rearrangement",
                        is_ionic=False,
                        expected_bonds_changed=2,
                    )
                ],
                source="builtin_reference",
            ),
        ),
        (
            ("water formation",),
            ReactionPlan(
                reaction_name="Hydrogen-Peroxide/OH Elementary Protonation",
                overall_reactant_smiles="[H+].[OH-]",
                overall_product_smiles="O",
                total_charge=0,
                spin_multiplicity=1,
                solvent="water",
                reaction_class="proton_transfer",
                is_ionic=True,
                is_multistep=False,
                rationale="Neutralization forming water from proton and hydroxide.",
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="Acid-Base Neutralization",
                        description="Protonation of hydroxide ion to form H2O.",
                        reactant_smiles="[H+].[OH-]",
                        product_smiles="O",
                        total_charge=0,
                        spin_multiplicity=1,
                        solvent="water",
                        reaction_class="proton_transfer",
                        is_ionic=True,
                        expected_bonds_changed=1,
                    )
                ],
                source="builtin_reference",
            ),
        ),
        (
            ("ethanol oxidation",),
            ReactionPlan(
                reaction_name="Ethanol Dehydrogenation to Acetaldehyde",
                overall_reactant_smiles="CCO",
                overall_product_smiles="CC=O.[H][H]",
                total_charge=0,
                spin_multiplicity=1,
                solvent="gas",
                reaction_class="oxidation",
                is_ionic=False,
                is_multistep=False,
                rationale="Neutral unimolecular 1,2-elimination of H2 yielding acetaldehyde.",
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="H2 Elimination (Dehydrogenation)",
                        description="Concerted removal of alpha-CH and OH hydrogens to form C=O and H2.",
                        reactant_smiles="CCO",
                        product_smiles="CC=O.[H][H]",
                        total_charge=0,
                        spin_multiplicity=1,
                        solvent="gas",
                        reaction_class="oxidation",
                        is_ionic=False,
                        expected_bonds_changed=3,
                    )
                ],
                source="builtin_reference",
            ),
        ),
        (
            ("methane combustion",),
            ReactionPlan(
                reaction_name="Methane Oxidation Initiation (H-Abstraction)",
                overall_reactant_smiles="C.O=O",
                overall_product_smiles="[CH3].O[O]",
                total_charge=0,
                spin_multiplicity=3,
                solvent="gas",
                reaction_class="oxidation",
                is_ionic=False,
                is_multistep=True,
                rationale="Full methane combustion is a multi-step radical chain; decomposed to the initiating hydrogen-abstraction step (1 TS).",
                elementary_steps=[
                    ElementaryStep(
                        step_index=1,
                        name="Initiating H-Atom Abstraction",
                        description="Triplet O2 abstracts one hydrogen atom from methane forming methyl and hydroperoxyl radicals.",
                        reactant_smiles="C.O=O",
                        product_smiles="[CH3].O[O]",
                        total_charge=0,
                        spin_multiplicity=3,
                        solvent="gas",
                        reaction_class="oxidation",
                        is_ionic=False,
                        expected_bonds_changed=2,
                    )
                ],
                source="builtin_reference",
            ),
        ),
    ]


class LLMGateway:
    """Groq (`llama-3.3-70b-versatile`) gateway with strict Pydantic v2 validation."""

    def __init__(self, settings: Settings | None = None, client: Any = None):
        self.settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.groq_api_key:
            return None
        from groq import Groq

        self._client = Groq(api_key=self.settings.groq_api_key)
        return self._client

    def decompose_reaction(self, reaction_text: str, solvent_override: str | None = None) -> ReactionPlan:
        """Parse and decompose a reaction prompt or SMILES reaction into 1-TS elementary steps."""
        text = reaction_text.strip()
        if not text:
            raise ValueError("Reaction text cannot be empty.")

        # Direct reaction SMILES shortcut (e.g. "CBr.[OH-]>>CO.[Br-]")
        if ">>" in text and " " not in text:
            r_smi, p_smi = text.split(">>", 1)
            from rdkit import Chem

            total_charge = 0
            for part in r_smi.split("."):
                m = Chem.MolFromSmiles(part)
                if m is not None:
                    total_charge += Chem.GetFormalCharge(m)
            solvent = (solvent_override or ("water" if total_charge != 0 else "gas")).strip().lower()
            is_ionic = total_charge != 0 or any(tok in text for tok in ("+", "-"))
            step = ElementaryStep(
                step_index=1,
                name="Explicit Elementary Step",
                description="User-supplied reaction SMILES.",
                reactant_smiles=r_smi,
                product_smiles=p_smi,
                total_charge=total_charge,
                spin_multiplicity=1,
                solvent=solvent,
                reaction_class="sn2" if is_ionic else "other",
                is_ionic=is_ionic,
            )
            return ReactionPlan(
                reaction_name=f"{r_smi} → {p_smi}",
                overall_reactant_smiles=r_smi,
                overall_product_smiles=p_smi,
                total_charge=total_charge,
                spin_multiplicity=1,
                solvent=solvent,
                reaction_class=step.reaction_class,
                is_ionic=is_ionic,
                is_multistep=False,
                rationale="Direct user-provided reaction SMILES parsed without LLM modification.",
                elementary_steps=[step],
                source="explicit_smiles",
            )

        client = self._get_client()
        if client is not None:
            return self._call_groq_decompose(client, text, solvent_override)

        # Offline reference fallback when GROQ_API_KEY is not configured
        lowered = text.lower()
        for keywords, plan in _builtin_reference_plans():
            if any(kw in lowered for kw in keywords):
                result = plan.model_copy(deep=True)
                if solvent_override:
                    norm_solv = solvent_override.strip().lower()
                    result.solvent = norm_solv
                    for s in result.elementary_steps:
                        s.solvent = norm_solv
                return result

        raise RuntimeError(
            "GROQ_API_KEY is not configured and the reaction is not in the offline reference set. "
            "Set GROQ_API_KEY in .env, provide explicit reaction SMILES (reactants>>products), "
            "or try a built-in example (SN2 substitution, Aldol condensation, Diels-Alder, Proton transfer)."
        )

    def _create_with_fallback(self, client: Any, **kwargs: Any) -> tuple[Any, str]:
        candidates: list[str] = [self.settings.groq_model]
        for fallback in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"):
            if fallback not in candidates:
                candidates.append(fallback)
        last_exc: Exception | None = None
        for model_id in candidates:
            try:
                comp = client.chat.completions.create(model=model_id, **kwargs)
                return comp, model_id
            except Exception as exc:
                msg = str(exc).lower()
                if "model_not_found" in msg or "does not exist" in msg or "404" in msg:
                    logger.warning("Groq model '%s' unavailable; trying next fallback model.", model_id)
                    last_exc = exc
                    continue
                raise
        raise last_exc or RuntimeError("No available Groq model found.")

    def _call_groq_decompose(
        self, client: Any, reaction_text: str, solvent_override: str | None
    ) -> ReactionPlan:
        user_msg = f"Reaction to parse and decompose into elementary 1-TS steps: {reaction_text}"
        if solvent_override:
            user_msg += f"\nPreferred solvent (use this exact value): {solvent_override.strip().lower()}"

        # One structured retry if the first JSON output fails Pydantic validation
        last_error: Exception | None = None
        for attempt in range(2):
            messages = [
                {"role": "system", "content": SYSTEM_DECOMPOSE_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            if attempt == 1 and last_error is not None:
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your previous output failed strict schema validation: {last_error}. Fix it and output ONLY valid JSON.",
                    }
                )
            completion, _used_model = self._create_with_fallback(
                client,
                messages=messages,
                temperature=0.1,
                max_tokens=4096,
                response_format={"type": "json_object"},
            )
            raw = completion.choices[0].message.content or ""
            try:
                payload = _extract_json_object(raw)
                payload["source"] = "groq"
                plan = ReactionPlan.model_validate(payload)
                if solvent_override:
                    norm_solv = solvent_override.strip().lower()
                    plan.solvent = norm_solv
                    for step in plan.elementary_steps:
                        step.solvent = norm_solv
                return plan
            except (ValueError, ValidationError) as exc:
                last_error = exc
                logger.warning("Groq structured output validation failed on attempt %d: %s", attempt + 1, exc)

        raise ValueError(f"Groq LLM output failed Pydantic v2 validation: {last_error}")

    def chat(self, messages: list[ChatMessage], context: str = "") -> ChatResponse:
        client = self._get_client()
        if client is None:
            reply = (
                "GROQ_API_KEY is not configured in this environment, so live LLM Q&A is unavailable. "
                "Configure GROQ_API_KEY to enable interactive Groq LLM explanations."
            )
            if context:
                reply += f" Active context: {context[:240]}"
            return ChatResponse(reply=reply, model=self.settings.groq_model, source="builtin_fallback")

        api_messages = [{"role": "system", "content": SYSTEM_CHAT_PROMPT}]
        if context:
            api_messages.append({"role": "system", "content": f"Current simulation context: {context}"})
        for m in messages:
            api_messages.append({"role": m.role, "content": m.content})

        completion, used_model = self._create_with_fallback(
            client,
            messages=api_messages,
            temperature=0.3,
            max_tokens=900,
        )
        return ChatResponse(
            reply=completion.choices[0].message.content or "",
            model=used_model,
            source="groq",
        )
