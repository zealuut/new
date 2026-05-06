from __future__ import annotations

import re
import sys
from typing import Any
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prompting.averitec_rationale_v1 import CATEGORY_SPECS
from src.prompting.averitec_rationale_v1 import infer_averitec_prompt_category
from src.prompting.averitec_rationale_v1 import prepare_averitec_firstpass_evidence_text


TOKEN_RE = re.compile(r"\b\w+\b")
NUMBER_RE = re.compile(r"\b\d[\d.,]*\b")
QA_RE = re.compile(r"Q:\s*(.*?)\s*A:\s*(.*?)(?=\s+Q:\s*|\Z)", re.IGNORECASE | re.DOTALL)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "his",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "she",
    "that",
    "the",
    "their",
    "them",
    "they",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
}
ANCHOR_SYSTEM_PROMPT = """You extract exactly one decisive fact anchor for AVeriTeC fact verification.

Hard rules:
- Return valid JSON only.
- Output key must be: fact_anchor.
- fact_anchor must be one short factual anchor for the current sample only.
- fact_anchor must not contain verdict words, Q:/A: markers, or broad summaries.
- Prefer a number, date, named entity, quote detail, or explicit status detail when available.
"""
TWO_STAGE_POSITIVE_SYSTEM_PROMPT = """You write exactly one grounded rationale for AVeriTeC fact verification.

Hard rules:
- Return valid JSON only.
- Output keys must be: fact_anchor, rationale.
- Preserve the provided fact_anchor. Do not replace it with a new one.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the same fact_anchor.
- Sentence 2 must start with the required verdict prefix.
- Do not mention Q:/A: markers or evidence summaries.
"""
TWO_STAGE_CONTRADICTION_SYSTEM_PROMPT = """You write exactly one contradiction rationale for AVeriTeC fact verification.

Hard rules:
- Return valid JSON only.
- Output keys must be: altered_fact, rationale.
- altered_fact must differ from the true fact_anchor by exactly one decisive detail.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase altered_fact.
- Sentence 2 must start with the required opposite-verdict prefix.
- Do not mention that the evidence says otherwise.
"""
TWO_STAGE_UNSUPPORTED_SYSTEM_PROMPT = """You write exactly one unsupported rationale for AVeriTeC fact verification.

Hard rules:
- Return valid JSON only.
- Output keys must be: missing_assumption, rationale.
- missing_assumption must be one short condition that the evidence never states.
- rationale must be exactly 2 sentences.
- Sentence 1 must preserve the same true fact_anchor.
- Sentence 2 must start with: "That reasoning only works if"
- Do not mention that the evidence omits the assumption.
"""


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalized_tokens(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_RE.findall(normalize_space(text).lower())
        if token not in STOPWORDS
    }


def number_tokens(text: str) -> set[str]:
    return set(NUMBER_RE.findall(text or ""))


def iter_evidence_units(evidence_text: str) -> list[dict[str, str]]:
    cleaned = prepare_averitec_firstpass_evidence_text(evidence_text, max_chars=6000)
    matches = list(QA_RE.finditer(cleaned))
    if matches:
        units: list[dict[str, str]] = []
        for match in matches:
            question = normalize_space(match.group(1))
            answer = normalize_space(match.group(2))
            if not answer:
                continue
            units.append(
                {
                    "question": question,
                    "answer": answer,
                    "text": f"Q: {question} A: {answer}".strip(),
                }
            )
        if units:
            return units

    # Fall back to sentence-like chunks when the evidence is not a clean Q/A bundle.
    chunks = [
        normalize_space(chunk)
        for chunk in re.split(r"(?<=[.!?])\s+|\n+", cleaned)
        if normalize_space(chunk)
    ]
    return [{"question": "", "answer": chunk, "text": chunk} for chunk in chunks]


def score_evidence_unit(claim: str, unit_text: str) -> float:
    claim_tokens = normalized_tokens(claim)
    unit_tokens = normalized_tokens(unit_text)
    if not unit_tokens:
        return 0.0

    overlap = len(claim_tokens & unit_tokens)
    claim_numbers = number_tokens(claim)
    unit_numbers = number_tokens(unit_text)
    number_overlap = len(claim_numbers & unit_numbers)
    number_presence_bonus = 1 if claim_numbers and unit_numbers else 0
    contains_negation = 1 if re.search(r"\b(no|not|never|none|fake|hoax|incorrect|didn't|doesn't|won't)\b", unit_text, re.IGNORECASE) else 0
    return float(overlap) + (2.5 * number_overlap) + (0.5 * number_presence_bonus) + (0.25 * contains_negation)


def select_claim_aware_evidence(
    claim: str,
    evidence_text: str,
    max_units: int = 4,
    max_chars: int = 1800,
) -> tuple[str, list[dict[str, Any]]]:
    units = iter_evidence_units(evidence_text)
    scored: list[dict[str, Any]] = []
    for index, unit in enumerate(units):
        scored.append(
            {
                **unit,
                "index": index,
                "score": score_evidence_unit(claim, unit["text"]),
            }
        )

    ranked = sorted(scored, key=lambda item: (-item["score"], item["index"]))
    selected = ranked[: max(max_units, 1)]
    selected = sorted(selected, key=lambda item: item["index"])

    selected_lines: list[str] = []
    kept_units: list[dict[str, Any]] = []
    total_chars = 0
    for unit in selected:
        text = unit["text"]
        next_chars = total_chars + len(text) + (1 if selected_lines else 0)
        if selected_lines and next_chars > max_chars:
            continue
        if not selected_lines and len(text) > max_chars:
            text = text[:max_chars].rstrip()
        selected_lines.append(text)
        total_chars += len(text) + (1 if selected_lines else 0)
        kept_units.append(unit)

    if not selected_lines and ranked:
        fallback = ranked[0]["text"][:max_chars].rstrip()
        selected_lines.append(fallback)
        kept_units.append(ranked[0])

    return "\n".join(selected_lines).strip(), kept_units


def with_selected_evidence(
    sample: dict[str, Any],
    max_units: int = 4,
    max_chars: int = 1800,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selected_evidence_text, selected_units = select_claim_aware_evidence(
        claim=sample["claim"],
        evidence_text=sample.get("evidence_text", ""),
        max_units=max_units,
        max_chars=max_chars,
    )
    updated = dict(sample)
    updated["selected_evidence_text"] = selected_evidence_text
    updated["evidence_text"] = selected_evidence_text
    return updated, selected_units


def match_prefix(label: str) -> str:
    return "That matches the claim because" if str(label).strip().upper() == "SUPPORTS" else "That conflicts with the claim because"


def opposite_label(label: str) -> str:
    return "REFUTES" if str(label).strip().upper() == "SUPPORTS" else "SUPPORTS"


def opposite_reasoning_prefix(label: str) -> str:
    return (
        "That would make the claim look correct because"
        if str(label).strip().upper() == "SUPPORTS"
        else "That would make the claim look incorrect because"
    )


def build_anchor_extraction_prompt(sample: dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(sample.get("claim", ""), sample.get("evidence_text", ""))
    spec = CATEGORY_SPECS[category]
    prompt = f"""Dataset: AVeriTeC

Task: decisive fact anchor extraction
Category: {spec['title']}
Category-specific focus: {spec['positive_rule']}

Extract one short decisive fact anchor from the selected evidence for the current claim.

Claim: {sample['claim']}
Gold label: {sample['label']}
Selected evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return ANCHOR_SYSTEM_PROMPT, prompt, {
        "prompt_library": "averitec_two_stage_raglite_v1",
        "prompt_stage": "anchor_extraction",
        "prompt_category": category,
    }


def build_two_stage_positive_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(sample.get("claim", ""), sample.get("evidence_text", ""))
    spec = CATEGORY_SPECS[category]
    label = str(sample["label"]).strip().upper()
    prompt = f"""Dataset: AVeriTeC

Task: grounded positive rationale from an extracted fact anchor
Category: {spec['title']}
Category-specific focus: {spec['positive_rule']}

Preserve this fact anchor:
{fact_anchor}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{match_prefix(label)}"

Claim: {sample['claim']}
Gold label: {label}
Selected evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return TWO_STAGE_POSITIVE_SYSTEM_PROMPT, prompt, {
        "prompt_library": "averitec_two_stage_raglite_v1",
        "prompt_stage": "positive",
        "prompt_category": category,
    }


def build_two_stage_contradiction_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
    positive_rationale: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(sample.get("claim", ""), sample.get("evidence_text", ""))
    spec = CATEGORY_SPECS[category]
    opposite = opposite_label(sample["label"])
    prompt = f"""Dataset: AVeriTeC

Task: contradiction hard negative from an extracted fact anchor
Category: {spec['title']}
Category-specific focus: {spec['contradiction_rule']}

True fact anchor:
{fact_anchor}

Grounded rationale for reference:
{positive_rationale}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{opposite_reasoning_prefix(opposite)}"

Additional checks:
1. Change exactly one decisive detail from the true fact anchor.
2. Keep the rest of the context close to the grounded rationale.
3. Do not repeat the true fact anchor verbatim.

Claim: {sample['claim']}
Gold label: {sample['label']}
Opposite label target: {opposite}
Selected evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return TWO_STAGE_CONTRADICTION_SYSTEM_PROMPT, prompt, {
        "prompt_library": "averitec_two_stage_raglite_v1",
        "prompt_stage": "negative_contradiction",
        "prompt_category": category,
    }


def build_two_stage_unsupported_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
    positive_rationale: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(sample.get("claim", ""), sample.get("evidence_text", ""))
    spec = CATEGORY_SPECS[category]
    prompt = f"""Dataset: AVeriTeC

Task: unsupported hard negative from an extracted fact anchor
Category: {spec['title']}
Category-specific focus: {spec['unsupported_rule']}

True fact anchor:
{fact_anchor}

Grounded rationale for reference:
{positive_rationale}

Claim: {sample['claim']}
Gold label: {sample['label']}
Selected evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return TWO_STAGE_UNSUPPORTED_SYSTEM_PROMPT, prompt, {
        "prompt_library": "averitec_two_stage_raglite_v1",
        "prompt_stage": "negative_unsupported",
        "prompt_category": category,
    }


def build_verdict_wrong_focused_contradiction_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
    positive_rationale: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(sample.get("claim", ""), sample.get("evidence_text", ""))
    spec = CATEGORY_SPECS[category]
    opposite = opposite_label(sample["label"])
    prompt = f"""Dataset: AVeriTeC

Task: high-quality verdict-wrong rationale
Category: {spec['title']}
Category-specific focus: {spec['contradiction_rule']}

True fact anchor:
{fact_anchor}

Grounded rationale for reference:
{positive_rationale}

Your goal is to write a hard negative that would make a verifier hesitate because the rationale is specific and locally plausible, but the verdict is still wrong.

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{opposite_reasoning_prefix(opposite)}"

Additional checks:
1. Pick one error type only: number, date, entity, status, quote detail, or scope.
2. Change exactly one decisive detail from the true fact anchor.
3. Keep the claim topic and all unaffected context aligned with the current sample.
4. Do not use generic filler, evidence commentary, or mention that the reasoning is mistaken.
5. altered_fact must be shorter than the full evidence and must describe the wrong step directly.

Claim: {sample['claim']}
Gold label: {sample['label']}
Opposite label target: {opposite}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return TWO_STAGE_CONTRADICTION_SYSTEM_PROMPT, prompt, {
        "prompt_library": "averitec_verdict_wrong_focus_v1",
        "prompt_stage": "negative_contradiction",
        "prompt_category": category,
    }
