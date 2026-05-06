import json
import re


GENERATOR_PROMPT_TEMPLATE = """Verify the claim using the evidence.

Return exactly this format:
VERDICT: SUPPORTS or REFUTES
RATIONALE: 2 to 3 sentence grounded explanation

[CLAIM]
{claim}

[EVIDENCE]
{evidence_text}
"""


CLAIM_ONLY_GENERATOR_PROMPT_TEMPLATE = """Classify the claim without external evidence.

Return exactly this format:
VERDICT: SUPPORTS or REFUTES
RATIONALE: 2 to 3 sentence concise explanation

[CLAIM]
{claim}
"""

VERDICT_PATTERN = re.compile(r"\b(SUPPORTS|REFUTES)\b", re.IGNORECASE)
VERDICT_LINE_PATTERN = re.compile(r"VERDICT\s*:\s*(SUPPORTS|REFUTES)", re.IGNORECASE)
RATIONALE_LINE_PATTERN = re.compile(r"RATIONALE\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)


def normalize_verdict(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().upper()
    if normalized in {"SUPPORTS", "REFUTES"}:
        return normalized
    return None


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    return cleaned


def build_generator_input(
    claim: str,
    evidence_text: str = "",
    input_mode: str = "claim_evidence",
) -> str:
    normalized_mode = input_mode.strip().lower()
    if normalized_mode == "claim_only":
        return CLAIM_ONLY_GENERATOR_PROMPT_TEMPLATE.format(
            claim=claim.strip(),
        )
    if normalized_mode != "claim_evidence":
        raise ValueError(f"Unsupported generator input_mode: {input_mode}")
    return GENERATOR_PROMPT_TEMPLATE.format(
        claim=claim.strip(),
        evidence_text=evidence_text.strip(),
    )


def build_generator_target(predicted_verdict: str, rationale: str) -> str:
    return (
        f"VERDICT: {normalize_verdict(predicted_verdict)}\n"
        f"RATIONALE: {rationale.strip()}"
    )


def parse_generator_output(text: str) -> dict:
    raw_text = text.strip()
    cleaned = strip_code_fences(raw_text)
    verdict = None
    rationale = ""
    parsed_as_json = False

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            verdict = normalize_verdict(
                payload.get("predicted_verdict")
                or payload.get("verdict")
                or payload.get("label")
            )
            rationale = str(
                payload.get("rationale")
                or payload.get("explanation")
                or payload.get("reason")
                or ""
            ).strip()
            parsed_as_json = True
    except json.JSONDecodeError:
        pass

    if verdict is None:
        verdict_line_match = VERDICT_LINE_PATTERN.search(cleaned)
        if verdict_line_match is not None:
            verdict = normalize_verdict(verdict_line_match.group(1))

    if not rationale:
        rationale_line_match = RATIONALE_LINE_PATTERN.search(cleaned)
        if rationale_line_match is not None:
            rationale = rationale_line_match.group(1).strip()

    if verdict is None:
        verdict_match = VERDICT_PATTERN.search(cleaned)
        if verdict_match is not None:
            verdict = normalize_verdict(verdict_match.group(1))

    if not rationale:
        rationale = cleaned.replace("\r", " ").strip()

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "predicted_verdict": verdict,
        "rationale": rationale,
        "parsed_ok": bool(verdict and rationale),
        "parsed_as_json": parsed_as_json,
    }
