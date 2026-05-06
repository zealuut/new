from __future__ import annotations

import json
import re
from typing import Any


PROMPT_LIBRARY_NAME = "averitec_rationale_v1"
RULES_ONLY_PROMPT_LIBRARY_NAME = "averitec_rules_only_v2"
LIGHT_FEWSHOT_PROMPT_LIBRARY_NAME = "averitec_lightfewshot_v2"
RULES_ONLY_V3_PROMPT_LIBRARY_NAME = "averitec_rules_only_v3"
MICRO_FEWSHOT_V3_PROMPT_LIBRARY_NAME = "averitec_microfewshot_v3"
DECOUPLED_PROMPT_LIBRARY_NAME = "averitec_decoupled_v1"
BINARY_GENERIC_PROMPT_LIBRARY_NAME = "averitec_binary_generic_v1"
SELF_ERROR_RETRIEVAL_BINARY_PROMPT_LIBRARY_NAME = "averitec_self_error_retrieval_binary_v1"
FIRSTPASS_PROMPT_LIBRARY_NAME = "averitec_firstpass_v1"
FIRSTPASS_MULTI_PROMPT_LIBRARY_NAME = "averitec_firstpass_multi_v3"
CONTRADICTION_RETRIEVAL_PROMPT_LIBRARY_NAME = "averitec_contradiction_retrieval_v1"


SYSTEM_PROMPT = """You are writing rationale training data for AVeriTeC fact verification.

The evidence text is a noisy Q/A bundle. Some lines are redundant, stale, or merely background. You must extract the smallest decisive facts and write exactly three rationales in JSON.

Task definitions:
- positive_rationale: a grounded rationale that correctly supports the gold label.
- negative_contradiction: a believable but wrong rationale that argues for the opposite verdict by changing exactly one decisive fact from the evidence.
- negative_unsupported: a believable rationale that keeps the main evidence direction but adds exactly one assumption that the evidence never states.

Hard rules:
- Each rationale must be exactly 2 sentences.
- Sentence 1 must cite the decisive evidence fact with a concrete anchor such as a number, date, named entity, place, study, or quoted denial when available.
- Sentence 2 must state the conclusion.
- negative_contradiction must argue for the opposite verdict, not comment on why another rationale is wrong.
- negative_unsupported must sound like a real argument, not a comment about missing evidence.
- Do not use meta-commentary such as "someone might", "could lead to the wrong conclusion", "this is not supported by the evidence", "however this is wrong", "the claim is supported, not contradicted", or "this weak rationale".
- Do not copy long spans of the evidence.
- Keep the language concrete and claim-specific. No filler.
- Return valid JSON only.

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


RULES_ONLY_SYSTEM_PROMPT = """You are writing rationale training data for AVeriTeC fact verification.

The evidence text is a noisy Q/A bundle. Extract only the decisive fact and write exactly three rationales in JSON.

Task definitions:
- positive_rationale: a grounded rationale that correctly supports the gold label.
- negative_contradiction: a believable but wrong rationale that changes exactly one decisive fact and therefore argues for the opposite verdict.
- negative_unsupported: a believable rationale that keeps the decisive evidence fact true but reaches the gold verdict only by adding one unstated assumption.

Hard rules:
- Each rationale must be exactly 2 sentences.
- Sentence 1 must name one decisive fact with a concrete anchor such as a number, date, named entity, place, study, or quoted denial when available.
- Sentence 2 must give the conclusion.
- positive_rationale must conclude with the gold verdict.
- negative_contradiction must conclude with the opposite verdict.
- negative_unsupported must keep the gold verdict but depend on one missing assumption that the evidence never states.
- negative_contradiction and negative_unsupported must be different error types, not paraphrases of each other.
- Do not reuse a full sentence across rationales.
- Do not use meta-commentary such as "someone might", "this is not supported by the evidence", "however this is wrong", "the claim is supported, not contradicted", or "this weak rationale".
- Do not copy long spans of the evidence.
- Keep the language concrete and claim-specific. No filler.
- Return valid JSON only.

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


LIGHT_FEWSHOT_SYSTEM_PROMPT = """You are writing rationale training data for AVeriTeC fact verification.

Use the examples only to learn the difference between the three rationale types. Do not copy their topic-specific phrases.

Task definitions:
- positive_rationale: a grounded rationale that correctly supports the gold label.
- negative_contradiction: a believable but wrong rationale that changes exactly one decisive fact and therefore argues for the opposite verdict.
- negative_unsupported: a believable rationale that keeps the decisive evidence fact true but reaches the gold verdict only by adding one unstated assumption.

Hard rules:
- Each rationale must be exactly 2 sentences.
- Sentence 1 must name one decisive fact with a concrete anchor.
- Sentence 2 must give the conclusion.
- positive_rationale must conclude with the gold verdict.
- negative_contradiction must conclude with the opposite verdict.
- negative_unsupported must keep the gold verdict but depend on one missing assumption.
- negative_contradiction and negative_unsupported must be different error types.
- Do not reuse a full sentence across rationales.
- Do not use meta-commentary or filler.
- Return valid JSON only.

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


RULES_ONLY_V3_SYSTEM_PROMPT = """You are writing rationale training data for AVeriTeC fact verification.

The evidence text is a noisy Q/A bundle. It may already contain a summary like "the claim is refuted" or "the answer shows". Ignore those summary phrases and use the underlying factual anchor instead.

Task definitions:
- positive_rationale: a grounded rationale that uses a true decisive fact and ends with the gold verdict.
- negative_contradiction: a believable but wrong rationale that changes exactly one decisive fact and ends with the opposite verdict.
- negative_unsupported: a believable rationale that keeps the true decisive fact but reaches the gold verdict only through one unstated assumption.

Hard rules:
- Each rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase one decisive fact from the evidence without copying Q:/A: markers or verdict summaries from the evidence.
- positive_rationale sentence 2 must be exactly the required gold-verdict sentence.
- negative_contradiction sentence 2 must be exactly the required opposite-verdict sentence.
- negative_unsupported sentence 2 must start with the required unsupported prefix and include exactly one unstated assumption.
- positive_rationale and negative_unsupported must share the same true fact anchor.
- negative_contradiction must alter exactly one fact anchor, not merely reverse the conclusion.
- Do not repeat a full sentence across rationales.
- Do not use meta-commentary or filler.
- Return valid JSON only.

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


MICRO_FEWSHOT_V3_SYSTEM_PROMPT = """You are writing rationale training data for AVeriTeC fact verification.

Use the tiny pattern examples only to learn the structural difference between the three rationale types. Do not copy their nouns, numbers, or assumptions.

Task definitions:
- positive_rationale: a grounded rationale that uses a true decisive fact and ends with the gold verdict.
- negative_contradiction: a believable but wrong rationale that changes exactly one decisive fact and ends with the opposite verdict.
- negative_unsupported: a believable rationale that keeps the true decisive fact but reaches the gold verdict only through one unstated assumption.

Hard rules:
- Each rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase one decisive fact from the evidence without copying Q:/A: markers or verdict summaries from the evidence.
- positive_rationale sentence 2 must be exactly the required gold-verdict sentence.
- negative_contradiction sentence 2 must be exactly the required opposite-verdict sentence.
- negative_unsupported sentence 2 must start with the required unsupported prefix and include exactly one unstated assumption.
- positive_rationale and negative_unsupported must share the same true fact anchor.
- negative_contradiction must alter exactly one fact anchor.
- Do not repeat a full sentence across rationales.
- Return valid JSON only.

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


DECOUPLED_POSITIVE_SYSTEM_PROMPT = """You write exactly one grounded rationale for AVeriTeC fact verification.

The evidence text is a noisy Q/A bundle. Ignore any summary phrases such as "the claim is refuted", "the answer shows", or "the evidence states". Recover the underlying factual anchor instead.

Hard rules:
- Return valid JSON only.
- Output keys must be: fact_anchor, rationale.
- fact_anchor must be a short factual anchor, not a verdict statement.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the same fact_anchor.
- Sentence 2 must explain why the fact matches or conflicts with the claim.
- Do not use Q: or A: markers.
- Do not use the words supported, refuted, true, or false.
- Do not copy long spans of the evidence.
- No meta-commentary or filler.
"""


DECOUPLED_CONTRADICTION_SYSTEM_PROMPT = """You write exactly one contradiction rationale for AVeriTeC fact verification.

You will be given a true fact anchor from the evidence. Your job is to change exactly one decisive detail and then write a plausible but wrong rationale.

Hard rules:
- Return valid JSON only.
- Output keys must be: altered_fact, rationale.
- altered_fact must differ from the true fact anchor by exactly one number, date, entity, status, quote detail, or scope detail.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the altered_fact.
- Sentence 2 must explain why that altered fact would make the claim look correct or incorrect.
- Do not mention that the evidence actually says otherwise.
- Do not use Q: or A: markers.
- Do not use the words supported, refuted, true, or false.
- No meta-commentary or filler.
"""


DECOUPLED_UNSUPPORTED_SYSTEM_PROMPT = """You write exactly one unsupported rationale for AVeriTeC fact verification.

You will be given a true fact anchor from the evidence. Keep that fact true, but make the reasoning depend on exactly one missing assumption.

Hard rules:
- Return valid JSON only.
- Output keys must be: missing_assumption, rationale.
- missing_assumption must be one short assumption that the evidence never states.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the same true fact anchor used in the grounded rationale.
- Sentence 2 must start exactly with: "That reasoning only works if"
- Sentence 2 must contain the missing assumption and nothing about whether the evidence states it.
- Do not use Q: or A: markers.
- Do not use the words supported, refuted, true, or false.
- No meta-commentary or filler.
"""


DECOUPLED_GENERIC_NEGATIVE_SYSTEM_PROMPT = """You write exactly one hard negative rationale for AVeriTeC fact verification.

You will be given a true fact anchor and a grounded rationale. Your job is to write one plausible but unreliable negative rationale.

Allowed failure modes:
- contradiction: change exactly one decisive fact and argue for the opposite verdict
- unsupported: keep the true decisive fact but make the conclusion depend on exactly one unstated assumption

Hard rules:
- Return valid JSON only.
- Output keys must be: error_mode, candidate_label, rationale.
- error_mode must be either contradiction or unsupported.
- candidate_label must be either SUPPORTS or REFUTES.
- If error_mode is contradiction, candidate_label must be the opposite of the gold label.
- If error_mode is unsupported, candidate_label must stay the same as the gold label.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase one decisive fact. For contradiction, use the altered fact. For unsupported, use the same true fact anchor.
- If error_mode is contradiction and candidate_label is SUPPORTS, sentence 2 must start exactly with: "That matches the claim because"
- If error_mode is contradiction and candidate_label is REFUTES, sentence 2 must start exactly with: "That conflicts with the claim because"
- If error_mode is unsupported, sentence 2 must start exactly with: "That reasoning only works if"
- Do not mention that the evidence says otherwise or that something is missing.
- Do not use Q: or A: markers.
- Do not use the words supported, refuted, true, or false.
- No meta-commentary or filler.
"""


SELF_ERROR_RETRIEVAL_POSITIVE_SYSTEM_PROMPT = """You write exactly one corrected grounded rationale for AVeriTeC fact verification.

You will be given:
- the current claim and evidence
- the model's current first-pass wrong prediction and rationale on this sample
- retrieved correct first-pass examples from semantically similar samples

Use the retrieved examples only as pattern references for how a correct rationale should look. They are not evidence for the current sample.

Hard rules:
- Return valid JSON only.
- Output keys must be: fact_anchor, rationale.
- fact_anchor must be one short decisive fact for the current sample only.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the same fact_anchor.
- Sentence 2 must start exactly with the required gold-label prefix.
- Fix the mistaken step in the current first-pass rationale, but do not mention that it was wrong.
- Do not copy names, numbers, dates, or domain phrases from retrieved examples unless they belong to the current sample.
- Do not mention retrieved examples.
- Do not use Q: or A: markers.
- Do not use the words supported, refuted, true, or false.
- No meta-commentary or filler.
"""


SELF_ERROR_RETRIEVAL_NEGATIVE_SYSTEM_PROMPT = """You write exactly one plausible mistaken rationale for AVeriTeC fact verification.

You will be given:
- the current claim and evidence
- the model's current first-pass correct prediction and rationale on this sample
- retrieved wrong first-pass examples from semantically similar samples

Use the retrieved examples only as error-pattern references. They are not evidence for the current sample.

Hard rules:
- Return valid JSON only.
- Output keys must be: mistaken_anchor, rationale.
- mistaken_anchor must be one short mistaken fact or mistaken interpretation for the current sample only.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the mistaken_anchor.
- Sentence 2 must start exactly with the required opposite-label prefix.
- Borrow only the style of mistake from the retrieved wrong examples, not their topic words or facts.
- Do not mention the true evidence, the retrieved examples, or that anything is wrong.
- Do not use Q: or A: markers.
- Do not use the words supported, refuted, true, or false.
- No meta-commentary or filler.
"""


FIRSTPASS_SYSTEM_PROMPT = """You write exactly one claim decision for AVeriTeC fact verification.

The evidence text is a noisy Q/A bundle. Ignore any leading summary such as "the claim is refuted" or "the answer shows" and recover the decisive fact instead.

Hard rules:
- Return valid JSON only.
- Output keys must be: predicted_label, fact_anchor, rationale.
- predicted_label must be either SUPPORTS or REFUTES.
- fact_anchor must be one short decisive fact, not a verdict statement.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the same fact_anchor.
- If predicted_label is SUPPORTS, sentence 2 must start exactly with: "That matches the claim because"
- If predicted_label is REFUTES, sentence 2 must start exactly with: "That conflicts with the claim because"
- Do not use Q: or A: markers.
- Do not copy long spans of the evidence.
- No meta-commentary or filler.
"""


FIRSTPASS_MULTI_SYSTEM_PROMPT = """You write exactly one concise claim decision for AVeriTeC fact verification.

The evidence text is a noisy Q/A bundle. Ignore any leading verdict summary such as "the claim is refuted" or "the answer shows". Recover one decisive fact only.

Hard rules:
- Return valid JSON only.
- Output keys must be: predicted_label, fact_anchor, fact_sentence, verdict_sentence.
- predicted_label must be either SUPPORTS or REFUTES.
- Do not add any extra keys.
- fact_anchor must be one short decisive fact for the current sample only.
- fact_anchor must not contain Q: or A: markers.
- fact_sentence must be exactly 1 sentence and no more than 24 words.
- verdict_sentence must be exactly 1 sentence and no more than 24 words.
- fact_sentence must paraphrase the same fact_anchor and must not start with "That matches the claim because" or "That conflicts with the claim because".
- If predicted_label is SUPPORTS, verdict_sentence must start exactly with: "That matches the claim because"
- If predicted_label is REFUTES, verdict_sentence must start exactly with: "That conflicts with the claim because"
- Use only one of those two prefixes, never both.
- verdict_sentence must add the verdict explanation and must not repeat fact_sentence verbatim.
- Do not mention the claim text, the evidence text, or any verdict summary inside fact_anchor.
- Do not use Q: or A: markers.
- Do not copy long spans of the evidence.
- No meta-commentary, uncertainty language, or filler.
"""


FIRSTPASS_MULTI_VIEW_SPECS: list[dict[str, str]] = [
    {
        "name": "direct_evidence",
        "instruction": "Prefer the single most explicit evidence fact that directly decides the claim.",
    },
    {
        "name": "exact_detail",
        "instruction": "Prioritize the exact number, date, entity, quote, or status detail most likely to flip the verdict.",
    },
    {
        "name": "skeptical_check",
        "instruction": "Check whether the claim overstates, misstates, reverses, or overspecifies one decisive detail.",
    },
    {
        "name": "minimal_anchor",
        "instruction": "Use the shortest decisive anchor that alone determines the verdict. Avoid background facts.",
    },
]


CONTRADICTION_RETRIEVAL_SYSTEM_PROMPT = """You write exactly one contradiction hard negative for AVeriTeC fact verification.

You will be given:
- the current claim and evidence
- the true fact anchor and grounded rationale
- the model's first-pass verdict and rationale on this sample
- retrieved rationales from semantically similar samples

Use the retrieved samples only as error-pattern references. They are not evidence for the current sample.

Hard rules:
- Return valid JSON only.
- Output keys must be: altered_fact, rationale.
- altered_fact must differ from the true fact anchor by exactly one number, date, entity, status, quote detail, or scope detail.
- rationale must be exactly 2 sentences.
- Sentence 1 must paraphrase the altered_fact.
- Sentence 2 must explain why that altered fact would make the claim look correct or incorrect.
- If the current first-pass rationale is already wrong, keep only its useful mistaken step and rewrite it into a one-fact contradiction.
- If the current first-pass rationale is correct, borrow only the style of mistake from the retrieved wrong exemplars.
- Never copy topic words, names, or numbers from retrieved examples unless they also belong to the current sample.
- Do not mention the retrieved examples, the true evidence, or that something is wrong.
- Do not use Q: or A: markers.
- Do not use the words supported, refuted, true, or false.
- No meta-commentary or filler.
"""


CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "numeric_grounding": {
        "title": "Numeric Grounding",
        "description": "Use when the verdict depends on a number, percentage, rank, amount, or threshold.",
        "positive_rule": "Quote the decisive number and explain why it meets or fails the claimed threshold.",
        "contradiction_rule": "Change exactly one number, threshold, or comparison direction so the verdict flips.",
        "unsupported_rule": "Keep the cited number but add one unstated scope or trend assumption.",
        "example": {
            "claim": "Cory Booker has accepted over $400,000 from the pharmaceutical industry during his political career.",
            "label": "SUPPORTS",
            "evidence_text": "Q: How much did Cory Booker receive from pharmaceutical companies between 2013 and 2018? A: He received a total of $434,774.",
            "positive_rationale": "The evidence says Cory Booker received $434,774 from pharmaceutical companies between 2013 and 2018. Because $434,774 is more than $400,000, the claim is supported.",
            "negative_contradiction": "The evidence says Cory Booker received $334,774 from pharmaceutical companies between 2013 and 2018. Because $334,774 is below $400,000, the claim is false.",
            "negative_unsupported": "The evidence says Cory Booker received $434,774 from pharmaceutical companies between 2013 and 2018. Because all of that money came in a single election cycle, the claim is supported.",
        },
    },
    "quote_precision": {
        "title": "Quote Precision",
        "description": "Use when the claim hinges on an exact quote, reported statement, or verbal claim.",
        "positive_rule": "Anchor the rationale in the exact quoted content or the verified factual mismatch that makes the quote inaccurate.",
        "contradiction_rule": "Flip one quoted detail such as the number, speaker, or wording so the opposite verdict becomes plausible.",
        "unsupported_rule": "Keep the verified fact but add an unstated intention, context, or paraphrase claim.",
        "example": {
            "claim": "TRUMP said If he was a great president (barack Obama), how come he left me 138 judges to appoint when everybody said that's the single most important thing a president of the United States has to do?",
            "label": "REFUTES",
            "evidence_text": "Q: How many judge vacancies were there when Donald Trump took office? A: 112.",
            "positive_rationale": "The evidence says there were 112 judicial vacancies when Trump took office. Because the quoted statement claims Obama left him 138 judges to appoint, the claim is refuted.",
            "negative_contradiction": "The evidence says there were 138 judicial vacancies when Trump took office. That would make the quoted statement accurate, so the claim is supported.",
            "negative_unsupported": "The evidence says there were 112 judicial vacancies when Trump took office. Because Obama intentionally kept 138 seats open for Trump, the quoted statement is accurate.",
        },
    },
    "policy_scope": {
        "title": "Policy Scope",
        "description": "Use when the claim is about a law, order, rule, ban, penalty, or who a policy applies to.",
        "positive_rule": "State the policy status and its scope clearly, including where or to whom it applies.",
        "contradiction_rule": "Flip one scope or status fact such as some/all, proposed/enacted, advisory/law, or optional/mandatory.",
        "unsupported_rule": "Keep the policy direction but add one unstated expansion about coverage, enforcement, or universality.",
        "example": {
            "claim": "Stay-at-home orders actually are the law of these states.",
            "label": "SUPPORTS",
            "evidence_text": "Q: Are there any states in the U.S. that view stay-at-home orders as laws? A: Some of those states include California, Illinois, Hawaii, and Delaware.",
            "positive_rationale": "The evidence names states such as California, Illinois, Hawaii, and Delaware where stay-at-home orders were treated as law. That supports the claim that these orders were the law in those states.",
            "negative_contradiction": "The evidence says stay-at-home orders in states such as California and Illinois were only public-health advice. Because they were not legally binding, the claim is false.",
            "negative_unsupported": "The evidence names several states where stay-at-home orders were law. Because every U.S. state adopted the same legally binding rule, the claim is supported.",
        },
    },
    "temporal_event_status": {
        "title": "Temporal Or Event Status",
        "description": "Use when the claim turns on whether something happened, launched, closed, joined, died, or changed status at a particular time.",
        "positive_rule": "Cite the decisive date or status change and connect it directly to the claim.",
        "contradiction_rule": "Flip one date or status fact such as open/closed, joined/denied, before/after.",
        "unsupported_rule": "Keep the verified timeline but add one unstated causal or current-status assumption.",
        "example": {
            "claim": "China has closed down its last makeshift coronavirus hospital in Wuhan as there is not enough new cases to support them.",
            "label": "SUPPORTS",
            "evidence_text": "Q: How many coronavirus hospitals are open in Wuhan, China? A: The last two of 16 makeshift hospitals were closed on 10 March 2020. Q: What happened later in Hubei? A: On 18 March 2020, no new Covid-19 cases were reported in the province for the first time since the outbreak began.",
            "positive_rationale": "The evidence says Wuhan's last two makeshift hospitals closed on 10 March 2020. It also reports that Hubei later recorded no new Covid-19 cases, so the claim is supported.",
            "negative_contradiction": "The evidence says two makeshift hospitals in Wuhan remained open after 10 March 2020. Because the last temporary hospitals had not closed, the claim is false.",
            "negative_unsupported": "The evidence says Wuhan's last makeshift hospitals closed on 10 March 2020. Because the virus had completely disappeared from all of China that same day, the claim is supported.",
        },
    },
    "identity_background": {
        "title": "Identity Or Background",
        "description": "Use when the claim hinges on who or what an entity is, where it is from, or a defining historical attribute.",
        "positive_rule": "Name the decisive identity fact and explain why it matches or conflicts with the claim.",
        "contradiction_rule": "Swap one entity, role, location, or defining attribute so the verdict flips.",
        "unsupported_rule": "Keep the verified identity fact but add one unstated association or prestige claim.",
        "example": {
            "claim": "Mombasa is Kenya's oldest town.",
            "label": "REFUTES",
            "evidence_text": "Q: In UNESCO's World Heritage list, what did Kenya say was the oldest town? A: Lamu Old Town, 340 kilometers north-east of Mombasa.",
            "positive_rationale": "The evidence identifies Lamu Old Town, not Mombasa, as Kenya's oldest town. That directly refutes the claim.",
            "negative_contradiction": "The evidence identifies Mombasa as Kenya's oldest town, with Lamu founded later. That would support the claim.",
            "negative_unsupported": "The evidence identifies Lamu Old Town as Kenya's oldest town. Because Mombasa is Kenya's largest coastal city, it is also the oldest town.",
        },
    },
    "causal_medical": {
        "title": "Causal Or Medical",
        "description": "Use when the claim is about a medical effect, scientific relationship, treatment result, or disease mechanism.",
        "positive_rule": "Anchor the rationale in the most decisive study, retraction, or expert finding and state the causal conclusion clearly.",
        "contradiction_rule": "Reverse one study outcome, causal direction, or treatment effect so the verdict flips.",
        "unsupported_rule": "Keep the main study finding but add one broader medical claim that the evidence never establishes.",
        "example": {
            "claim": "MMR vaccine does not cause autism in children.",
            "label": "SUPPORTS",
            "evidence_text": "Q: What does recent research show? A: A 10-year study of more than 600,000 children found no link between MMR vaccination and autism. Q: What happened to the 1998 Lancet paper claiming a link? A: It was later retracted.",
            "positive_rationale": "The evidence cites a 10-year study of more than 600,000 children that found no link between MMR vaccination and autism. It also says the 1998 paper claiming a link was retracted, so the claim is supported.",
            "negative_contradiction": "The evidence cites a 10-year study of more than 600,000 children that found higher autism risk after MMR vaccination. That would show the claim is false.",
            "negative_unsupported": "The evidence cites a large study finding no link between MMR vaccination and autism. Because the vaccine also improves children's neurological development, the claim is supported.",
        },
    },
    "media_context": {
        "title": "Media Context",
        "description": "Use when the claim is about what a photo, video, or screenshot shows or proves.",
        "positive_rule": "State what the media-related evidence actually establishes and what claim it confirms or refutes.",
        "contradiction_rule": "Flip one media fact such as who appears, what happened, or whether the event occurred.",
        "unsupported_rule": "Keep the media fact but add one unstated backstory, motive, or hidden context.",
        "example": {
            "claim": "Photo shows Kanhaiya Kumar pulling out of election due to health reasons, appeals to vote for RJD's Tanvir Hasan.",
            "label": "REFUTES",
            "evidence_text": "Q: Did Kanhaiya Kumar pull out of the elections? A: No. He did not withdraw; he contested and lost.",
            "positive_rationale": "The evidence says Kanhaiya Kumar did not withdraw from the election and instead contested and lost. That means the photo claim is false.",
            "negative_contradiction": "The evidence says Kanhaiya Kumar withdrew before the vote and asked supporters to back Tanvir Hasan. That would support the claim.",
            "negative_unsupported": "The evidence says Kanhaiya Kumar contested and lost the election. Because the photo was edited after he withdrew for health reasons, the claim is true.",
        },
    },
}


LIGHT_FEWSHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "claim": "The survey found more than 60% approval for the measure.",
        "label": "SUPPORTS",
        "evidence_text": "Q: What share of respondents approved the measure? A: The survey reported 62% approval and 38% opposition.",
        "positive_rationale": "The evidence reports 62% approval for the measure. Because 62% is above 60%, the claim is supported.",
        "negative_contradiction": "The evidence reports 52% approval for the measure. Because 52% is below 60%, the claim is refuted.",
        "negative_unsupported": "The evidence reports 62% approval for the measure. That would support the claim only if the same approval level held across every region, which the evidence never states.",
    },
    {
        "claim": "The museum closed in 2022.",
        "label": "REFUTES",
        "evidence_text": "Q: When did the museum close? A: City records show the museum stayed open through 2022 and closed in March 2023.",
        "positive_rationale": "The evidence says the museum remained open through 2022 and closed in March 2023. Because it did not close in 2022, the claim is refuted.",
        "negative_contradiction": "The evidence says the museum closed in March 2022. Because that matches the claim, the claim is supported.",
        "negative_unsupported": "The evidence says the museum stayed open through 2022 and closed in March 2023. That would refute the claim only if no temporary closure happened in 2022, which the evidence never states.",
    },
]


MICRO_FEWSHOT_PATTERN_EXAMPLES_V3: list[dict[str, Any]] = [
    {
        "claim": "The record says the value exceeded 60.",
        "label": "SUPPORTS",
        "evidence_text": "The record says the value was 62.",
        "positive_rationale": "The record says the value was 62. Therefore, the claim is supported.",
        "negative_contradiction": "The record says the value was 52. Therefore, the claim is refuted.",
        "negative_unsupported": "The record says the value was 62. That would make the claim supported only if the value applied to the full target group.",
    },
    {
        "claim": "The archive shows the site closed in 2022.",
        "label": "REFUTES",
        "evidence_text": "The archive shows the site stayed open through 2022 and closed in 2023.",
        "positive_rationale": "The archive shows the site stayed open through 2022 and closed in 2023. Therefore, the claim is refuted.",
        "negative_contradiction": "The archive shows the site closed in 2022. Therefore, the claim is supported.",
        "negative_unsupported": "The archive shows the site stayed open through 2022 and closed in 2023. That would make the claim refuted only if the archive captured every earlier shutdown.",
    },
]


def infer_averitec_prompt_category(claim: str, evidence_text: str = "") -> str:
    claim_text = claim.lower()
    evidence_text = evidence_text.lower()
    if re.search(
        r"\b(image|photo|video|picture|screenshot|footage|clip|viral photo|viral video)\b|(?:image|photo|video|picture|screenshot|footage)\s+shows",
        claim_text,
    ):
        return "media_context"
    if re.search(
        r"\bsaid\b|\bclaimed\b|\btweeted\b|\bposted\b|\bquote\b|\bquoted\b|\baccording to\b",
        claim_text,
    ):
        return "quote_precision"
    if re.search(
        r"\b(law|rule|policy|order|act|ban|banned|illegal|legal|mandatory|required|funding|fine|jail|prison|sentence|court|allowed|allow|forbid|prohibit)\b",
        claim_text,
    ):
        return "policy_scope"
    if re.search(
        r"\b(died|dead|death|joined|join|launched|launch|closed|open|opened|withdrew|withdraw|withdrawn|endorsed|endorse|former|last year|this year|yesterday|today|since|before|after)\b",
        claim_text,
    ):
        return "temporal_event_status"
    if re.search(
        r"\b(vaccine|virus|covid|coronavirus|flu|disease|drug|medical|hospital|pregnan|childbirth|infection|infected|spread|risk|treat|treatment|symptom|doctor|patient|autism|asthma|immunity|immune)\b",
        claim_text,
    ):
        return "causal_medical"
    if re.search(
        r"((?<!covid-)(?<!covid )\b\d[\d.,]*\b|%|percent|percentage|million|billion|thousand|hundred|half|third|quarter|double|triple|times|rate|average|median|majority|minority|more likely|less likely|ranked|rank)\b",
        claim_text,
    ):
        return "numeric_grounding"
    if re.search(
        r"\b(image|photo|video|picture|screenshot|footage)\b",
        evidence_text,
    ):
        return "media_context"
    if re.search(
        r"\b(vaccine|virus|covid|coronavirus|flu|disease|drug|medical|hospital|autism|immunity)\b",
        evidence_text,
    ):
        return "causal_medical"
    if re.search(
        r"((?<!covid-)(?<!covid )\b\d[\d.,]*\b|%|percent|percentage|million|billion|thousand|hundred|ranked|rank)\b",
        evidence_text,
    ):
        return "numeric_grounding"
    return "identity_background"


def prepare_averitec_firstpass_evidence_text(evidence_text: str, max_chars: int = 2200) -> str:
    cleaned = re.sub(r"\s+", " ", evidence_text or "").strip()
    if "Q:" in cleaned:
        cleaned = cleaned[cleaned.index("Q:") :].strip()
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = cleaned.rfind(" Q:", 0, max_chars)
    if cutoff != -1 and cutoff >= int(max_chars * 0.65):
        return cleaned[:cutoff].strip()
    return cleaned[:max_chars].rstrip()


def _opposite_label(label: str) -> str:
    if label == "SUPPORTS":
        return "REFUTES"
    if label == "REFUTES":
        return "SUPPORTS"
    return "OPPOSITE"


def _verdict_phrase(label: str) -> str:
    if label == "SUPPORTS":
        return "the claim is supported"
    if label == "REFUTES":
        return "the claim is refuted"
    return "the verdict flips"


def _exact_verdict_sentence(label: str) -> str:
    if label == "SUPPORTS":
        return "Therefore, the claim is supported."
    if label == "REFUTES":
        return "Therefore, the claim is refuted."
    return "Therefore, the verdict flips."


def _unsupported_prefix(label: str) -> str:
    if label == "SUPPORTS":
        return "That would make the claim supported only if"
    if label == "REFUTES":
        return "That would make the claim refuted only if"
    return "That would make the verdict flip only if"


def _match_or_conflict_prefix(label: str) -> str:
    if label == "SUPPORTS":
        return "That matches the claim because"
    if label == "REFUTES":
        return "That conflicts with the claim because"
    return "That changes the verdict because"


def _opposite_reasoning_prefix(label: str) -> str:
    if label == "SUPPORTS":
        return "That would make the claim look correct because"
    if label == "REFUTES":
        return "That would make the claim look incorrect because"
    return "That would change the verdict because"


def _format_example_json(example: dict[str, Any]) -> str:
    return json.dumps(
        {
            "positive_rationale": example["positive_rationale"],
            "negative_contradiction": example["negative_contradiction"],
            "negative_unsupported": example["negative_unsupported"],
        },
        ensure_ascii=False,
        indent=2,
    )


def _format_retrieval_exemplars(exemplars: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, exemplar in enumerate(exemplars, start=1):
        correctness = "correct" if exemplar.get("is_correct") else "wrong"
        lines.extend(
            [
                f"Example {index}:",
                f"- id: {exemplar['id']}",
                f"- category: {exemplar.get('prompt_category', 'unknown')}",
                f"- gold_label: {exemplar['gold_label']}",
                f"- predicted_label: {exemplar['predicted_label']}",
                f"- correctness: {correctness}",
                f"- claim: {exemplar['claim']}",
                f"- fact_anchor: {exemplar['fact_anchor']}",
                f"- rationale: {exemplar['rationale']}",
            ]
        )
    return "\n".join(lines)


def build_averitec_quality_prompt(sample: dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    example = spec["example"]
    example_json = json.dumps(
        {
            "positive_rationale": example["positive_rationale"],
            "negative_contradiction": example["negative_contradiction"],
            "negative_unsupported": example["negative_unsupported"],
        },
        ensure_ascii=False,
        indent=2,
    )
    prompt = f"""Dataset: AVeriTeC

This sample belongs to the category: {spec['title']}
Category description: {spec['description']}

Category-specific writing pattern:
- positive_rationale: {spec['positive_rule']}
- negative_contradiction: {spec['contradiction_rule']}
- negative_unsupported: {spec['unsupported_rule']}

Worked example:
Claim: {example['claim']}
Gold label: {example['label']}
Evidence text: {example['evidence_text']}
Correct JSON:
{example_json}

Now write rationales for the following sample.

Claim: {sample['claim']}
Gold label: {sample['label']}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return SYSTEM_PROMPT, prompt, {
        "prompt_library": PROMPT_LIBRARY_NAME,
        "prompt_category": category,
    }


def build_averitec_rules_only_v2_prompt(
    sample: dict[str, Any]
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    gold_label = sample["label"]
    opposite_label = _opposite_label(gold_label)
    gold_verdict_phrase = _verdict_phrase(gold_label)
    opposite_verdict_phrase = _verdict_phrase(opposite_label)
    prompt = f"""Dataset: AVeriTeC

This sample belongs to the category: {spec['title']}
Category description: {spec['description']}

Category-specific writing pattern:
- positive_rationale: {spec['positive_rule']}
- negative_contradiction: {spec['contradiction_rule']}
- negative_unsupported: {spec['unsupported_rule']}

Verdict targets for this sample:
- positive_rationale must conclude: {gold_verdict_phrase}
- negative_contradiction must conclude: {opposite_verdict_phrase}
- negative_unsupported must still conclude: {gold_verdict_phrase}

Before you answer, enforce these checks:
1. positive_rationale uses a true decisive fact from the evidence.
2. negative_contradiction changes exactly one decisive fact and no more.
3. negative_unsupported keeps the decisive fact true, but the conclusion works only because of one added assumption not stated in the evidence.
4. negative_contradiction and negative_unsupported must not share the same final logic.
5. No rationale may repeat another rationale sentence verbatim.

Claim: {sample['claim']}
Gold label: {gold_label}
Opposite label for negative_contradiction: {opposite_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return RULES_ONLY_SYSTEM_PROMPT, prompt, {
        "prompt_library": RULES_ONLY_PROMPT_LIBRARY_NAME,
        "prompt_category": category,
    }


def build_averitec_lightfewshot_v2_prompt(
    sample: dict[str, Any]
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    gold_label = sample["label"]
    opposite_label = _opposite_label(gold_label)
    gold_verdict_phrase = _verdict_phrase(gold_label)
    opposite_verdict_phrase = _verdict_phrase(opposite_label)
    formatted_examples = []
    for index, example in enumerate(LIGHT_FEWSHOT_EXAMPLES, start=1):
        formatted_examples.append(
            "\n".join(
                [
                    f"Mini example {index}:",
                    f"Claim: {example['claim']}",
                    f"Gold label: {example['label']}",
                    f"Evidence text: {example['evidence_text']}",
                    "Correct JSON:",
                    _format_example_json(example),
                ]
            )
        )
    examples_block = "\n\n".join(formatted_examples)
    prompt = f"""Dataset: AVeriTeC

This sample belongs to the category: {spec['title']}
Category description: {spec['description']}

Category-specific writing pattern:
- positive_rationale: {spec['positive_rule']}
- negative_contradiction: {spec['contradiction_rule']}
- negative_unsupported: {spec['unsupported_rule']}

Mini examples for type separation only:
{examples_block}

Use the mini examples only to understand the error types.
- Do not copy their entities, domains, or phrases.
- Keep the same structural distinction:
  positive_rationale = true decisive fact -> gold verdict
  negative_contradiction = one altered fact -> opposite verdict
  negative_unsupported = true decisive fact -> gold verdict only because of one unstated assumption

Verdict targets for this sample:
- positive_rationale must conclude: {gold_verdict_phrase}
- negative_contradiction must conclude: {opposite_verdict_phrase}
- negative_unsupported must still conclude: {gold_verdict_phrase}

Claim: {sample['claim']}
Gold label: {gold_label}
Opposite label for negative_contradiction: {opposite_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return LIGHT_FEWSHOT_SYSTEM_PROMPT, prompt, {
        "prompt_library": LIGHT_FEWSHOT_PROMPT_LIBRARY_NAME,
        "prompt_category": category,
    }


def build_averitec_rules_only_v3_prompt(
    sample: dict[str, Any]
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    gold_label = sample["label"]
    opposite_label = _opposite_label(gold_label)
    prompt = f"""Dataset: AVeriTeC

This sample belongs to the category: {spec['title']}
Category description: {spec['description']}

Category-specific writing pattern:
- positive_rationale: {spec['positive_rule']}
- negative_contradiction: {spec['contradiction_rule']}
- negative_unsupported: {spec['unsupported_rule']}

Exact sentence-2 constraints for this sample:
- positive_rationale sentence 2 must be exactly: {_exact_verdict_sentence(gold_label)}
- negative_contradiction sentence 2 must be exactly: {_exact_verdict_sentence(opposite_label)}
- negative_unsupported sentence 2 must start with: {_unsupported_prefix(gold_label)}

Before you answer, enforce these checks:
1. Ignore any evidence prose that already says "the claim is supported/refuted" and recover the underlying fact.
2. positive_rationale sentence 1 and negative_unsupported sentence 1 must use the same true fact anchor.
3. negative_contradiction sentence 1 must change exactly one number, date, entity, status, quote detail, or scope fact.
4. No rationale may contain Q: or A:.
5. No two rationales may share an identical sentence.

Claim: {sample['claim']}
Gold label: {gold_label}
Opposite label for negative_contradiction: {opposite_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return RULES_ONLY_V3_SYSTEM_PROMPT, prompt, {
        "prompt_library": RULES_ONLY_V3_PROMPT_LIBRARY_NAME,
        "prompt_category": category,
    }


def build_averitec_microfewshot_v3_prompt(
    sample: dict[str, Any]
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    gold_label = sample["label"]
    opposite_label = _opposite_label(gold_label)
    formatted_examples = []
    for index, example in enumerate(MICRO_FEWSHOT_PATTERN_EXAMPLES_V3, start=1):
        formatted_examples.append(
            "\n".join(
                [
                    f"Pattern example {index}:",
                    f"Claim: {example['claim']}",
                    f"Gold label: {example['label']}",
                    f"Evidence text: {example['evidence_text']}",
                    "Correct JSON:",
                    _format_example_json(example),
                ]
            )
        )
    prompt = f"""Dataset: AVeriTeC

This sample belongs to the category: {spec['title']}
Category description: {spec['description']}

Category-specific writing pattern:
- positive_rationale: {spec['positive_rule']}
- negative_contradiction: {spec['contradiction_rule']}
- negative_unsupported: {spec['unsupported_rule']}

Tiny pattern examples:
{chr(10).join(chr(10).join([block, ""]) for block in formatted_examples).strip()}

Use the tiny pattern examples only for structure.
- Do not reuse their nouns, domains, or assumption phrases.
- Do not mention "record", "archive", "full target group", or "earlier shutdown" unless the evidence itself requires them.

Exact sentence-2 constraints for this sample:
- positive_rationale sentence 2 must be exactly: {_exact_verdict_sentence(gold_label)}
- negative_contradiction sentence 2 must be exactly: {_exact_verdict_sentence(opposite_label)}
- negative_unsupported sentence 2 must start with: {_unsupported_prefix(gold_label)}

Before you answer, enforce these checks:
1. Ignore any evidence prose that already says "the claim is supported/refuted" and recover the underlying fact.
2. positive_rationale sentence 1 and negative_unsupported sentence 1 must use the same true fact anchor.
3. negative_contradiction sentence 1 must change exactly one number, date, entity, status, quote detail, or scope fact.
4. No rationale may contain Q: or A:.
5. No two rationales may share an identical sentence.

Claim: {sample['claim']}
Gold label: {gold_label}
Opposite label for negative_contradiction: {opposite_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return MICRO_FEWSHOT_V3_SYSTEM_PROMPT, prompt, {
        "prompt_library": MICRO_FEWSHOT_V3_PROMPT_LIBRARY_NAME,
        "prompt_category": category,
    }


def build_averitec_decoupled_positive_prompt(
    sample: dict[str, Any]
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    label = str(sample["label"]).strip().upper()
    prompt = f"""Dataset: AVeriTeC

Rationale type: grounded positive rationale
Category: {spec['title']}
Category-specific rule: {spec['positive_rule']}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{_match_or_conflict_prefix(label)}"

Additional checks:
1. Ignore leading evidence summaries such as "the claim is refuted" or "the answer shows".
2. Extract one decisive fact only.
3. fact_anchor must not contain verdict words or Q:/A: markers.
4. rationale sentence 1 must paraphrase the fact_anchor, not copy it verbatim.

Claim: {sample['claim']}
Gold label: {label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return DECOUPLED_POSITIVE_SYSTEM_PROMPT, prompt, {
        "prompt_library": DECOUPLED_PROMPT_LIBRARY_NAME,
        "prompt_stage": "positive",
        "prompt_category": category,
    }


def build_averitec_decoupled_contradiction_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
    positive_rationale: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    opposite_label = _opposite_label(str(sample["label"]).strip().upper())
    prompt = f"""Dataset: AVeriTeC

Rationale type: contradiction hard negative
Category: {spec['title']}
Category-specific rule: {spec['contradiction_rule']}

True fact anchor from the grounded rationale:
{fact_anchor}

Grounded rationale for reference:
{positive_rationale}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{_opposite_reasoning_prefix(opposite_label)}"

Additional checks:
1. Change exactly one decisive detail from the true fact anchor.
2. Keep every other part as close as possible.
3. Do not mention the true fact anchor verbatim.
4. Do not use verdict words.

Claim: {sample['claim']}
Gold label: {sample['label']}
Opposite label target for this hard negative: {opposite_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return DECOUPLED_CONTRADICTION_SYSTEM_PROMPT, prompt, {
        "prompt_library": DECOUPLED_PROMPT_LIBRARY_NAME,
        "prompt_stage": "negative_contradiction",
        "prompt_category": category,
    }


def build_averitec_decoupled_unsupported_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
    positive_rationale: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    prompt = f"""Dataset: AVeriTeC

Rationale type: unsupported hard negative
Category: {spec['title']}
Category-specific rule: {spec['unsupported_rule']}

True fact anchor from the grounded rationale:
{fact_anchor}

Grounded rationale for reference:
{positive_rationale}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "That reasoning only works if"

Additional checks:
1. Sentence 1 must preserve the same true fact anchor as the grounded rationale.
2. The missing assumption must be one new condition that never appears in the evidence.
3. Do not use verdict words.
4. Do not mention that the evidence does or does not say the assumption.

Claim: {sample['claim']}
Gold label: {sample['label']}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return DECOUPLED_UNSUPPORTED_SYSTEM_PROMPT, prompt, {
        "prompt_library": DECOUPLED_PROMPT_LIBRARY_NAME,
        "prompt_stage": "negative_unsupported",
        "prompt_category": category,
    }


def build_averitec_binary_generic_negative_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
    positive_rationale: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    gold_label = str(sample["label"]).strip().upper()
    opposite_label = _opposite_label(gold_label)
    prompt = f"""Dataset: AVeriTeC

Rationale type: single hard negative
Category: {spec['title']}
Category-specific contradiction option: {spec['contradiction_rule']}
Category-specific unsupported option: {spec['unsupported_rule']}

True fact anchor from the grounded rationale:
{fact_anchor}

Grounded rationale for reference:
{positive_rationale}

Your task:
1. Choose the stronger negative for this sample.
2. Use exactly one failure mode only: contradiction or unsupported.
3. If you choose contradiction, the candidate label must be {opposite_label}.
4. If you choose unsupported, the candidate label must be {gold_label}.

Additional checks:
1. Contradiction may change only one decisive fact.
2. Unsupported must keep the true fact anchor and add only one unstated assumption.
3. Do not use verdict words.
4. Do not mention the grounded rationale or the evidence directly.

Claim: {sample['claim']}
Gold label: {gold_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return DECOUPLED_GENERIC_NEGATIVE_SYSTEM_PROMPT, prompt, {
        "prompt_library": BINARY_GENERIC_PROMPT_LIBRARY_NAME,
        "prompt_stage": "negative_generic",
        "prompt_category": category,
    }


def build_averitec_self_error_positive_prompt(
    sample: dict[str, Any],
    firstpass_record: dict[str, Any],
    exemplars: list[dict[str, Any]],
    retrieval_pool_name: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    gold_label = str(sample["label"]).strip().upper()
    exemplar_block = _format_retrieval_exemplars(exemplars)
    prompt = f"""Dataset: AVeriTeC

Task: self-error retrieval correction
Category: {spec['title']}
Category-specific focus: {spec['positive_rule']}

Current sample first-pass prediction:
- predicted_label: {firstpass_record['predicted_label']}
- correctness_against_gold: wrong
- firstpass_fact_anchor: {firstpass_record['fact_anchor']}
- firstpass_rationale: {firstpass_record['rationale']}

Retrieved reference pool: {retrieval_pool_name}
Retrieved correct examples:
{exemplar_block}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{_match_or_conflict_prefix(gold_label)}"

Additional checks:
1. Write for the current sample only. Retrieved examples are pattern hints, not evidence.
2. Correct the mistaken step in the current first-pass rationale using the current evidence.
3. Keep the rationale concrete and decisive.
4. Do not merely swap "matches" and "conflicts" while keeping the rest of sentence 2 unchanged.
5. If the current first-pass rationale already states the right fact, rewrite sentence 2 with a fresh explanation of why that fact supports or refutes the claim.
6. Do not copy names, numbers, dates, or domain phrases from the retrieved examples unless they belong to the current sample.

Claim: {sample['claim']}
Gold label: {gold_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return SELF_ERROR_RETRIEVAL_POSITIVE_SYSTEM_PROMPT, prompt, {
        "prompt_library": SELF_ERROR_RETRIEVAL_BINARY_PROMPT_LIBRARY_NAME,
        "prompt_stage": "self_error_positive",
        "prompt_category": category,
        "retrieval_pool_name": retrieval_pool_name,
    }


def build_averitec_self_error_negative_prompt(
    sample: dict[str, Any],
    firstpass_record: dict[str, Any],
    exemplars: list[dict[str, Any]],
    retrieval_pool_name: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    gold_label = str(sample["label"]).strip().upper()
    opposite_label = _opposite_label(gold_label)
    exemplar_block = _format_retrieval_exemplars(exemplars)
    prompt = f"""Dataset: AVeriTeC

Task: self-error retrieval mistaken rationale
Category: {spec['title']}
Category-specific focus: {spec['contradiction_rule']}

Current sample first-pass prediction:
- predicted_label: {firstpass_record['predicted_label']}
- correctness_against_gold: correct
- firstpass_fact_anchor: {firstpass_record['fact_anchor']}
- firstpass_rationale: {firstpass_record['rationale']}

Retrieved reference pool: {retrieval_pool_name}
Retrieved wrong examples:
{exemplar_block}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{_opposite_reasoning_prefix(opposite_label)}"

Additional checks:
1. Write for the current sample only. Retrieved examples are error-pattern hints, not evidence.
2. Keep the mistake to one decisive mistaken step.
3. The resulting rationale must point to the opposite label of the gold label.
4. Do not just copy the current first-pass rationale and flip a verdict phrase.
5. mistaken_anchor must differ from the current first-pass fact anchor by one mistaken detail or one mistaken interpretation.
6. Do not copy names, numbers, dates, or domain phrases from the retrieved examples unless they belong to the current sample.

Claim: {sample['claim']}
Gold label: {gold_label}
Opposite label target for this mistaken rationale: {opposite_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return SELF_ERROR_RETRIEVAL_NEGATIVE_SYSTEM_PROMPT, prompt, {
        "prompt_library": SELF_ERROR_RETRIEVAL_BINARY_PROMPT_LIBRARY_NAME,
        "prompt_stage": "self_error_negative",
        "prompt_category": category,
        "retrieval_pool_name": retrieval_pool_name,
    }


def build_averitec_firstpass_prompt(
    sample: dict[str, Any]
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    prompt = f"""Dataset: AVeriTeC

Task: first-pass verdict and rationale
Category: {spec['title']}
Category-specific focus: {spec['positive_rule']}

Additional checks:
1. Do not use the gold label.
2. Ignore leading verdict summaries already written inside the evidence text.
3. Extract one decisive fact only.
4. fact_anchor must not contain verdict words or Q:/A: markers.

Claim: {sample['claim']}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return FIRSTPASS_SYSTEM_PROMPT, prompt, {
        "prompt_library": FIRSTPASS_PROMPT_LIBRARY_NAME,
        "prompt_stage": "firstpass",
        "prompt_category": category,
    }


def build_averitec_multi_firstpass_prompt(
    sample: dict[str, Any],
    view_name: str,
    attempt_index: int,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    view_spec = next(
        (item for item in FIRSTPASS_MULTI_VIEW_SPECS if item["name"] == view_name),
        FIRSTPASS_MULTI_VIEW_SPECS[0],
    )
    cleaned_evidence_text = prepare_averitec_firstpass_evidence_text(sample.get("evidence_text", ""))
    prompt = f"""Dataset: AVeriTeC

Task: repeated first-pass verdict and rationale
Pass index: {attempt_index}
Category: {spec['title']}
Category-specific focus: {spec['positive_rule']}
View: {view_spec['name']}
View-specific instruction: {view_spec['instruction']}

Additional checks:
1. Do not use the gold label.
2. Ignore leading verdict summaries already written inside the evidence text.
3. Extract one decisive fact only.
4. Keep fact_anchor short and concrete. No claim summary and no Q:/A: markers.
5. fact_sentence must state the fact only. verdict_sentence must give the verdict explanation.
6. fact_sentence must not start with a verdict prefix.
7. Do not produce both "matches" and "conflicts" in the same output.
8. Do not repeat fact_sentence inside verdict_sentence.
9. Do not flip the same fact_anchor into the opposite verdict. If the fact stays the same, the verdict must stay the same.

Claim: {sample['claim']}
Evidence text: {cleaned_evidence_text}

Return exactly this JSON shape and nothing else:
{{
  "predicted_label": "SUPPORTS or REFUTES",
  "fact_anchor": "...",
  "fact_sentence": "...",
  "verdict_sentence": "That matches the claim because ... / That conflicts with the claim because ..."
}}

Return JSON only.
"""
    return FIRSTPASS_MULTI_SYSTEM_PROMPT, prompt, {
        "prompt_library": FIRSTPASS_MULTI_PROMPT_LIBRARY_NAME,
        "prompt_stage": "firstpass_multi",
        "prompt_category": category,
        "view_name": view_spec["name"],
    }


def build_averitec_contradiction_retrieval_prompt(
    sample: dict[str, Any],
    fact_anchor: str,
    positive_rationale: str,
    firstpass_record: dict[str, Any],
    exemplars: list[dict[str, Any]],
    retrieval_pool_name: str,
) -> tuple[str, str, dict[str, str]]:
    category = infer_averitec_prompt_category(
        sample.get("claim", ""),
        sample.get("evidence_text", ""),
    )
    spec = CATEGORY_SPECS[category]
    opposite_label = _opposite_label(str(sample["label"]).strip().upper())
    correctness = "correct" if firstpass_record.get("is_correct") else "wrong"
    exemplar_block = _format_retrieval_exemplars(exemplars)
    prompt = f"""Dataset: AVeriTeC

Rationale type: retrieval-guided contradiction hard negative
Category: {spec['title']}
Category-specific rule: {spec['contradiction_rule']}

True fact anchor from the grounded rationale:
{fact_anchor}

Grounded rationale for reference:
{positive_rationale}

Current sample first-pass prediction:
- predicted_label: {firstpass_record['predicted_label']}
- correctness_against_gold: {correctness}
- firstpass_fact_anchor: {firstpass_record['fact_anchor']}
- firstpass_rationale: {firstpass_record['rationale']}

Retrieved reference pool: {retrieval_pool_name}
Retrieved reference examples:
{exemplar_block}

Sentence-2 requirement:
- Sentence 2 must start exactly with: "{_opposite_reasoning_prefix(opposite_label)}"

Additional checks:
1. Write for the current sample only. Retrieved examples are pattern hints, not evidence.
2. Change exactly one decisive detail from the true fact anchor and keep every other part as close as possible.
3. If the first-pass rationale is already wrong, distill that wrong step into a cleaner one-fact contradiction.
4. If the first-pass rationale is correct, borrow only the error pattern from the retrieved wrong examples.
5. Do not copy names, numbers, dates, or domain phrases from the retrieved examples unless they belong to the current sample.
6. Do not use verdict words.

Claim: {sample['claim']}
Gold label: {sample['label']}
Opposite label target for this hard negative: {opposite_label}
Evidence text: {sample['evidence_text']}

Return JSON only.
"""
    return CONTRADICTION_RETRIEVAL_SYSTEM_PROMPT, prompt, {
        "prompt_library": CONTRADICTION_RETRIEVAL_PROMPT_LIBRARY_NAME,
        "prompt_stage": "negative_contradiction_retrieval",
        "prompt_category": category,
        "retrieval_pool_name": retrieval_pool_name,
    }
