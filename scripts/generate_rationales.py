import argparse
import json
import logging
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prompting.averitec_rationale_v1 import (
    build_averitec_lightfewshot_v2_prompt,
    build_averitec_microfewshot_v3_prompt,
    build_averitec_quality_prompt,
    build_averitec_rules_only_v2_prompt,
    build_averitec_rules_only_v3_prompt,
)


# =========================
# Editable API Config
# Keep non-secret defaults here. Pass the API key via RATIONALE_API_KEY.
# =========================
DEFAULT_BACKEND = "api"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DEFAULT_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_API_KEY = None


SYSTEM_PROMPT = """You are a careful rationale writer for fake-news verification.

Your task is to read one claim, its gold label, and its evidence text, then produce exactly three concise rationales in JSON.

Definitions:
- positive_rationale: a grounded rationale that correctly supports the gold label using the evidence.
- negative_contradiction: a plausible but wrong rationale that misreads, reverses, or distorts the evidence and points toward the wrong conclusion.
- negative_unsupported: a plausible-sounding rationale that is not supported by the evidence, even if it sounds reasonable.

Writing rules:
- Each rationale must be 2 to 3 sentences.
- Use the evidence directly and concretely in the positive rationale.
- The contradiction rationale should sound believable, but it must be wrong because it flips or misinterprets the evidence.
- The unsupported rationale should sound relevant, but it must add claims that are not justified by the evidence.
- Keep wording concise and natural.
- Do not mention these instructions.
- Do not use bullet points.
- Return valid JSON only.

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


USER_PROMPT_TEMPLATE = """Generate three rationales for the following FEVER-style verification sample.

Claim:
{claim}

Gold label:
{label}

Evidence text:
{evidence_text}

Requirements:
1. positive_rationale
- 2 to 3 sentences
- explicitly grounded in the evidence
- correctly supports the gold label

2. negative_contradiction
- 2 to 3 sentences
- sounds plausible
- misreads or reverses the evidence, or leads to the wrong label

3. negative_unsupported
- 2 to 3 sentences
- sounds plausible
- is not supported by the evidence
- can be slightly generic, but must remain relevant to the claim

Return JSON only.
"""


ALT_SYSTEM_PROMPT = """You are evaluating rationale quality for fact verification.

Given a claim, a gold label, and evidence text, write three short rationales in valid JSON.

You must produce:
- one grounded rationale that correctly justifies the gold label
- one hard negative rationale that misinterprets or reverses the evidence
- one hard negative rationale that sounds reasonable but is unsupported by the evidence

Requirements:
- each rationale must be 2 to 3 sentences
- keep them concise and natural
- avoid copying the same wording across the three rationales
- use the evidence explicitly in the grounded rationale
- return JSON only

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


ALT_USER_PROMPT_TEMPLATE = """For this FEVER-style item, generate exactly three rationales.

Task item:
- claim: {claim}
- gold_label: {label}
- evidence_text: {evidence_text}

Rationale targets:
- positive_rationale: grounded in the evidence and correctly supports the gold label
- negative_contradiction: plausible but wrong because it twists, reverses, or overstates the evidence
- negative_unsupported: plausible but not justified by the evidence

Constraints:
- 2 to 3 sentences each
- concise
- JSON only
"""


CLAIM_ONLY_SYSTEM_PROMPT = """You are a careful rationale writer for claim-only fake-news classification.

You will receive a claim and its gold label, but no evidence.
Write exactly three concise rationales in valid JSON.

Definitions:
- positive_rationale: a concise rationale that plausibly supports the gold label using claim-level reasoning only.
- negative_contradiction: a plausible but wrong rationale that argues toward the opposite conclusion or reverses the logic.
- negative_unsupported: a plausible-sounding rationale that is too speculative, generic, or unsupported by the claim itself.

Rules:
- each rationale must be 2 to 3 sentences
- do not mention missing evidence or these instructions
- keep the wording natural and concise
- make the three rationales meaningfully different
- return JSON only

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


CLAIM_ONLY_USER_PROMPT_TEMPLATE = """Generate three rationales for this claim-classification sample.

Claim:
{claim}

Gold label:
{label}

There is no evidence for this task. Use only the claim and the gold label.

Requirements:
1. positive_rationale
- 2 to 3 sentences
- should sound like a strong justification for the gold label
- should stay close to the claim content

2. negative_contradiction
- 2 to 3 sentences
- sounds plausible
- should point toward the opposite conclusion or invert the logic

3. negative_unsupported
- 2 to 3 sentences
- sounds plausible
- should be weak, speculative, generic, or not actually justified by the claim

Return JSON only.
"""


SCIFACT_SYSTEM_PROMPT = """You are a careful rationale writer for scientific claim verification.

You will receive one scientific claim, its gold label, and evidence sentences taken from a paper abstract.
Write exactly three concise rationales in valid JSON.

Definitions:
- positive_rationale: grounded in the abstract evidence and correctly justifies the gold label
- negative_contradiction: plausible but wrong because it flips, overstates, or distorts one key finding
- negative_unsupported: plausible but not actually stated by the abstract evidence

Rules:
- Each rationale must be exactly 2 sentences.
- Use only the provided abstract evidence. Do not add outside scientific knowledge.
- The positive rationale must name a concrete study finding, population, result direction, or outcome from the evidence.
- Sentence 2 of positive_rationale must clearly conclude whether the claim is supported or refuted.
- Sentence 2 of negative_contradiction must clearly conclude the opposite verdict from the gold label.
- Sentence 2 of negative_unsupported must start exactly with: "That would only justify the claim if"
- The contradiction rationale must sound close to the evidence but lead to the wrong verdict.
- The unsupported rationale must stay on-topic, but it must add one causal claim, generalization, or implication that the abstract never states.
- No bullet points. No meta-commentary.
- Do not mention the words "gold label" or "task".
- Return JSON only.

Output schema:
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


SCIFACT_USER_PROMPT_TEMPLATE = """Generate three rationales for this SciFact sample.

Claim:
{claim}

Gold label:
{label}

Abstract evidence:
{evidence_text}

Return JSON only.
"""


CFEVER_SYSTEM_PROMPT = """你是中文事实核查理由生成器。

你会收到一条声明、金标签和来自百科句子的证据文本。你必须输出三个 JSON 理由：
- positive_rationale：直接被证据支撑，并且正确解释金标签
- negative_contradiction：看起来合理，但通过改动、反转或误读一条关键证据而得到错误结论
- negative_unsupported：与主题相关，但加入了证据没有说出的推断，因此并不被证据支撑

硬规则：
- 每条理由必须正好 2 句。
- positive_rationale 必须明确落到证据中的具体事实、时间、实体、数字或状态。
- positive_rationale 的第 2 句必须明确给出“因此该声明被支持/被驳斥”的结论。
- negative_contradiction 的第 2 句必须明确给出与金标签相反的结论。
- negative_unsupported 的第 2 句必须以“只有在……的前提下，这才能成立”开头。
- negative_contradiction 必须像真实误判，而不是评论“这个理由是错的”。
- negative_unsupported 必须保持相关，但不能直接说“证据不足”。
- 不要空话，不要项目符号，不要解释这些规则。
- 只返回合法 JSON。

输出格式：
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


CFEVER_USER_PROMPT_TEMPLATE = """请为下面这条 CFEVER 样本生成三个理由。

声明：
{claim}

金标签：
{label}

证据：
{evidence_text}

只返回 JSON。
"""


CHEF_SYSTEM_PROMPT = """你是中文新闻事实核查理由生成器。

输入包含一条声明、金标签和若干证据片段。你要输出三个 JSON 理由：
- positive_rationale：直接依据证据，正确解释金标签
- negative_contradiction：看似合理，但通过误读、偷换或反转关键证据而得到错误结论
- negative_unsupported：与声明相关，但依赖证据没有提供的额外假设

硬规则：
- 每条理由必须正好 2 句。
- positive_rationale 必须落到证据中的关键事实，而不是空泛概括。
- positive_rationale 的第 2 句必须明确给出“因此该声明被支持/被驳斥”的结论。
- negative_contradiction 的第 2 句必须明确给出与金标签相反的结论。
- negative_unsupported 的第 2 句必须以“只有在……的前提下，这才能成立”开头。
- negative_contradiction 必须是“错得像真会这么错”，不能写成元评论。
- negative_unsupported 不能直接说“证据没有证明”，而要写成一个表面合理但未被证据支撑的论证。
- 不要项目符号，不要复述任务说明。
- 只返回合法 JSON。

输出格式：
{
  "positive_rationale": "...",
  "negative_contradiction": "...",
  "negative_unsupported": "..."
}
"""


CHEF_USER_PROMPT_TEMPLATE = """请为下面这条 CHEF 样本生成三个理由。

声明：
{claim}

金标签：
{label}

证据片段：
{evidence_text}

只返回 JSON。
"""


STATIC_PROMPT_VARIANTS = {
    "default": (SYSTEM_PROMPT, USER_PROMPT_TEMPLATE),
    "cross_prompt_v2": (ALT_SYSTEM_PROMPT, ALT_USER_PROMPT_TEMPLATE),
    "claim_only_v1": (CLAIM_ONLY_SYSTEM_PROMPT, CLAIM_ONLY_USER_PROMPT_TEMPLATE),
    "scifact_v1": (SCIFACT_SYSTEM_PROMPT, SCIFACT_USER_PROMPT_TEMPLATE),
    "cfever_v1": (CFEVER_SYSTEM_PROMPT, CFEVER_USER_PROMPT_TEMPLATE),
    "chef_v1": (CHEF_SYSTEM_PROMPT, CHEF_USER_PROMPT_TEMPLATE),
}

DYNAMIC_PROMPT_BUILDERS: dict[
    str, Callable[[Dict[str, Any]], tuple[str, str, dict[str, str]]]
] = {
    "averitec_quality_v1": build_averitec_quality_prompt,
    "averitec_rules_only_v2": build_averitec_rules_only_v2_prompt,
    "averitec_lightfewshot_v2": build_averitec_lightfewshot_v2_prompt,
    "averitec_rules_only_v3": build_averitec_rules_only_v3_prompt,
    "averitec_microfewshot_v3": build_averitec_microfewshot_v3_prompt,
}


def opposite_binary_label(label: str) -> str:
    normalized = str(label).strip().upper()
    if normalized == "SUPPORTS":
        return "REFUTES"
    if normalized == "REFUTES":
        return "SUPPORTS"
    raise ValueError(f"Unsupported binary label: {label}")


def build_scifact_rules_v1_prompt(sample: Dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    gold_label = str(sample["label"]).strip().upper()
    gold_phrase = "Therefore, the claim is supported." if gold_label == "SUPPORTS" else "Therefore, the claim is refuted."
    opposite_phrase = "Therefore, the claim is refuted." if gold_label == "SUPPORTS" else "Therefore, the claim is supported."
    unsupported_prefix = (
        "That would only support the claim if"
        if gold_label == "SUPPORTS"
        else "That would only refute the claim if"
    )
    prompt = f"""Write three rationales for this SciFact sample.

Claim:
{sample["claim"]}

Gold label:
{gold_label}

Abstract evidence:
{sample["evidence_text"]}

Hard rules:
- Return valid JSON only.
- Output keys must be: positive_rationale, negative_contradiction, negative_unsupported.
- Each rationale must be exactly 2 sentences.
- Sentence 1 must mention one decisive study fact from the abstract.
- positive_rationale sentence 2 must be exactly: "{gold_phrase}"
- negative_contradiction must change or misread one decisive study fact and sentence 2 must be exactly: "{opposite_phrase}"
- negative_unsupported must keep the study fact from the positive rationale, but sentence 2 must start exactly with: "{unsupported_prefix}"
- Do not mention gold label, task, or instructions.
- Do not reuse the same full sentence across rationales.
"""
    return SCIFACT_SYSTEM_PROMPT, prompt, {
        "gold_label": gold_label,
        "opposite_label": opposite_binary_label(gold_label),
    }


def build_cfever_rules_v1_prompt(sample: Dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    gold_label = str(sample["label"]).strip().upper()
    gold_phrase = "因此该声明被支持。" if gold_label == "SUPPORTS" else "因此该声明被驳斥。"
    opposite_phrase = "因此该声明被驳斥。" if gold_label == "SUPPORTS" else "因此该声明被支持。"
    unsupported_prefix = "只有在……的前提下，这才能支持该声明" if gold_label == "SUPPORTS" else "只有在……的前提下，这才能驳斥该声明"
    prompt = f"""请为下面这条 CFEVER 样本生成三个理由。

声明：
{sample["claim"]}

金标签：
{gold_label}

证据：
{sample["evidence_text"]}

硬规则：
- 只返回合法 JSON。
- 输出键必须是：positive_rationale, negative_contradiction, negative_unsupported。
- 每条理由必须正好 2 句。
- 第 1 句必须点出一条决定性证据事实。
- positive_rationale 的第 2 句必须完全等于："{gold_phrase}"
- negative_contradiction 必须改动或误读一条关键事实，且第 2 句必须完全等于："{opposite_phrase}"
- negative_unsupported 必须保留 positive_rationale 的事实，但第 2 句必须以“{unsupported_prefix}”开头。
- 不要提“金标签”“任务”或“以上要求”。
- 三条理由不能复用同一句完整句子。
"""
    return CFEVER_SYSTEM_PROMPT, prompt, {
        "gold_label": gold_label,
        "opposite_label": opposite_binary_label(gold_label),
    }


def build_chef_rules_v1_prompt(sample: Dict[str, Any]) -> tuple[str, str, dict[str, str]]:
    gold_label = str(sample["label"]).strip().upper()
    gold_phrase = "因此该声明被支持。" if gold_label == "SUPPORTS" else "因此该声明被驳斥。"
    opposite_phrase = "因此该声明被驳斥。" if gold_label == "SUPPORTS" else "因此该声明被支持。"
    unsupported_prefix = "只有在……的前提下，这才能支持该声明" if gold_label == "SUPPORTS" else "只有在……的前提下，这才能驳斥该声明"
    prompt = f"""请为下面这条 CHEF 样本生成三个理由。

声明：
{sample["claim"]}

金标签：
{gold_label}

证据片段：
{sample["evidence_text"]}

硬规则：
- 只返回合法 JSON。
- 输出键必须是：positive_rationale, negative_contradiction, negative_unsupported。
- 每条理由必须正好 2 句。
- 第 1 句必须点出一条决定性证据事实。
- positive_rationale 的第 2 句必须完全等于："{gold_phrase}"
- negative_contradiction 必须改动、反转或误读一条关键事实，且第 2 句必须完全等于："{opposite_phrase}"
- negative_unsupported 必须保留 positive_rationale 的事实，但第 2 句必须以“{unsupported_prefix}”开头。
- 不要提“金标签”“任务”或“以上要求”。
- 三条理由不能复用同一句完整句子。
"""
    return CHEF_SYSTEM_PROMPT, prompt, {
        "gold_label": gold_label,
        "opposite_label": opposite_binary_label(gold_label),
    }


DYNAMIC_PROMPT_BUILDERS.update(
    {
        "scifact_rules_v1": build_scifact_rules_v1_prompt,
        "cfever_rules_v1": build_cfever_rules_v1_prompt,
        "chef_rules_v1": build_chef_rules_v1_prompt,
    }
)

PROMPT_VARIANT_CHOICES = sorted(
    set(STATIC_PROMPT_VARIANTS) | set(DYNAMIC_PROMPT_BUILDERS)
)


DEFAULT_INPUT_DIR = (
    REPO_ROOT / "data" / "processed_base"
    if (REPO_ROOT / "data" / "processed_base").exists()
    else REPO_ROOT / "data" / "fever_small_balanced"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed_rationales"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate FEVER rationale data with one API call per claim."
    )
    parser.add_argument(
        "--backend",
        choices=["api", "local"],
        default=DEFAULT_BACKEND,
        help="Generation backend. 'api' is for remote API calls, 'local' is a placeholder for future local deployment.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model identifier placeholder. Replace when wiring a real backend.",
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("RATIONALE_API_URL", DEFAULT_API_URL),
        help="API endpoint placeholder for the remote backend.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("RATIONALE_API_KEY", DEFAULT_API_KEY),
        help="API key for the remote backend. Prefer setting RATIONALE_API_KEY in the environment.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing normalized train/dev/test JSONL files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save rationale-enriched datasets and raw responses.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=120,
        help="Timeout in seconds for each API request.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=512,
        help="Maximum completion tokens requested from the API backend.",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=PROMPT_VARIANT_CHOICES,
        default="default",
        help="Prompt template variant to use for rationale generation.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "dev", "test"],
        default=["train", "dev", "test"],
        help="Which splits to generate.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate samples even if they already exist in the output JSONL.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Log progress every N eligible samples.",
    )
    return parser.parse_args()


@dataclass
class GenerationResult:
    content: str
    raw_response: Dict


class BaseGenerator:
    def generate(self, prompt: str, system_prompt: str) -> GenerationResult:
        raise NotImplementedError


class ApiGenerator(BaseGenerator):
    """Remote API adapter.

    Replace the payload format in `generate` to match the provider you choose.
    The rest of the pipeline can remain unchanged.
    """

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        timeout: int = 120,
        max_output_tokens: int = 512,
        temperature: float = 0.4,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

    def validate(self) -> None:
        placeholders = {"YOUR_API_URL", "YOUR_API_KEY", "YOUR_MODEL_NAME"}
        values = {self.api_url, self.api_key, self.model}
        if values & placeholders:
            raise ValueError(
                "API backend is still using placeholder values. Fill in --api-url, --api-key, and --model before running."
            )
        if not self.api_url:
            raise ValueError("Missing API URL. Set --api-url or RATIONALE_API_URL.")
        if not self.api_key:
            raise ValueError("Missing API key. Set --api-key or RATIONALE_API_KEY.")
        if not self.model:
            raise ValueError("Missing model name. Set --model before running.")

    def generate(self, prompt: str, system_prompt: str) -> GenerationResult:
        self.validate()

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload).encode("utf-8")

        request = urllib.request.Request(
            self.api_url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            response_text = response.read().decode("utf-8")

        raw = json.loads(response_text)
        content = extract_text_from_response(raw)
        return GenerationResult(content=content, raw_response=raw)


class LocalGenerator(BaseGenerator):
    """Simple local Hugging Face generator for single-model rationale generation."""

    def __init__(self, model: str, max_output_tokens: int = 512, temperature: float = 0.4):
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self._tokenizer = None
        self._model = None

    def _lazy_load(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        logging.info("Loading local rationale model: %s", self.model)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model, use_fast=True)
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        model_kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.float16
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(self.model, **model_kwargs)
        self._model.eval()

    def generate(self, prompt: str, system_prompt: str) -> GenerationResult:
        self._lazy_load()
        assert self._tokenizer is not None
        assert self._model is not None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        inputs = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        )
        if torch.cuda.is_available():
            inputs = inputs.to(self._model.device)

        with torch.inference_mode():
            outputs = self._model.generate(
                inputs,
                max_new_tokens=self.max_output_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=0.95,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs.shape[-1] :]
        content = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
        return GenerationResult(
            content=content,
            raw_response={
                "backend": "local",
                "model": self.model,
                "text": content,
            },
        )


def extract_text_from_response(raw: Dict) -> str:
    if isinstance(raw, dict):
        if isinstance(raw.get("output_text"), str):
            return raw["output_text"]

        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            message = first.get("message", {})
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                if text_parts:
                    return "".join(text_parts)

        output = raw.get("output")
        if isinstance(output, list):
            text_parts = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                for content_item in item.get("content", []):
                    if isinstance(content_item, dict) and content_item.get("type") == "output_text":
                        text_parts.append(content_item.get("text", ""))
            if text_parts:
                return "".join(text_parts)

    raise ValueError("Unable to extract model text from API response. Adjust extract_text_from_response for your provider.")


def build_generator(args: argparse.Namespace) -> BaseGenerator:
    temperature = getattr(args, "temperature", 0.4)
    if args.backend == "api":
        return ApiGenerator(
            api_url=args.api_url,
            api_key=args.api_key,
            model=args.model,
            timeout=args.request_timeout,
            max_output_tokens=args.max_output_tokens,
            temperature=temperature,
        )
    return LocalGenerator(
        model=args.model,
        max_output_tokens=args.max_output_tokens,
        temperature=temperature,
    )


def get_finish_reason(raw: Dict) -> Optional[str]:
    choices = raw.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            finish_reason = first.get("finish_reason")
            if isinstance(finish_reason, str):
                return finish_reason
    return None


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_prompt(sample: Dict, user_prompt_template: str) -> str:
    return user_prompt_template.format(
        claim=sample["claim"],
        label=sample["label"],
        evidence_text=sample["evidence_text"],
    )


def resolve_prompt(
    sample: Dict[str, Any],
    prompt_variant: str,
    static_system_prompt: Optional[str],
    static_user_prompt_template: Optional[str],
) -> tuple[str, str, dict[str, str]]:
    if prompt_variant in DYNAMIC_PROMPT_BUILDERS:
        return DYNAMIC_PROMPT_BUILDERS[prompt_variant](sample)

    if static_system_prompt is None or static_user_prompt_template is None:
        raise ValueError(
            f"Prompt variant {prompt_variant} is missing static prompt templates."
        )

    return (
        static_system_prompt,
        build_prompt(sample, user_prompt_template=static_user_prompt_template),
        {},
    )


def parse_model_json(text: str) -> Dict[str, str]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        data = json.loads(cleaned[start : end + 1])
    required_keys = [
        "positive_rationale",
        "negative_contradiction",
        "negative_unsupported",
    ]
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"Missing rationale fields: {missing}")
    return {key: str(data[key]).strip() for key in required_keys}


def build_training_record(sample: Dict, rationales: Dict[str, str]) -> Dict:
    return {
        "id": sample["id"],
        "claim": sample["claim"],
        "label": sample["label"],
        "evidence_text": sample["evidence_text"],
        "positive_rationale": rationales["positive_rationale"],
        "negative_contradiction": rationales["negative_contradiction"],
        "negative_unsupported": rationales["negative_unsupported"],
        "pairs": [
            ["positive_rationale", "negative_contradiction"],
            ["positive_rationale", "negative_unsupported"],
        ],
    }


def load_existing_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {record["id"] for record in iter_jsonl(path)}


def append_jsonl(path: Path, record: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def safe_filename(value: str) -> str:
    return re.sub(r'[<>:"/\\\\|?*]+', "_", value)


def save_raw_response(raw_dir: Path, sample_id: str, payload: Dict) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{safe_filename(sample_id)}.json"
    raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_for_split(
    split_name: str,
    input_path: Path,
    output_path: Path,
    raw_dir: Path,
    generator: BaseGenerator,
    args: argparse.Namespace,
    static_system_prompt: Optional[str],
    static_user_prompt_template: Optional[str],
) -> Dict[str, int]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input split does not exist: {input_path}")

    existing_ids = set() if args.overwrite else load_existing_ids(output_path)
    stats = {
        "seen": 0,
        "processed": 0,
        "skipped_existing": 0,
        "failed": 0,
    }

    if args.overwrite and output_path.exists():
        output_path.unlink()

    for index, sample in enumerate(iter_jsonl(input_path), start=1):
        if args.max_samples is not None and stats["seen"] >= args.max_samples:
            break

        stats["seen"] += 1
        sample_id = sample["id"]
        if sample_id in existing_ids:
            stats["skipped_existing"] += 1
            continue

        system_prompt, prompt, prompt_meta = resolve_prompt(
            sample=sample,
            prompt_variant=args.prompt_variant,
            static_system_prompt=static_system_prompt,
            static_user_prompt_template=static_user_prompt_template,
        )
        success = False
        last_error: Optional[Exception] = None

        for attempt in range(1, args.retries + 1):
            try:
                result = generator.generate(prompt=prompt, system_prompt=system_prompt)
                raw_payload = {
                    "split": split_name,
                    "sample_id": sample_id,
                    "attempt": attempt,
                    "model": args.model,
                    "backend": args.backend,
                    "prompt_variant": args.prompt_variant,
                    **prompt_meta,
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "response": result.raw_response,
                }
                save_raw_response(raw_dir, sample_id, raw_payload)
                finish_reason = get_finish_reason(result.raw_response)
                if finish_reason in {"length", "max_tokens"}:
                    raise ValueError(
                        f"Model output was truncated before completion (finish_reason={finish_reason})"
                    )
                rationales = parse_model_json(result.content)
                training_record = build_training_record(sample, rationales)
                append_jsonl(output_path, training_record)
                stats["processed"] += 1
                success = True
                logging.info(
                    "Split=%s sample=%s processed (%d)",
                    split_name,
                    sample_id,
                    index,
                )
                break
            except (
                ValueError,
                json.JSONDecodeError,
                TimeoutError,
                socket.timeout,
                urllib.error.HTTPError,
                urllib.error.URLError,
                OSError,
            ) as exc:
                last_error = exc
                logging.warning(
                    "Split=%s sample=%s attempt=%d failed: %s",
                    split_name,
                    sample_id,
                    attempt,
                    exc,
                )
                time.sleep(args.sleep_seconds)
            except Exception as exc:
                last_error = exc
                logging.exception(
                    "Split=%s sample=%s attempt=%d hit unexpected error",
                    split_name,
                    sample_id,
                    attempt,
                )
                time.sleep(args.sleep_seconds)

        if not success:
            stats["failed"] += 1
            failure_record = {
                "split": split_name,
                "sample_id": sample_id,
                "error": str(last_error) if last_error else "unknown_error",
                "claim": sample["claim"],
                "label": sample["label"],
            }
            append_jsonl(raw_dir.parent / "failures.jsonl", failure_record)
            logging.error(
                "Split=%s sample=%s failed after %d attempts",
                split_name,
                sample_id,
                args.retries,
            )

        if args.log_every > 0 and stats["seen"] % args.log_every == 0:
            logging.info(
                "Split=%s progress seen=%d processed=%d skipped=%d failed=%d",
                split_name,
                stats["seen"],
                stats["processed"],
                stats["skipped_existing"],
                stats["failed"],
            )

    return stats


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    generator = build_generator(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures_path = args.output_dir / "failures.jsonl"
    if args.overwrite and failures_path.exists():
        failures_path.unlink()
    static_system_prompt: Optional[str] = None
    static_user_prompt_template: Optional[str] = None
    if args.prompt_variant in STATIC_PROMPT_VARIANTS:
        static_system_prompt, static_user_prompt_template = STATIC_PROMPT_VARIANTS[
            args.prompt_variant
        ]

    summary = {
        "backend": args.backend,
        "model": args.model,
        "retries": args.retries,
        "prompt_variant": args.prompt_variant,
        "request_timeout": args.request_timeout,
        "max_output_tokens": args.max_output_tokens,
        "splits": {},
    }

    split_inputs = {
        split: args.input_dir / f"{split}.jsonl"
        for split in args.splits
    }

    for split_name, input_path in split_inputs.items():
        output_path = args.output_dir / f"{split_name}.jsonl"
        raw_dir = args.output_dir / "raw_responses" / split_name
        stats = generate_for_split(
            split_name=split_name,
            input_path=input_path,
            output_path=output_path,
            raw_dir=raw_dir,
            generator=generator,
            args=args,
            static_system_prompt=static_system_prompt,
            static_user_prompt_template=static_user_prompt_template,
        )
        summary["splits"][split_name] = stats

    summary_path = args.output_dir / "generation_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logging.info("Saved generation summary to %s", summary_path)


if __name__ == "__main__":
    main()
