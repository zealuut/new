from pathlib import Path
from typing import Sequence

import torch
from transformers import AutoTokenizer

from src.data.verifier_dataset import pack_verifier_input
from src.models.verifier_multitask_model import MultiTaskRationaleVerifier
from src.models.verifier_model import RationaleVerifier
from src.train.trainer import load_checkpoint
from src.utils.io import load_json


class VerifierScorer:
    def __init__(
        self,
        model_name: str,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path | None = None,
        input_mode: str = "full",
        max_length: int = 384,
        classifier_dropout: float = 0.1,
        eval_batch_size: int = 16,
        training_schema: str = "binary",
        quality_score_combination: str = "quality",
        device: str | torch.device | None = None,
    ):
        self.model_name = model_name
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
        self.input_mode = input_mode
        self.max_length = int(max_length)
        self.eval_batch_size = int(eval_batch_size)
        self.device = self._resolve_device(device)
        self.training_schema = str(training_schema).strip()
        self.quality_score_combination = str(quality_score_combination).strip()

        tokenizer_source = self.tokenizer_path or model_name
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
        if self.training_schema == "multitask_verdict_grounded":
            self.model = MultiTaskRationaleVerifier(
                model_name=model_name,
                dropout=classifier_dropout,
            ).to(self.device)
        else:
            self.model = RationaleVerifier(
                model_name=model_name,
                dropout=classifier_dropout,
            ).to(self.device)
        load_checkpoint(self.checkpoint_path, self.model, self.device)
        self.model.eval()

    @classmethod
    def from_run_dir(
        cls,
        run_dir: str | Path,
        checkpoint_path: str | Path | None = None,
        config_path: str | Path | None = None,
        device: str | torch.device | None = None,
        eval_batch_size: int | None = None,
    ) -> "VerifierScorer":
        run_path = Path(run_dir)
        resolved_config_path = Path(config_path) if config_path is not None else run_path / "resolved_config.json"
        config = load_json(resolved_config_path)
        tokenizer_path = run_path / "tokenizer"
        if not tokenizer_path.exists():
            tokenizer_path = None

        return cls(
            model_name=config["model_name"],
            checkpoint_path=checkpoint_path or run_path / "best_model.pt",
            tokenizer_path=tokenizer_path,
            input_mode=config.get("input_mode", "full"),
            max_length=config.get("max_length", 384),
            classifier_dropout=config.get("classifier_dropout", 0.1),
            eval_batch_size=eval_batch_size or config.get("eval_batch_size", 16),
            training_schema=config.get("training_schema", "binary"),
            quality_score_combination=config.get("quality_score_combination", "quality"),
            device=device,
        )

    def _resolve_device(self, device: str | torch.device | None) -> torch.device:
        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def build_input_text(
        self,
        claim: str,
        evidence_text: str,
        label: str,
        rationale: str,
    ) -> str:
        return pack_verifier_input(
            claim=claim,
            evidence_text=evidence_text,
            label=label,
            rationale=rationale,
            input_mode=self.input_mode,
        )

    def score_one(
        self,
        claim: str,
        evidence_text: str,
        label: str,
        rationale: str,
    ) -> float:
        outputs = self.score_batch(
            [
                {
                    "claim": claim,
                    "evidence_text": evidence_text,
                    "label": label,
                    "rationale": rationale,
                }
            ]
        )
        return outputs[0]["score"]

    def score_batch(
        self,
        records: Sequence[dict],
        batch_size: int | None = None,
    ) -> list[dict]:
        if not records:
            return []

        effective_batch_size = int(batch_size or self.eval_batch_size)
        texts = [
            self.build_input_text(
                claim=str(record["claim"]),
                evidence_text=str(record["evidence_text"]),
                label=str(record["label"]),
                rationale=str(record["rationale"]),
            )
            for record in records
        ]

        outputs: list[dict] = []
        with torch.no_grad():
            for start in range(0, len(texts), effective_batch_size):
                batch_texts = texts[start : start + effective_batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                model_inputs = {
                    key: value.to(self.device)
                    for key, value in encoded.items()
                }
                logits = self.model(**model_inputs)
                if isinstance(logits, dict):
                    verdict_logits = logits["verdict_logits"]
                    grounded_logits = logits["grounded_logits"]
                    verdict_scores = torch.sigmoid(verdict_logits)
                    grounded_scores = torch.sigmoid(grounded_logits)
                    if self.quality_score_combination == "sum":
                        scores = (verdict_scores + grounded_scores) / 2.0
                    else:
                        scores = verdict_scores * grounded_scores
                    logit_values = torch.logit(scores.clamp(1e-6, 1 - 1e-6))
                    verdict_list = verdict_scores.detach().cpu().tolist()
                    grounded_list = grounded_scores.detach().cpu().tolist()
                    for logit_value, score_value, verdict_value, grounded_value in zip(
                        logit_values.detach().cpu().tolist(),
                        scores.detach().cpu().tolist(),
                        verdict_list,
                        grounded_list,
                    ):
                        outputs.append(
                            {
                                "logit": float(logit_value),
                                "score": float(score_value),
                                "verdict_score": float(verdict_value),
                                "grounded_score": float(grounded_value),
                            }
                        )
                else:
                    scores = torch.sigmoid(logits)
                    for logit_value, score_value in zip(logits.detach().cpu().tolist(), scores.detach().cpu().tolist()):
                        outputs.append(
                            {
                                "logit": float(logit_value),
                                "score": float(score_value),
                            }
                        )
        return outputs
