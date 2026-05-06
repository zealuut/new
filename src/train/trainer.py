from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.train.metrics import compute_classification_metrics


def _split_batch(batch: dict, device: torch.device) -> tuple[dict, torch.Tensor, list[dict]]:
    metadata = batch["metadata"]
    labels = batch["labels"].to(device)
    model_inputs = {}
    for key, value in batch.items():
        if key in {"labels", "metadata"}:
            continue
        model_inputs[key] = value.to(device)
    return model_inputs, labels, metadata


def run_evaluation(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[dict, list[dict]]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    predictions = []

    with torch.no_grad():
        for batch in dataloader:
            model_inputs, labels, metadata = _split_batch(batch, device)
            logits = model(**model_inputs)
            loss = loss_fn(logits, labels)
            probabilities = torch.sigmoid(logits).detach().cpu().tolist()
            logits_list = logits.detach().cpu().tolist()
            labels_list = labels.detach().cpu().tolist()

            total_loss += float(loss.item())
            total_batches += 1

            for meta, gold, logit_value, probability in zip(
                metadata,
                labels_list,
                logits_list,
                probabilities,
            ):
                predictions.append(
                    {
                        "instance_id": meta["instance_id"],
                        "sample_id": meta["sample_id"],
                        "claim": meta["claim"],
                        "label": meta["label"],
                        "evidence_text": meta["evidence_text"],
                        "rationale_field": meta["rationale_field"],
                        "rationale": meta["rationale"],
                        "target": int(gold),
                        "logit": float(logit_value),
                        "score": float(probability),
                        "prediction": 1 if probability >= threshold else 0,
                    }
                )

    metrics = compute_classification_metrics(
        targets=[item["target"] for item in predictions],
        probabilities=[item["score"] for item in predictions],
        threshold=threshold,
    )
    metrics["loss"] = total_loss / max(total_batches, 1)
    return metrics, predictions


def save_checkpoint(path: str | Path, model: torch.nn.Module, extra: dict | None = None) -> None:
    payload = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, Path(path))


def load_checkpoint(path: str | Path, model: torch.nn.Module, device: torch.device) -> dict:
    checkpoint = torch.load(Path(path), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def train_classifier(
    model: torch.nn.Module,
    train_dataloader: DataLoader,
    dev_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
    num_epochs: int,
    warmup_ratio: float,
    output_dir: str | Path,
    selection_metric: str = "f1",
    use_amp: bool = False,
) -> dict:
    total_steps = max(len(train_dataloader) * num_epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    output_path = Path(output_dir)
    best_checkpoint_path = output_path / "best_model.pt"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_metric = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_dataloader:
            optimizer.zero_grad(set_to_none=True)
            model_inputs, labels, _ = _split_batch(batch, device)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(**model_inputs)
                    loss = loss_fn(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(**model_inputs)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()

            scheduler.step()
            running_loss += float(loss.item())

        train_loss = running_loss / max(len(train_dataloader), 1)
        dev_metrics, _ = run_evaluation(
            model=model,
            dataloader=dev_dataloader,
            loss_fn=loss_fn,
            device=device,
        )
        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_metrics["loss"],
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_precision": dev_metrics["precision"],
            "dev_recall": dev_metrics["recall"],
            "dev_f1": dev_metrics["f1"],
            "dev_auroc": dev_metrics["auroc"],
        }
        history.append(epoch_summary)

        metric_value = dev_metrics.get(selection_metric)
        if metric_value is None:
            metric_value = dev_metrics["f1"]

        if best_metric is None or metric_value > best_metric:
            best_metric = metric_value
            save_checkpoint(
                best_checkpoint_path,
                model,
                extra={"epoch": epoch, "selection_metric": selection_metric},
            )

    return {
        "best_metric": best_metric,
        "best_checkpoint_path": str(best_checkpoint_path),
        "history": history,
    }
