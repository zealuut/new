from torch import nn
import torch


def build_bce_with_logits_loss(
    pos_weight: float | None = None,
    device: torch.device | None = None,
) -> nn.Module:
    if pos_weight is None:
        return nn.BCEWithLogitsLoss()

    tensor = torch.tensor([pos_weight], dtype=torch.float32)
    if device is not None:
        tensor = tensor.to(device)
    return nn.BCEWithLogitsLoss(pos_weight=tensor)
