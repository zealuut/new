from torch import nn
from transformers import AutoModel


class MultiTaskRationaleVerifier(nn.Module):
    def __init__(self, model_name: str, dropout: float = 0.1):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.verdict_head = nn.Linear(hidden_size, 1)
        self.grounded_head = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        if getattr(outputs, "pooler_output", None) is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]

        pooled = self.dropout(pooled)
        verdict_logits = self.verdict_head(pooled).squeeze(-1)
        grounded_logits = self.grounded_head(pooled).squeeze(-1)
        return {
            "verdict_logits": verdict_logits,
            "grounded_logits": grounded_logits,
        }
