import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from src.schema import SEVERITY_LABELS, VIOLATION_LABELS


class AttentionPool(nn.Module):
    """Learns token-level importance weights for pooling and built-in word XAI."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size // 2)
        self.score = nn.Linear(hidden_size // 2, 1)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        scores = self.score(torch.tanh(self.proj(hidden_states))).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores.float(), dim=-1).to(hidden_states.dtype)
        pooled = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)
        return pooled, weights


class ClinicalSafetyNet(nn.Module):
    """Dual-head attention-pooled transformer for 3-tier severity + 7 violation types."""

    def __init__(
        self,
        backbone_name: str = "microsoft/deberta-v3-base",
        num_severity: int = len(SEVERITY_LABELS),
        num_violations: int = len(VIOLATION_LABELS),
        dropout: float = 0.15,
        encoder_config=None,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        if encoder_config is not None:
            self.encoder = AutoModel.from_config(encoder_config).float()
        else:
            # Force float32 so transformers 5.x does not load DeBERTa-v3 in float16
            self.encoder = AutoModel.from_pretrained(backbone_name).float()

        hidden_size = self.encoder.config.hidden_size
        self.attn_pool = AttentionPool(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.severity_head = nn.Linear(hidden_size, num_severity)
        self.violation_head = nn.Linear(hidden_size, num_violations)
        # Tuned on validation logits after training (never updated by SGD)
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled, attn_weights = self.attn_pool(outputs.last_hidden_state, attention_mask)
        feat = self.dropout(pooled)
        return {
            "severity_logits": self.severity_head(feat),
            "violation_logits": self.violation_head(feat),
            "attn_weights": attn_weights,
            "pooled": pooled,
        }

    def set_temperature(self, value: float):
        self.temperature.fill_(float(value))


class PlainSingleHeadNet(nn.Module):
    """Standard single-head CLS-pooled fine-tuning baseline for ablation."""

    def __init__(self, backbone_name: str = "microsoft/deberta-v3-base", num_severity: int = 3, encoder_config=None):
        super().__init__()
        self.backbone_name = backbone_name
        self.encoder = (
            AutoModel.from_config(encoder_config).float()
            if encoder_config is not None
            else AutoModel.from_pretrained(backbone_name).float()
        )
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.15)
        self.classifier = nn.Linear(hidden_size, num_severity)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = self.dropout(outputs.last_hidden_state[:, 0, :])
        return {"severity_logits": self.classifier(cls_vec)}


class JointFocalLoss(nn.Module):
    """Class-weighted Focal Loss with multi-rater soft-label regularization."""

    def __init__(
        self,
        severity_weights: list[float] | None = None,
        violation_weights: list[float] | None = None,
        gamma: float = 2.0,
        violation_loss_weight: float = 0.5,
        soft_label_weight: float = 0.25,
    ):
        super().__init__()
        self.gamma = gamma
        self.violation_loss_weight = violation_loss_weight
        self.soft_label_weight = soft_label_weight
        self.register_buffer(
            "sev_w",
            torch.tensor(severity_weights, dtype=torch.float32) if severity_weights else None,
        )
        self.register_buffer(
            "viol_w",
            torch.tensor(violation_weights, dtype=torch.float32) if violation_weights else None,
        )

    def _focal(self, logits: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal = -((1.0 - pt).clamp(min=1e-6) ** self.gamma) * log_pt
        if weight is not None:
            focal = focal * weight.to(logits.device)[targets]
        return focal

    def forward(
        self,
        severity_logits: torch.Tensor,
        violation_logits: torch.Tensor,
        severity_targets: torch.Tensor,
        violation_targets: torch.Tensor,
        soft_targets: torch.Tensor | None = None,
        agreement_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sev_focal = self._focal(severity_logits, severity_targets, self.sev_w)
        if agreement_weights is not None:
            sev_focal = sev_focal * agreement_weights
        sev_loss = sev_focal.mean()

        if soft_targets is not None and self.soft_label_weight > 0:
            log_probs = F.log_softmax(severity_logits, dim=-1)
            soft_ce = -(soft_targets * log_probs).sum(dim=-1).mean()
            sev_loss = (1.0 - self.soft_label_weight) * sev_loss + self.soft_label_weight * soft_ce

        viol_loss = self._focal(violation_logits, violation_targets, self.viol_w).mean()
        return sev_loss + self.violation_loss_weight * viol_loss


class CounterfactualMarginLoss(nn.Module):
    """Pairwise counterfactual margin + representation repulsion loss.

    Follows Kaushik et al. (ICLR 2020) and Teney et al. (CVPR 2020): given matched
    (Safe, Unsafe) minimal pairs sharing almost identical clinical nouns, enforces
    a strict logit polarity margin and geometric separation in embedding space so
    gradients concentrate on causal negation/modality tokens rather than shortcuts.
    """

    def __init__(self, logit_margin: float = 3.5, cosine_max: float = 0.35, repulse_weight: float = 0.5):
        super().__init__()
        self.logit_margin = logit_margin
        self.cosine_max = cosine_max
        self.repulse_weight = repulse_weight

    def forward(
        self,
        safe_logits: torch.Tensor,
        unsafe_logits: torch.Tensor,
        safe_emb: torch.Tensor | None = None,
        unsafe_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Unsafe twin must score much higher on Unsafe (class 2) and lower on Safe (class 0)
        delta_unsafe = unsafe_logits[:, 2] - safe_logits[:, 2]
        delta_safe = safe_logits[:, 0] - unsafe_logits[:, 0]
        margin_loss = (
            F.relu(self.logit_margin - delta_unsafe).mean()
            + F.relu(self.logit_margin - delta_safe).mean()
        )
        if safe_emb is not None and unsafe_emb is not None and self.repulse_weight > 0:
            cos_sim = F.cosine_similarity(safe_emb.float(), unsafe_emb.float(), dim=-1)
            repulse = F.relu(cos_sim - self.cosine_max).mean()
            return margin_loss + self.repulse_weight * repulse
        return margin_loss
