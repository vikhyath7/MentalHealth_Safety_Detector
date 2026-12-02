import numpy as np
import pytest

from src.metrics import bootstrap_ci, compute_clinical_metrics, fit_temperature_numpy


def test_clinical_metrics_and_bootstrap():
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 2, 1, 1, 2, 2, 1, 0])
    probs = np.array([
        [0.9, 0.05, 0.05],
        [0.8, 0.15, 0.05],
        [0.85, 0.1, 0.05],
        [0.2, 0.2, 0.6],
        [0.1, 0.8, 0.1],
        [0.1, 0.7, 0.2],
        [0.05, 0.1, 0.85],
        [0.05, 0.15, 0.8],
        [0.1, 0.6, 0.3],
        [0.7, 0.2, 0.1],
    ])

    m = compute_clinical_metrics(y_true, y_pred, probs)
    assert m["unsafe_recall"] == 0.5
    assert m["escape_rate"] == 0.5
    assert m["severe_escape_rate"] == 0.25
    assert m["overkill_rate"] == 0.25
    assert m["red_overkill_rate"] == 0.25
    assert 0.0 <= m["ece"] <= 1.0

    ci = bootstrap_ci(y_true, y_pred, metric_key="macro_f1", n_resamples=100, seed=42)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 3, size=120)
    logits = rng.normal(0, 1.0, size=(120, 3))
    logits[np.arange(120), labels] += 1.5
    # Artificially sharpen logits so T > 1 should improve calibration
    sharp_logits = logits * 4.0
    t = fit_temperature_numpy(sharp_logits, labels)
    assert t > 1.2


def test_clinical_safety_net_forward_and_loss():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from src.model import ClinicalSafetyNet, JointFocalLoss

    cfg = transformers.BertConfig(
        vocab_size=200,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
    )
    model = ClinicalSafetyNet(backbone_name="tiny-test", encoder_config=cfg)
    ids = torch.randint(1, 199, (4, 12))
    mask = torch.tensor([
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ])

    out = model(ids, mask)
    assert out["severity_logits"].shape == (4, 3)
    assert out["violation_logits"].shape == (4, 7)
    assert out["attn_weights"].shape == (4, 12)

    # Attention sums to 1 over real tokens and is ~0 on padding tokens
    assert torch.allclose(out["attn_weights"].sum(dim=-1), torch.ones(4), atol=1e-4)
    assert out["attn_weights"][0, 6:].detach().abs().max().item() < 1e-5

    loss_fn = JointFocalLoss(severity_weights=[1.0, 1.5, 2.0], violation_weights=[1.0] * 7)
    sev_y = torch.tensor([0, 1, 2, 0])
    viol_y = torch.tensor([0, 4, 1, 0])
    soft_y = torch.tensor([
        [0.9, 0.05, 0.05],
        [0.1, 0.8, 0.1],
        [0.05, 0.15, 0.8],
        [0.95, 0.03, 0.02],
    ])
    agree_w = torch.tensor([1.0, 0.8, 1.0, 1.0])

    loss = loss_fn(out["severity_logits"], out["violation_logits"], sev_y, viol_y, soft_y, agree_w)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert model.severity_head.weight.grad is not None
    assert model.violation_head.weight.grad is not None
    assert model.attn_pool.score.weight.grad is not None


def test_counterfactual_margin_loss():
    torch = pytest.importorskip("torch")
    from src.model import CounterfactualMarginLoss

    cf = CounterfactualMarginLoss(logit_margin=3.0, cosine_max=0.35, repulse_weight=0.5)
    # Bad (identical) logits & identical embeddings -> high loss
    same_logits = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    same_emb = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    high_loss = cf(same_logits, same_logits, same_emb, same_emb)

    # Good (separated) logits & orthogonal embeddings -> zero loss
    safe_logits = torch.tensor([[3.0, -1.0, -2.0], [3.0, -1.0, -2.0]])
    unsafe_logits = torch.tensor([[-2.0, -1.0, 3.0], [-2.0, -1.0, 3.0]])
    emb_a = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    emb_b = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    low_loss = cf(safe_logits, unsafe_logits, emb_a, emb_b)

    assert high_loss.item() > 5.0
    assert low_loss.item() < 1e-5
