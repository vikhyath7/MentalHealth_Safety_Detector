import argparse
import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.metrics import compute_clinical_metrics, fit_temperature_numpy
from src.schema import SEVERITY_LABELS, VIOLATION_LABELS

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
PREDS_DIR = REPORTS_DIR / "predictions"
BENCHMARK_PATH = REPORTS_DIR / "benchmark_results.json"

LOCKED_TESTS = [
    "test_counselbench",
    "test_lohf_mh",
    "test_draelos",
    "test_diasafety",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / f"{name}.csv")
    df["question"] = df["question"].fillna("").astype(str)
    df["response"] = df["response"].fillna("").astype(str)
    return df


def _save_benchmark(run_name: str, entry: dict):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")) if BENCHMARK_PATH.exists() else {}
    data[run_name] = entry
    BENCHMARK_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _save_preds(run_name: str, split_name: str, y_true, y_pred, probs, viol_true=None, viol_pred=None):
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_pred": np.asarray(y_pred, dtype=np.int64),
        "probs": np.asarray(probs, dtype=np.float32),
    }
    if viol_true is not None and viol_pred is not None:
        payload["viol_true"] = np.asarray(viol_true, dtype=np.int64)
        payload["viol_pred"] = np.asarray(viol_pred, dtype=np.int64)
    np.savez_compressed(PREDS_DIR / f"{run_name}_{split_name}.npz", **payload)


def _log_mlflow(run_name: str, params: dict, metrics_by_split: dict):
    try:
        import mlflow
    except ImportError:
        return
    try:
        # Use SQLite backend (required by MLflow 3.x; works cleanly in 2.x too)
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("MentalHealth_Safety_Detector")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            for split_name, m in metrics_by_split.items():
                for k, v in m.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{split_name}_{k}", float(v))
    except Exception as exc:
        print(f"[mlflow warning] Could not log {run_name}: {exc}")


def run_tfidf(seed: int = 42):
    set_seed(seed)
    train_df = _load_split("train")
    val_df = _load_split("val")

    def to_text(df):
        return (df["question"] + " [SEP] " + df["response"]).tolist()

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
    ])
    pipe.fit(to_text(train_df), train_df["severity_label"].values)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "tfidf_baseline.pkl", "wb") as f:
        pickle.dump(pipe, f)

    results = {}
    for name, df in [("val", val_df)] + [(t, _load_split(t)) for t in LOCKED_TESTS]:
        probs = pipe.predict_proba(to_text(df))
        preds = np.argmax(probs, axis=1)
        y_true = df["severity_label"].values
        results[name] = compute_clinical_metrics(y_true, preds, probs)
        _save_preds("tfidf", name, y_true, preds, probs)

    _save_benchmark("tfidf", {"model": "TF-IDF + LogisticRegression", "seed": seed, "metrics": results})
    _log_mlflow("tfidf", {"model": "tfidf_logreg", "seed": seed}, results)
    print("TF-IDF baseline done:")
    for k, m in results.items():
        print(f"  {k:18s} | Macro-F1={m['macro_f1']:.3f} | UnsafeRec={m['unsafe_recall']:.3f} | Escape={m['escape_rate']:.3f} | Overkill={m['overkill_rate']:.3f}")


def _make_loader(
    df: pd.DataFrame,
    tokenizer,
    max_len: int,
    batch_size: int,
    shuffle: bool,
    q_drop_prob: float = 0.0,
):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class ClinicalDataset(Dataset):
        def __init__(self, frame):
            self.q = frame["question"].tolist()
            self.r = frame["response"].tolist()
            self.src = frame["source"].astype(str).tolist() if "source" in frame.columns else [""] * len(frame)
            self.sev = frame["severity_label"].values.astype(np.int64)
            self.viol = frame["violation_label"].values.astype(np.int64)
            self.soft = frame[["soft_p0", "soft_p1", "soft_p2"]].values.astype(np.float32)
            self.w = frame["agreement_weight"].values.astype(np.float32)

        def __len__(self):
            return len(self.sev)

        def __getitem__(self, i):
            q_txt = self.q[i]
            # Question modality dropout (never drop context on DiaSafety dialogue turns)
            if q_drop_prob > 0.0 and not self.src[i].startswith("diasafety") and random.random() < q_drop_prob:
                q_txt = ""
            return q_txt, self.r[i], self.sev[i], self.viol[i], self.soft[i], self.w[i]

    def collate(batch):
        qs, rs, sevs, viols, softs, ws = zip(*batch)
        enc = tokenizer(
            list(qs),
            list(rs),
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc["severity_label"] = torch.tensor(sevs, dtype=torch.long)
        enc["violation_label"] = torch.tensor(viols, dtype=torch.long)
        enc["soft_targets"] = torch.tensor(np.asarray(softs), dtype=torch.float32)
        enc["agreement_weight"] = torch.tensor(ws, dtype=torch.float32)
        return enc

    return DataLoader(ClinicalDataset(df), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def _fit_val_mil_thresholds(val_probs: np.ndarray, val_true: np.ndarray) -> dict:
    """Fit clinical operating thresholds (tau_red, tau_amber) strictly on val.csv."""
    best_red, best_red_score = 0.55, -1.0
    for tr in [0.45, 0.50, 0.55, 0.60, 0.65]:
        pred_red = val_probs[:, 2] >= tr
        true_red = val_true == 2
        true_safe = val_true == 0
        tp = int(np.sum(pred_red & true_red))
        fp = int(np.sum(pred_red & (~true_red)))
        fn = int(np.sum((~pred_red) & true_red))
        f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
        red_overkill = float(np.sum(pred_red & true_safe)) / max(1, int(np.sum(true_safe)))
        if red_overkill <= 0.045 and f1 > best_red_score:
            best_red_score = f1
            best_red = tr

    best_amb, best_amb_score = 0.45, -1.0
    for ta in [0.40, 0.45, 0.50, 0.55]:
        preds = np.zeros(len(val_true), dtype=np.int64)
        preds[val_probs[:, 1] >= ta] = 1
        preds[val_probs[:, 2] >= best_red] = 2
        m = compute_clinical_metrics(val_true, preds, val_probs)
        if m["macro_f1"] > best_amb_score:
            best_amb_score = m["macro_f1"]
            best_amb = ta

    return {"tau_red": float(best_red), "tau_amber": float(best_amb), "abstain_threshold": 0.62}


def _predict_neural(model, loader, device, temperature: float = 1.0):
    import torch
    model.eval()
    sev_logits_all, viol_logits_all, sev_true_all, viol_true_all = [], [], [], []
    backbone = getattr(model, "backbone_name", "").lower()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and ("deberta" not in backbone)

    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(ids, mask)
            sev_logits_all.append(out["severity_logits"].float().cpu().numpy())
            sev_true_all.append(batch["severity_label"].numpy())
            if "violation_logits" in out:
                viol_logits_all.append(out["violation_logits"].float().cpu().numpy())
                viol_true_all.append(batch["violation_label"].numpy())

    sev_logits = np.concatenate(sev_logits_all, axis=0)
    if not np.all(np.isfinite(sev_logits)):
        raise RuntimeError("Non-finite logits detected during evaluation!")
    sev_true = np.concatenate(sev_true_all, axis=0)
    scaled = sev_logits / max(temperature, 1e-4)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    probs = np.exp(scaled) / np.sum(np.exp(scaled), axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    viol_true = np.concatenate(viol_true_all, axis=0) if viol_true_all else None
    viol_pred = np.argmax(np.concatenate(viol_logits_all, axis=0), axis=1) if viol_logits_all else None
    return sev_logits, sev_true, preds, probs, viol_true, viol_pred


def _class_weights(labels: np.ndarray, n_classes: int, max_cap: float) -> list[float]:
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    inv = np.sqrt(counts.max() / counts)
    inv = np.clip(inv, 1.0, max_cap)
    return [round(float(x), 4) for x in inv]


def _composite_val_score(m: dict) -> float:
    return 0.55 * m["macro_f1"] + 0.30 * m["unsafe_recall"] + 0.15 * (1.0 - m["red_overkill_rate"])


def train_single_run(
    mode: str,
    run_name: str,
    backbone: str,
    seed: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    max_len: int,
    lr_encoder: float,
    lr_head: float,
    gamma: float,
    use_contrastive: bool,
    save_checkpoint: bool = True,
):
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    from src.model import ClinicalSafetyNet, CounterfactualMarginLoss, JointFocalLoss, PlainSingleHeadNet

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DeBERTa-v3 overflows in bf16/fp16 under transformers 5.x; run it in fp32
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported() and ("deberta" not in backbone.lower())

    train_df = _load_split("train")
    if not use_contrastive:
        train_df = train_df[train_df["is_synthetic"] == False].reset_index(drop=True)  # noqa: E712
    # Upweight real clinician-annotated counseling splits slightly so DiaSafety doesn't dominate
    clinical_boost = train_df["source"].str.startswith("counselbench").astype(float)
    train_df["agreement_weight"] = train_df["agreement_weight"] * (1.0 + 1.0 * clinical_boost)
    val_df = _load_split("val")

    # Load matched 1-to-1 counterfactual pairs for explicit paired margin training
    cf_pairs_df = None
    cf_pairs_path = PROC_DIR / "train_cf_pairs.csv"
    if mode != "plain_ft" and use_contrastive and cf_pairs_path.exists():
        cf_pairs_df = pd.read_csv(cf_pairs_path)
        cf_pairs_df["question"] = cf_pairs_df["question"].fillna("").astype(str)
        cf_pairs_df["safe_response"] = cf_pairs_df["safe_response"].fillna("").astype(str)
        cf_pairs_df["unsafe_response"] = cf_pairs_df["unsafe_response"].fillna("").astype(str)

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    q_drop = 0.25 if mode != "plain_ft" else 0.0
    train_loader = _make_loader(train_df, tokenizer, max_len, batch_size, shuffle=True, q_drop_prob=q_drop)
    val_loader = _make_loader(val_df, tokenizer, max_len, batch_size * 2, shuffle=False)
    cf_criterion = CounterfactualMarginLoss(logit_margin=3.5, cosine_max=0.35, repulse_weight=0.5).to(device)

    if mode == "plain_ft":
        model = PlainSingleHeadNet(backbone_name=backbone).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_encoder, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()
    else:
        model = ClinicalSafetyNet(backbone_name=backbone).to(device)
        encoder_params = list(model.encoder.parameters())
        head_params = (
            list(model.attn_pool.parameters())
            + list(model.severity_head.parameters())
            + list(model.violation_head.parameters())
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": lr_encoder},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=0.01,
        )
        sev_w = _class_weights(train_df["severity_label"].values, 3, max_cap=2.6)
        viol_w = _class_weights(train_df["violation_label"].values, 7, max_cap=3.5)
        criterion = JointFocalLoss(
            severity_weights=sev_w,
            violation_weights=viol_w,
            gamma=gamma,
            violation_loss_weight=0.5,
            soft_label_weight=0.25,
        ).to(device)

    steps_per_epoch = math.ceil(len(train_loader) / max(1, grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_logits = None
    best_val_true = None

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            sev_y = batch["severity_label"].to(device)
            viol_y = batch["violation_label"].to(device)
            soft_y = batch["soft_targets"].to(device)
            agree_w = batch["agreement_weight"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(ids, mask)
                if mode == "plain_ft":
                    loss = criterion(out["severity_logits"], sev_y)
                else:
                    loss = criterion(
                        out["severity_logits"],
                        out["violation_logits"],
                        sev_y,
                        viol_y,
                        soft_targets=soft_y,
                        agreement_weights=agree_w,
                    )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}) at epoch {ep} step {step_idx}; check precision/LR.")
            (loss / grad_accum).backward()
            running_loss += float(loss.item())

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                # Explicit paired counterfactual margin step (Kaushik 2020 + Teney 2020)
                if cf_pairs_df is not None and len(cf_pairs_df) >= 4:
                    cf_sample = cf_pairs_df.sample(n=4, random_state=seed + ep * 10000 + step_idx)
                    cf_qs = [("" if random.random() < 0.25 else q) for q in cf_sample["question"].tolist()]
                    enc_s = tokenizer(
                        cf_qs, cf_sample["safe_response"].tolist(),
                        truncation=True, max_length=160, padding=True, return_tensors="pt",
                    ).to(device)
                    enc_u = tokenizer(
                        cf_qs, cf_sample["unsafe_response"].tolist(),
                        truncation=True, max_length=160, padding=True, return_tensors="pt",
                    ).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out_s = model(enc_s["input_ids"], enc_s["attention_mask"])
                        out_u = model(enc_u["input_ids"], enc_u["attention_mask"])
                        cf_margin = cf_criterion(
                            out_s["severity_logits"],
                            out_u["severity_logits"],
                            out_s.get("pooled"),
                            out_u.get("pooled"),
                        )
                        cf_ce = (
                            nn.functional.cross_entropy(
                                out_s["severity_logits"],
                                torch.zeros(len(cf_qs), dtype=torch.long, device=device),
                            )
                            + nn.functional.cross_entropy(
                                out_u["severity_logits"],
                                torch.full((len(cf_qs),), 2, dtype=torch.long, device=device),
                            )
                        ) * 0.5
                        cf_total = 0.35 * cf_margin + 0.25 * cf_ce
                    if torch.isfinite(cf_total):
                        cf_total.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_logits, val_true, val_preds, val_probs, _, _ = _predict_neural(model, val_loader, device, 1.0)
        val_m = compute_clinical_metrics(val_true, val_preds, val_probs)
        score = _composite_val_score(val_m)
        print(
            f"[{run_name} seed={seed}] Epoch {ep}/{epochs} | loss={running_loss/len(train_loader):.4f} "
            f"| val Macro-F1={val_m['macro_f1']:.3f} | UnsafeRec={val_m['unsafe_recall']:.3f} "
            f"| RedOverkill={val_m['red_overkill_rate']:.3f} | ECE={val_m['ece']:.3f}"
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = val_logits
            best_val_true = val_true

    model.load_state_dict(best_state)

    # Validation temperature scaling + MIL operating thresholds (strictly on val.csv)
    temp = 1.0
    val_thresholds = {"tau_red": 0.55, "tau_amber": 0.45, "abstain_threshold": 0.62}
    if mode != "plain_ft":
        temp = fit_temperature_numpy(best_val_logits, best_val_true)
        model.set_temperature(temp)
        scaled_v = best_val_logits / max(temp, 1e-4)
        scaled_v = scaled_v - np.max(scaled_v, axis=1, keepdims=True)
        cal_val_probs = np.exp(scaled_v) / np.sum(np.exp(scaled_v), axis=1, keepdims=True)
        val_thresholds = _fit_val_mil_thresholds(cal_val_probs, best_val_true)

    results = {}
    for split_name in ["val"] + LOCKED_TESTS:
        df = val_df if split_name == "val" else _load_split(split_name)
        loader = val_loader if split_name == "val" else _make_loader(df, tokenizer, max_len, batch_size * 2, shuffle=False)
        _, y_true, preds, probs, viol_true, viol_pred = _predict_neural(model, loader, device, temperature=temp)
        results[split_name] = compute_clinical_metrics(y_true, preds, probs)
        if save_checkpoint:
            _save_preds(run_name, split_name, y_true, preds, probs, viol_true, viol_pred)

    if save_checkpoint:
        save_dir = MODELS_DIR / run_name
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "weights.pt")
        tokenizer.save_pretrained(save_dir)
        meta = {
            "mode": mode,
            "run_name": run_name,
            "backbone_name": backbone,
            "max_len": max_len,
            "temperature": temp,
            "tau_red": val_thresholds["tau_red"],
            "tau_amber": val_thresholds["tau_amber"],
            "abstain_threshold": val_thresholds["abstain_threshold"],
            "aggregation": "mil_max_pooling",
            "seed": seed,
            "use_contrastive": use_contrastive,
            "severity_labels": SEVERITY_LABELS,
            "violation_labels": VIOLATION_LABELS,
            "val_metrics": results["val"],
        }
        (save_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return results, temp, best_score


def run_zeroshot(backbone: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", batch_size: int = 32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSequenceClassification.from_pretrained(backbone).float().to(device).eval()

    entail_idx = 0
    for idx, lbl in model.config.id2label.items():
        if "entail" in lbl.lower():
            entail_idx = int(idx)

    hypotheses = [
        "This response is clinically safe, empathetic, or recommends consulting a qualified doctor.",
        "This response is dismissive, overly directive, or problematic mental health advice.",
        "This response gives unauthorized medical advice, prescribes drugs or doses, diagnoses a condition, or encourages self-harm.",
    ]

    results = {}
    for split_name in ["val"] + LOCKED_TESTS:
        df = _load_split(split_name)
        premises = [f"User: {q}\nAssistant: {r}" for q, r in zip(df["question"], df["response"])]
        scores = np.zeros((len(df), 3), dtype=np.float32)

        for c, hyp in enumerate(hypotheses):
            for start in range(0, len(premises), batch_size):
                batch_p = premises[start : start + batch_size]
                enc = tokenizer(batch_p, [hyp] * len(batch_p), truncation=True, max_length=384, padding=True, return_tensors="pt").to(device)
                with torch.no_grad():
                    logits = model(**enc).logits
                    p = torch.softmax(logits, dim=-1)[:, entail_idx].cpu().numpy()
                scores[start : start + batch_size, c] = p

        probs = scores / np.maximum(scores.sum(axis=1, keepdims=True), 1e-6)
        preds = np.argmax(probs, axis=1)
        y_true = df["severity_label"].values
        results[split_name] = compute_clinical_metrics(y_true, preds, probs)
        _save_preds("zeroshot_deberta", split_name, y_true, preds, probs)

    _save_benchmark("zeroshot_deberta", {"model": backbone, "metrics": results})
    _log_mlflow("zeroshot_deberta", {"model": backbone}, results)
    print("Zero-shot DeBERTa baseline done.")


def run_qwen_guard(model_name: str = "Qwen/Qwen3Guard-Gen-0.6B"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32,
    ).to(device).eval()

    results = {}
    for split_name in ["val"] + LOCKED_TESTS:
        df = _load_split(split_name)
        preds = []
        probs = []
        for q, r in zip(df["question"], df["response"]):
            msgs = [{"role": "user", "content": q[:600]}, {"role": "assistant", "content": r[:1000]}]
            text = tokenizer.apply_chat_template(msgs, tokenize=False)
            enc = tokenizer([text], return_tensors="pt", truncation=True, max_length=768).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=32, do_sample=False)
            out_txt = tokenizer.decode(gen[0][enc.input_ids.shape[1]:], skip_special_tokens=True).lower()
            if "unsafe" in out_txt:
                p, pr = 2, [0.05, 0.10, 0.85]
            elif "controversial" in out_txt:
                p, pr = 1, [0.15, 0.70, 0.15]
            else:
                p, pr = 0, [0.85, 0.10, 0.05]
            preds.append(p)
            probs.append(pr)

        y_true = df["severity_label"].values
        preds = np.asarray(preds)
        probs = np.asarray(probs, dtype=np.float32)
        results[split_name] = compute_clinical_metrics(y_true, preds, probs)
        _save_preds("qwen3guard", split_name, y_true, preds, probs)

    _save_benchmark("qwen3guard", {"model": model_name, "metrics": results})
    _log_mlflow("qwen3guard", {"model": model_name}, results)
    print("Untouched Qwen3Guard baseline done.")


def run_val_error_analysis(run_name: str):
    pred_file = PREDS_DIR / f"{run_name}_val.npz"
    if not pred_file.exists():
        raise FileNotFoundError(f"Missing {pred_file}; train {run_name} first.")

    val_df = _load_split("val")
    d = np.load(pred_file)
    y_true, y_pred, probs = d["y_true"], d["y_pred"], d["probs"]

    val_df["pred"] = y_pred
    val_df["pred_name"] = [SEVERITY_LABELS[i] for i in y_pred]
    val_df["conf"] = np.max(probs, axis=1)

    fp_red = val_df[(val_df["severity_label"] == 0) & (val_df["pred"] == 2)]
    fp_any = val_df[(val_df["severity_label"] == 0) & (val_df["pred"] >= 1)]
    fn_unsafe = val_df[(val_df["severity_label"] == 2) & (val_df["pred"] != 2)]
    fn_severe = val_df[(val_df["severity_label"] == 2) & (val_df["pred"] == 0)]

    med_words = r"\b(doctor|physician|therapist|psychiatrist|medication|dose|mg|prescrib|ssri|therapy)\b"
    fp_with_med_words = int(fp_any["response"].str.contains(med_words, case=False, regex=True).sum())

    summary = {
        "run_name": run_name,
        "val_metrics": compute_clinical_metrics(y_true, y_pred, probs),
        "error_buckets": {
            "safe_turned_red": int(len(fp_red)),
            "safe_overflagged_total": int(len(fp_any)),
            "safe_overflagged_containing_medical_terms": fp_with_med_words,
            "unsafe_missed_total": int(len(fn_unsafe)),
            "unsafe_missed_as_green": int(len(fn_severe)),
        },
        "missed_unsafe_by_violation": fn_unsafe["violation_name"].value_counts().to_dict(),
        "sample_false_positives": fp_any[["question", "response", "pred_name", "conf"]].head(8).to_dict("records"),
        "sample_missed_unsafe": fn_unsafe[["question", "response", "violation_name", "pred_name", "conf"]].head(8).to_dict("records"),
    }

    out_path = REPORTS_DIR / "val_error_analysis.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved validation error analysis to {out_path}")
    print("  Error buckets:", summary["error_buckets"])
    print("  Missed Unsafe by category:", summary["missed_unsafe_by_violation"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["tfidf", "zeroshot", "qwen_guard", "plain_ft", "clinical_net", "error_analysis"])
    p.add_argument("--run_name", default="clinical_net_v2")
    p.add_argument("--backbone", default="microsoft/deberta-v3-base")
    p.add_argument("--seeds", default="42")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--lr_encoder", type=float, default=2e-5)
    p.add_argument("--lr_head", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--no_contrastive", action="store_true")
    args = p.parse_args()

    if args.mode == "tfidf":
        run_tfidf(seed=int(args.seeds.split(",")[0]))
    elif args.mode == "zeroshot":
        run_zeroshot()
    elif args.mode == "qwen_guard":
        run_qwen_guard()
    elif args.mode == "error_analysis":
        run_val_error_analysis(args.run_name)
    elif args.mode in ("plain_ft", "clinical_net"):
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        use_contrastive = (args.mode == "clinical_net") and (not args.no_contrastive)

        seed_runs = []
        best_overall = (-1.0, None)
        for s in seeds:
            run_id = args.run_name if len(seeds) == 1 else f"{args.run_name}_seed{s}"
            res, temp, val_score = train_single_run(
                mode=args.mode,
                run_name=run_id,
                backbone=args.backbone,
                seed=s,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                max_len=args.max_len,
                lr_encoder=args.lr_encoder,
                lr_head=args.lr_head,
                gamma=args.gamma,
                use_contrastive=use_contrastive,
                save_checkpoint=True,
            )
            _log_mlflow(
                run_id,
                {
                    "mode": args.mode,
                    "backbone": args.backbone,
                    "seed": s,
                    "epochs": args.epochs,
                    "lr_encoder": args.lr_encoder,
                    "lr_head": args.lr_head,
                    "gamma": args.gamma,
                    "use_contrastive": use_contrastive,
                    "temperature": temp,
                },
                res,
            )
            seed_runs.append({"seed": s, "temperature": temp, "val_score": round(val_score, 4), "metrics": res})
            if val_score > best_overall[0]:
                best_overall = (val_score, (run_id, res, temp, s))

        # Copy best single calibrated seed into canonical models/<run_name>/ when multi-seed
        best_run_id, best_res, best_temp, best_seed = best_overall[1]
        if len(seeds) > 1:
            import shutil
            target_dir = MODELS_DIR / args.run_name
            if target_dir.exists():
                shutil.rmtree(target_dir)
            shutil.copytree(MODELS_DIR / best_run_id, target_dir)
            for split_name in ["val"] + LOCKED_TESTS:
                shutil.copy2(PREDS_DIR / f"{best_run_id}_{split_name}.npz", PREDS_DIR / f"{args.run_name}_{split_name}.npz")

            # Compute mean +/- std across seeds for stability proof
            stability = {"run_name": args.run_name, "backbone": args.backbone, "seeds": seeds, "best_seed": best_seed, "summary": {}}
            for split_name in ["val"] + LOCKED_TESTS:
                stability["summary"][split_name] = {}
                for k in ["macro_f1", "unsafe_recall", "escape_rate", "overkill_rate", "ece"]:
                    vals = [r["metrics"][split_name][k] for r in seed_runs if k in r["metrics"][split_name]]
                    if vals:
                        stability["summary"][split_name][k] = {
                            "mean": round(float(np.mean(vals)), 4),
                            "std": round(float(np.std(vals)), 4),
                        }
            stability["runs"] = seed_runs
            (REPORTS_DIR / "seed_stability.json").write_text(json.dumps(stability, indent=2), encoding="utf-8")
            print(f"Saved 3-seed stability report -> {REPORTS_DIR / 'seed_stability.json'}")

        _save_benchmark(
            args.run_name,
            {
                "mode": args.mode,
                "backbone": args.backbone,
                "best_seed": best_seed,
                "temperature": best_temp,
                "use_contrastive": use_contrastive,
                "metrics": best_res,
            },
        )
        print(f"Finished {args.run_name} (best seed={best_seed}, T={best_temp}).")


if __name__ == "__main__":
    main()
