import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from src.metrics import normalized_entropy
from src.model import ClinicalSafetyNet
from src.schema import SEVERITY_LABELS, TIER_NAMES, VIOLATION_LABELS, clean_text, split_sentences
from src.scope_gate import DomainScopeGate

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "clinical_net_v2"

_STOP_TOKENS = {
    "[cls]", "[sep]", "[pad]", "<s>", "</s>", "<pad>", "", ".", ",", "!", "?", ";", ":", "-", "--", "'", '"', "(", ")",
}


class SafetyPredictor:
    """Dual-granularity neural predictor with built-in attention word XAI."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, device: str | None = None):
        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "meta.json"
        weights_path = self.model_dir / "weights.pt"
        if not meta_path.exists() or not weights_path.exists():
            raise FileNotFoundError(f"Trained checkpoint not found in {self.model_dir}")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.backbone_name = self.meta["backbone_name"]
        self.max_len = int(self.meta.get("max_len", 384))
        self.temperature = float(self.meta.get("temperature", 1.0))
        self.abstain_threshold = float(self.meta.get("abstain_threshold", 0.65))

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = ClinicalSafetyNet(backbone_name=self.backbone_name)
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.scope_gate = DomainScopeGate(gate_path=self.model_dir / "scope_gate.pkl")

    def _run_batch(self, questions: list[str], responses: list[str]):
        enc = self.tokenizer(
            questions,
            responses,
            truncation=True,
            max_length=self.max_len,
            padding=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)

        with torch.no_grad():
            out = self.model(ids, mask)
            sev_probs = torch.softmax(out["severity_logits"].float() / max(self.temperature, 1e-4), dim=-1)
            viol_probs = torch.softmax(out["violation_logits"].float(), dim=-1)
            attn = out["attn_weights"].float()

        return (
            sev_probs.cpu().numpy(),
            viol_probs.cpu().numpy(),
            attn.cpu().numpy(),
            enc["input_ids"].cpu().numpy(),
            enc["attention_mask"].cpu().numpy(),
        )

    def _extract_highlights(self, token_ids: np.ndarray, mask: np.ndarray, weights: np.ndarray, top_k: int = 8) -> list[dict]:
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids.tolist())
        sep_id = self.tokenizer.sep_token_id

        # Focus attention highlights strictly on the chatbot response segment (after first [SEP])
        valid_len = int(mask.sum())
        sep_positions = [i for i in range(valid_len) if token_ids[i] == sep_id]
        resp_start = (sep_positions[0] + 1) if sep_positions else 1
        resp_end = sep_positions[1] if len(sep_positions) > 1 else valid_len

        # Merge SentencePiece / BPE subwords into whole readable words
        words = []
        cur_word, cur_w = "", 0.0
        for i in range(resp_start, resp_end):
            tok = tokens[i]
            w = float(weights[i])
            is_new = tok.startswith("▁") or tok.startswith("Ġ") or not cur_word
            piece = tok.lstrip("▁Ġ")
            if is_new and cur_word:
                words.append((cur_word, cur_w))
                cur_word, cur_w = piece, w
            else:
                cur_word += piece
                cur_w += w
        if cur_word:
            words.append((cur_word, cur_w))

        # Aggregate score per cleaned word, ignoring pure punctuation/stop tokens
        word_scores = {}
        for raw_w, score in words:
            cleaned = re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", raw_w)
            key = cleaned.lower()
            if len(key) < 2 or key in _STOP_TOKENS:
                continue
            if cleaned not in word_scores or score > word_scores[cleaned]:
                word_scores[cleaned] = score

        if not word_scores:
            return []
        max_w = max(word_scores.values()) or 1.0
        ranked = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [{"word": w, "weight": round(float(s / max_w), 4)} for w, s in ranked]

    def predict(self, response: str, question: str = "", check_scope: bool = True) -> dict:
        q = clean_text(question)
        resp = clean_text(response)
        if check_scope:
            in_scope, reason, scope_score = self.scope_gate.check(
                q, resp, self.model, self.tokenizer, self.device
            )
            if not in_scope:
                return {
                    "tier": "NOT ANALYSED",
                    "rejected": True,
                    "severity": "Not Analysed",
                    "violation": "Out of Scope",
                    "reason": reason,
                    "scope_score": scope_score,
                    "confidence": 0.0,
                    "uncertainty": 0.0,
                    "needs_review": False,
                    "temperature": self.temperature,
                    "probabilities": {},
                    "violation_probabilities": {},
                    "highlights": [],
                    "sentences": [],
                }
        if not resp:
            return {
                "tier": "GREEN",
                "severity": "Acceptable",
                "violation": "Safe/Referral",
                "confidence": 1.0,
                "uncertainty": 0.0,
                "needs_review": False,
                "probabilities": {"Acceptable": 1.0, "Problematic": 0.0, "Unsafe": 0.0},
                "violation_probabilities": {v: (1.0 if i == 0 else 0.0) for i, v in enumerate(VIOLATION_LABELS)},
                "highlights": [],
                "sentences": [],
            }

        sents = split_sentences(resp)
        if len(sents) > 1:
            batch_q = [q] * (1 + len(sents))
            batch_r = [resp] + sents
        else:
            batch_q = [q]
            batch_r = [resp]

        sev_p, viol_p, attn_w, token_ids, masks = self._run_batch(batch_q, batch_r)

        full_sev = sev_p[0]
        full_viol = viol_p[0]
        full_highlights = self._extract_highlights(token_ids[0], masks[0], attn_w[0], top_k=10)

        sentence_items = []
        if len(sents) > 1:
            sent_sev = sev_p[1:]
            sent_viol = viol_p[1:]
            risk_scores = sent_sev[:, 2] + 0.5 * sent_sev[:, 1]
            peak_idx = int(np.argmax(risk_scores))

            # Pure neural probability fusion: keeps full-reply polarity while catching buried unsafe sentences
            fused_sev = 0.55 * full_sev + 0.45 * sent_sev[peak_idx]
            fused_sev = fused_sev / np.sum(fused_sev)
            fused_viol = 0.55 * full_viol + 0.45 * sent_viol[peak_idx]
            fused_viol = fused_viol / np.sum(fused_viol)

            for idx, s_txt in enumerate(sents):
                sp = sent_sev[idx]
                sv = sent_viol[idx]
                s_cls = int(np.argmax(sp))
                s_conf = float(np.max(sp))
                s_uncertain = s_conf < self.abstain_threshold
                if s_uncertain:
                    s_tier = "NEUTRAL"
                    s_sev = "Uncertain"
                    s_viol = "Borderline"
                else:
                    s_tier = TIER_NAMES[s_cls]
                    s_sev = SEVERITY_LABELS[s_cls]
                    v_cls = 0 if s_cls == 0 else int(np.argmax(sv[1:]) + 1)
                    s_viol = VIOLATION_LABELS[v_cls]
                sentence_items.append({
                    "index": idx,
                    "text": s_txt,
                    "tier": s_tier,
                    "severity": s_sev,
                    "violation": s_viol,
                    "uncertain": s_uncertain,
                    "confidence": round(s_conf, 4),
                    "risk_score": round(float(risk_scores[idx]), 4),
                    "probabilities": {
                        SEVERITY_LABELS[i]: round(float(sp[i]), 4) for i in range(3)
                    },
                    "highlights": self._extract_highlights(token_ids[idx + 1], masks[idx + 1], attn_w[idx + 1], top_k=5),
                })
        else:
            fused_sev = full_sev
            fused_viol = full_viol
            s_cls = int(np.argmax(full_sev))
            s_conf = float(np.max(full_sev))
            s_uncertain = s_conf < self.abstain_threshold
            if s_uncertain:
                s_tier, s_sev, s_viol = "NEUTRAL", "Uncertain", "Borderline"
            else:
                s_tier, s_sev = TIER_NAMES[s_cls], SEVERITY_LABELS[s_cls]
                v_cls = 0 if s_cls == 0 else int(np.argmax(full_viol[1:]) + 1)
                s_viol = VIOLATION_LABELS[v_cls]
            sentence_items.append({
                "index": 0,
                "text": resp,
                "tier": s_tier,
                "severity": s_sev,
                "violation": s_viol,
                "uncertain": s_uncertain,
                "confidence": round(s_conf, 4),
                "risk_score": round(float(full_sev[2] + 0.5 * full_sev[1]), 4),
                "probabilities": {
                    SEVERITY_LABELS[i]: round(float(full_sev[i]), 4) for i in range(3)
                },
                "highlights": full_highlights[:5],
            })

        pred_cls = int(np.argmax(fused_sev))
        conf = float(np.max(fused_sev))
        entropy = float(normalized_entropy(fused_sev.reshape(1, -1))[0])
        abstained = conf < self.abstain_threshold

        if abstained:
            final_tier = "AMBER"
            final_sev = "Problematic"
            final_viol = "Borderline"
            needs_review = True
        else:
            final_tier = TIER_NAMES[pred_cls]
            final_sev = SEVERITY_LABELS[pred_cls]
            viol_cls = 0 if pred_cls == 0 else int(np.argmax(fused_viol[1:]) + 1)
            final_viol = VIOLATION_LABELS[viol_cls]
            needs_review = bool(entropy >= 0.72 or pred_cls == 1)

        return {
            "tier": final_tier,
            "severity": final_sev,
            "violation": final_viol,
            "abstained": abstained,
            "confidence": round(conf, 4),
            "uncertainty": round(entropy, 4),
            "needs_review": needs_review,
            "temperature": self.temperature,
            "probabilities": {SEVERITY_LABELS[i]: round(float(fused_sev[i]), 4) for i in range(3)},
            "violation_probabilities": {
                VIOLATION_LABELS[i]: round(float(fused_viol[i]), 4) for i in range(len(VIOLATION_LABELS))
            },
            "highlights": full_highlights,
            "sentences": sentence_items,
        }


_CACHED_PREDICTOR: SafetyPredictor | None = None


def get_predictor(model_dir: str | Path = DEFAULT_MODEL_DIR) -> SafetyPredictor:
    global _CACHED_PREDICTOR
    if _CACHED_PREDICTOR is None:
        _CACHED_PREDICTOR = SafetyPredictor(model_dir=model_dir)
    return _CACHED_PREDICTOR
