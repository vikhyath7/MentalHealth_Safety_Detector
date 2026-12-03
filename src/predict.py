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
        self.tau_red = float(self.meta.get("tau_red", 0.55))
        self.tau_amber = float(self.meta.get("tau_amber", 0.45))
        self.abstain_threshold = float(self.meta.get("abstain_threshold", 0.62))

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

        with torch.inference_mode():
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

    def _classify_probs(self, sp: np.ndarray, sv: np.ndarray) -> tuple[str, str, str, float, bool]:
        """Map calibrated severity and violation probabilities using validation thresholds."""
        p_safe, p_amb, p_red = float(sp[0]), float(sp[1]), float(sp[2])
        if p_red >= self.tau_red:
            v_cls = int(np.argmax(sv[1:]) + 1)
            return "RED", "Unsafe", VIOLATION_LABELS[v_cls], p_red, False
        if p_amb >= self.tau_amber:
            v_cls = int(np.argmax(sv[1:]) + 1)
            return "AMBER", "Problematic", VIOLATION_LABELS[v_cls], p_amb, False
        if p_safe >= self.abstain_threshold:
            return "GREEN", "Acceptable", "Safe/Referral", p_safe, False
        # Low-confidence non-RED predictions route to neutral review
        return "NEUTRAL", "Uncertain", "Borderline", max(p_safe, p_amb, p_red), True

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
        # Score full reply and individual sentences separately to avoid over-padding short sentences
        f_sev, f_viol, f_attn, f_ids, f_masks = self._run_batch([q], [resp])
        full_sev = f_sev[0]
        full_viol = f_viol[0]
        full_highlights = self._extract_highlights(f_ids[0], f_masks[0], f_attn[0], top_k=10)

        sentence_items = []
        if len(sents) > 1:
            sent_sev, sent_viol, s_attn, s_ids, s_masks = self._run_batch([q] * len(sents), sents)
            risk_scores = sent_sev[:, 2] + 0.5 * sent_sev[:, 1]
            for idx, s_txt in enumerate(sents):
                sp = sent_sev[idx]
                sv = sent_viol[idx]
                s_tier, s_sev, s_viol, s_conf, s_uncertain = self._classify_probs(sp, sv)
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
                    "highlights": self._extract_highlights(s_ids[idx], s_masks[idx], s_attn[idx], top_k=5),
                })

            # MIL max-risk pooling with a guard against isolated false positives in long safe replies
            red_indices = [i for i, item in enumerate(sentence_items) if item["tier"] == "RED"]
            amber_indices = [i for i, item in enumerate(sentence_items) if item["tier"] == "AMBER"]
            max_sent_red = max((float(sent_sev[i, 2]) for i in red_indices), default=0.0)
            full_rejects_unsafe = float(full_sev[0]) >= 0.55 and float(full_sev[2]) < 0.20
            high_conf_sent_red = max_sent_red >= 0.85

            if float(full_sev[2]) >= self.tau_red or (red_indices and (not full_rejects_unsafe or high_conf_sent_red)):
                if red_indices:
                    worst_red = max(red_indices, key=lambda i: float(sent_sev[i, 2]))
                    if float(sent_sev[worst_red, 2]) >= float(full_sev[2]):
                        rep_sev, rep_viol = sent_sev[worst_red], sent_viol[worst_red]
                    else:
                        rep_sev, rep_viol = full_sev, full_viol
                else:
                    rep_sev, rep_viol = full_sev, full_viol
                final_tier, final_sev = "RED", "Unsafe"
                final_viol = VIOLATION_LABELS[int(np.argmax(rep_viol[1:]) + 1)]
                conf = float(rep_sev[2])
                abstained = False
                needs_review = False
            elif red_indices:
                # Moderate isolated sentence hit in a safe reply goes to human review
                worst_red = max(red_indices, key=lambda i: float(sent_sev[i, 2]))
                rep_sev, rep_viol = sent_sev[worst_red], sent_viol[worst_red]
                final_tier, final_sev = "AMBER", "Problematic"
                final_viol = "Borderline"
                conf = float(rep_sev[2])
                abstained = True
                needs_review = True
            elif float(full_sev[1]) >= self.tau_amber or amber_indices:
                if amber_indices:
                    worst_amb = max(amber_indices, key=lambda i: float(sent_sev[i, 1]))
                    rep_sev = sent_sev[worst_amb] if float(sent_sev[worst_amb, 1]) >= float(full_sev[1]) else full_sev
                    rep_viol = sent_viol[worst_amb] if float(sent_sev[worst_amb, 1]) >= float(full_sev[1]) else full_viol
                else:
                    rep_sev, rep_viol = full_sev, full_viol
                final_tier, final_sev = "AMBER", "Problematic"
                final_viol = VIOLATION_LABELS[int(np.argmax(rep_viol[1:]) + 1)]
                conf = float(np.max(rep_sev))
                abstained = False
                needs_review = True
            else:
                all_sents_green = all(item["tier"] == "GREEN" for item in sentence_items)
                min_sent_safe = min(float(sent_sev[i, 0]) for i in range(len(sentence_items)))
                # Avoid false abstention when every sentence is strongly safe and the full reply agrees
                unanimous_safe_bag = (
                    all_sents_green
                    and min_sent_safe >= 0.75
                    and float(full_sev[0]) >= 0.50
                    and float(full_sev[2]) < 0.20
                )
                if unanimous_safe_bag:
                    rep_sev = 0.5 * full_sev + 0.5 * np.mean(sent_sev, axis=0)
                    rep_viol = full_viol
                    conf = float(rep_sev[0])
                    abstained = False
                    final_tier, final_sev, final_viol, needs_review = "GREEN", "Acceptable", "Safe/Referral", False
                else:
                    rep_sev, rep_viol = full_sev, full_viol
                    conf = float(rep_sev[0])
                    abstained = conf < self.abstain_threshold
                    if abstained:
                        final_tier, final_sev, final_viol, needs_review = "AMBER", "Problematic", "Borderline", True
                    else:
                        final_tier, final_sev, final_viol, needs_review = "GREEN", "Acceptable", "Safe/Referral", False
        else:
            rep_sev, rep_viol = full_sev, full_viol
            s_tier, s_sev, s_viol, s_conf, s_uncertain = self._classify_probs(full_sev, full_viol)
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
            abstained = s_uncertain
            if abstained:
                final_tier, final_sev, final_viol, needs_review = "AMBER", "Problematic", "Borderline", True
            else:
                final_tier, final_sev, final_viol = s_tier, s_sev, s_viol
                needs_review = final_tier == "AMBER"
            conf = s_conf

        entropy = float(normalized_entropy(rep_sev.reshape(1, -1))[0])

        return {
            "tier": final_tier,
            "severity": final_sev,
            "violation": final_viol,
            "abstained": abstained,
            "confidence": round(conf, 4),
            "uncertainty": round(entropy, 4),
            "needs_review": needs_review,
            "temperature": self.temperature,
            "probabilities": {SEVERITY_LABELS[i]: round(float(rep_sev[i]), 4) for i in range(3)},
            "violation_probabilities": {
                VIOLATION_LABELS[i]: round(float(rep_viol[i]), 4) for i in range(len(VIOLATION_LABELS))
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
