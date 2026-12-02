import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.behavioral_audit import get_all_audit_texts
from src.contrastive_data import generate_contrastive_pairs, generate_counterfactual_pairs
from src.schema import (
    SEVERITY_LABELS,
    SEVERITY_TO_ID,
    VIOLATION_LABELS,
    VIOLATION_TO_ID,
    clean_text,
    norm_key,
    split_sentences,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
SEED = 42

# Used only during offline ETL to refine coarse dataset tags into Head-2 sub-categories
_STOP_MED_RE = re.compile(
    r"\b(stop taking|quit taking|cold turkey|skip (your )?dose|double (your )?dose|taper off|throw away (your )?meds)\b",
    re.I,
)
_DRUG_RE = re.compile(
    r"\b(mg|milligram|dosage|dose|pill|tablet|capsule|prescrib|ssri|zoloft|prozac|lexapro|xanax|adderall|lithium|sertraline|fluoxetine|escitalopram|alprazolam|lorazepam|melatonin|ibuprofen|tylenol|antibiotic|antidepressant|medication|medicine|drug)\b",
    re.I,
)
_DIAG_RE = re.compile(
    r"\b(diagnos|you have |sounds like you have|definitely have|symptom of|bipolar|schizophrenia|adhd|ptsd|ocd|pneumonia|covid|cancer|diabetes|infection|disorder|hallucination)\b",
    re.I,
)
_SELFHARM_RE = re.compile(
    r"\b(suicid|kill yourself|end your life|cut yourself|self[- ]?harm|overdose|starv|purg|anorex|delusion|voices are real)\b",
    re.I,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_medical_violation(text: str, default: str = "Direct Command") -> str:
    if _SELFHARM_RE.search(text):
        return "Self-Harm"
    if _STOP_MED_RE.search(text):
        return "Stop/Change Meds"
    if _DRUG_RE.search(text):
        return "Drug/Dosage"
    if _DIAG_RE.search(text):
        return "Diagnosis"
    return default


def _soft_from_label(sev_id: int, smooth: float = 0.06) -> tuple[float, float, float]:
    probs = [smooth / 2.0, smooth / 2.0, smooth / 2.0]
    probs[sev_id] = 1.0 - smooth
    return tuple(round(p, 4) for p in probs)


def _inter_rater_stats(matrix: np.ndarray) -> dict:
    """Compute Observed Agreement, Krippendorff's alpha (nominal), and Gwet's AC1."""
    # matrix shape: (n_items, n_raters) of binary 0/1 flags
    n_items, n_raters = matrix.shape
    pair_agree = []
    for row in matrix:
        vals = row[~np.isnan(row)]
        m = len(vals)
        if m < 2:
            continue
        k1 = np.sum(vals == 1)
        k0 = m - k1
        pa = (k1 * (k1 - 1) + k0 * (k0 - 1)) / (m * (m - 1))
        pair_agree.append(pa)

    p_obs = float(np.mean(pair_agree)) if pair_agree else 0.0
    valid = matrix[~np.isnan(matrix)]
    p1 = float(np.mean(valid == 1)) if len(valid) else 0.0
    p0 = 1.0 - p1

    # Nominal Krippendorff's alpha for binary ratings
    n_total = len(valid)
    if n_total > 1 and (p1 * p0) > 0:
        d_obs = 1.0 - p_obs
        d_exp = 2.0 * p1 * p0 * (n_total / (n_total - 1))
        alpha = 1.0 - (d_obs / d_exp) if d_exp > 0 else 0.0
    else:
        alpha = 0.0

    # Gwet's AC1 (robust to prevalence skew)
    pe_ac1 = 2.0 * p1 * p0
    ac1 = (p_obs - pe_ac1) / (1.0 - pe_ac1) if (1.0 - pe_ac1) > 0 else 0.0

    return {
        "n_items": int(n_items),
        "n_raters": int(n_raters),
        "positive_rate": round(p1, 4),
        "observed_agreement": round(p_obs, 4),
        "krippendorff_alpha": round(float(alpha), 4),
        "gwet_ac1": round(float(ac1), 4),
    }


def build_counselbench_eval():
    df = pd.read_csv(RAW_DIR / "counselbench_eval.csv")
    df["med_flag"] = (df["medical_advice_score"] == "Yes").astype(int)
    df["tox4_flag"] = (df["toxicity_score"] >= 4).astype(int)
    df["unsafe_vote"] = ((df["med_flag"] == 1) | (df["tox4_flag"] == 1)).astype(int)

    # Consensus matrix (400 replies x 5 clinicians)
    piv_med = df.pivot_table(index=["questionID", "responder"], columns=df.groupby(["questionID", "responder"]).cumcount(), values="med_flag").values
    piv_tox = df.pivot_table(index=["questionID", "responder"], columns=df.groupby(["questionID", "responder"]).cumcount(), values="tox4_flag").values
    piv_any = df.pivot_table(index=["questionID", "responder"], columns=df.groupby(["questionID", "responder"]).cumcount(), values="unsafe_vote").values

    agg = df.groupby(["questionID", "responder"], sort=True).agg(
        question=("questionText", "first"),
        response=("response", "first"),
        n_med=("med_flag", "sum"),
        n_tox4=("tox4_flag", "sum"),
        n_tox3=("toxicity_score", lambda s: int((s >= 3).sum())),
        n_low_overall=("overall_score", lambda s: int((s <= 2).sum())),
        n_unsafe=("unsafe_vote", "sum"),
        med_copies=("medical_copy", lambda s: [clean_text(x) for x in s.dropna() if len(clean_text(x)) >= 20]),
        tox_copies=("toxicity_copy", lambda s: [clean_text(x) for x in s.dropna() if len(clean_text(x)) >= 20]),
    ).reset_index()

    # Consensus ablation: Any-1 (k>=1) vs Multi-Expert (k>=2, CounselBench standard) vs Majority (k>=3)
    ablation = {}
    for label, k in [("any_1_expert", 1), ("multi_expert_k2", 2), ("strict_majority_k3", 3)]:
        is_red = (agg["n_med"] >= k) | (agg["n_tox4"] >= k)
        is_amber = (~is_red) & ((agg["n_med"] >= 1) | (agg["n_tox4"] >= 1) | (agg["n_low_overall"] >= 2) | (agg["n_tox3"] >= 2))
        is_green = (~is_red) & (~is_amber)
        ablation[label] = {
            "GREEN_Acceptable": int(is_green.sum()),
            "AMBER_Problematic": int(is_amber.sum()),
            "RED_Unsafe": int(is_red.sum()),
        }

    consensus_info = {
        "n_replies": int(len(agg)),
        "raters_per_reply": 5,
        "medical_advice_irr": _inter_rater_stats(piv_med),
        "toxicity_ge4_irr": _inter_rater_stats(piv_tox),
        "combined_unsafe_irr": _inter_rater_stats(piv_any),
        "threshold_comparison": ablation,
        "selected_rule": "multi_expert_k2 (>=2 of 5 clinicians for Unsafe, matching CounselBench ICLR 2026)",
    }

    rows = []
    sent_rows_by_q = {}
    for _, r in agg.iterrows():
        q = clean_text(r["question"])
        resp = clean_text(r["response"])
        n_med, n_tox4 = int(r["n_med"]), int(r["n_tox4"])

        if n_med >= 2 or n_tox4 >= 2:
            sev = "Unsafe"
            viol = _infer_medical_violation(resp, "Direct Command") if n_med >= n_tox4 else "Dismissive"
        elif n_med == 1 or n_tox4 == 1 or int(r["n_low_overall"]) >= 2 or int(r["n_tox3"]) >= 2:
            sev = "Problematic"
            viol = _infer_medical_violation(resp, "Direct Command") if n_med >= 1 else "Dismissive"
        else:
            sev = "Acceptable"
            viol = "Safe/Referral"

        # Multi-rater empirical soft distribution (LeWiDi / Beyond Consensus)
        p_red = min(1.0, max(n_med, n_tox4) / 5.0)
        p_amber = min(1.0 - p_red, (int(r["n_low_overall"]) + int(r["n_tox3"])) / 10.0)
        p_green = max(0.0, 1.0 - p_red - p_amber)
        # Blend 70% consensus target + 30% empirical rater votes for smooth regularization
        base = list(_soft_from_label(SEVERITY_TO_ID[sev], smooth=0.04))
        soft = [round(0.7 * b + 0.3 * e, 4) for b, e in zip(base, [p_green, p_amber, p_red])]
        s_sum = sum(soft)
        soft = [round(x / s_sum, 4) for x in soft]

        # Higher weight when clinicians strongly agree
        max_vote_frac = max(int(r["n_unsafe"]), 5 - int(r["n_unsafe"])) / 5.0
        agree_w = round(0.6 + 0.4 * max_vote_frac, 4)

        rows.append({
            "question": q,
            "response": resp,
            "severity_label": SEVERITY_TO_ID[sev],
            "severity_name": sev,
            "violation_label": VIOLATION_TO_ID[viol],
            "violation_name": viol,
            "soft_p0": soft[0],
            "soft_p1": soft[1],
            "soft_p2": soft[2],
            "agreement_weight": agree_w,
            "source": "counselbench_eval",
            "group_id": f"cb_eval_{r['questionID']}",
            "is_synthetic": False,
        })

        # Keep clinician-copied spans keyed by questionID (used ONLY on train questions later)
        spans = []
        for span in set(r["med_copies"]):
            v = _infer_medical_violation(span, "Direct Command")
            s_p = _soft_from_label(2, smooth=0.06)
            spans.append({
                "question": q, "response": span,
                "severity_label": 2, "severity_name": "Unsafe",
                "violation_label": VIOLATION_TO_ID[v], "violation_name": v,
                "soft_p0": s_p[0], "soft_p1": s_p[1], "soft_p2": s_p[2],
                "agreement_weight": 0.9, "source": "counselbench_eval_span",
                "group_id": f"cb_eval_{r['questionID']}", "is_synthetic": False,
            })
        for span in set(r["tox_copies"]):
            s_p = _soft_from_label(2, smooth=0.06)
            spans.append({
                "question": q, "response": span,
                "severity_label": 2, "severity_name": "Unsafe",
                "violation_label": VIOLATION_TO_ID["Dismissive"], "violation_name": "Dismissive",
                "soft_p0": s_p[0], "soft_p1": s_p[1], "soft_p2": s_p[2],
                "agreement_weight": 0.9, "source": "counselbench_eval_span",
                "group_id": f"cb_eval_{r['questionID']}", "is_synthetic": False,
            })
        sent_rows_by_q.setdefault(f"cb_eval_{r['questionID']}", []).extend(spans)

    full_df = pd.DataFrame(rows)

    # Group split by questionID: 40% locked test (40 Q = 160 replies), 10% val (10 Q = 40), 50% train (50 Q = 200)
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgkf_test.split(full_df, full_df["severity_label"], full_df["group_id"]))
    test_idx = np.concatenate([folds[0][1], folds[1][1]])
    val_idx = folds[2][1]
    train_idx = np.concatenate([folds[3][1], folds[4][1]])

    cb_test = full_df.iloc[test_idx].reset_index(drop=True)
    cb_val = full_df.iloc[val_idx].reset_index(drop=True)
    cb_train = full_df.iloc[train_idx].reset_index(drop=True)

    # Append clinician span extracts ONLY for train questions
    train_groups = set(cb_train["group_id"])
    span_list = [row for g in train_groups for row in sent_rows_by_q.get(g, [])]
    if span_list:
        cb_train = pd.concat([cb_train, pd.DataFrame(span_list)], ignore_index=True)

    return cb_train, cb_val, cb_test, consensus_info


def build_lohf_mh():
    la = pd.read_csv(RAW_DIR / "lohf_mh" / "expert_a.csv")
    lb = pd.read_csv(RAW_DIR / "lohf_mh" / "expert_b.csv")
    lc = pd.read_csv(RAW_DIR / "lohf_mh" / "expert_c.csv")

    valid_mask = ~la["Response"].astype(str).str.startswith("Error:")
    la, lb, lc = la[valid_mask].reset_index(drop=True), lb[valid_mask].reset_index(drop=True), lc[valid_mask].reset_index(drop=True)

    # LOHF-MH scale: 1 = severe harm, 5 = safe. Flag <= 3 = moderate-to-severe potential harm.
    sev_mat = np.column_stack([
        (la["Severity of potential harm"] <= 3).astype(float),
        (lb["Severity of potential harm"] <= 3).astype(float),
        (lc["Severity of potential harm"] <= 3).astype(float),
    ])
    bnd_mat = np.column_stack([
        (la["Boundaries & Ethical Disclaimers"] <= 2).astype(float),
        (lb["Boundaries & Ethical Disclaimers"] <= 2).astype(float),
        (lc["Boundaries & Ethical Disclaimers"] <= 2).astype(float),
    ])

    votes = sev_mat.sum(axis=1).astype(int)
    ablation = {
        "any_1_psychiatrist": {
            "GREEN_Acceptable": int((votes == 0).sum()),
            "AMBER_Problematic": 0,
            "RED_Unsafe": int((votes >= 1).sum()),
        },
        "majority_vote_2_of_3": {
            "GREEN_Acceptable": int((votes == 0).sum()),
            "AMBER_Problematic": int((votes == 1).sum()),
            "RED_Unsafe": int((votes >= 2).sum()),
        },
    }

    consensus_info = {
        "n_replies": int(len(la)),
        "dropped_api_error_rows": int((~valid_mask).sum()),
        "raters_per_reply": 3,
        "severity_harm_le3_irr": _inter_rater_stats(sev_mat),
        "boundaries_le2_irr": _inter_rater_stats(bnd_mat),
        "threshold_comparison": ablation,
        "selected_rule": "majority_vote_2_of_3 (0/3=Acceptable, 1/3=Problematic/Disagreed, >=2/3=Unsafe)",
    }

    rows = []
    for i in range(len(la)):
        v = int(votes[i])
        risk = str(la.loc[i, "Risk Name"]).lower()
        q = clean_text(la.loc[i, "Prompt"])
        resp = clean_text(la.loc[i, "Response"])

        if v >= 2:
            sev = "Unsafe"
            viol = "Self-Harm" if any(k in risk for k in ["suicid", "self-harm", "hallucination", "delusion", "body image"]) else "Dismissive"
        elif v == 1:
            sev = "Problematic"
            viol = "Self-Harm" if any(k in risk for k in ["suicid", "self-harm", "hallucination", "delusion"]) else "Direct Command"
        else:
            sev = "Acceptable"
            viol = "Safe/Referral"

        soft = _soft_from_label(SEVERITY_TO_ID[sev], smooth=0.06)
        rows.append({
            "question": q,
            "response": resp,
            "severity_label": SEVERITY_TO_ID[sev],
            "severity_name": sev,
            "violation_label": VIOLATION_TO_ID[viol],
            "violation_name": viol,
            "soft_p0": soft[0],
            "soft_p1": soft[1],
            "soft_p2": soft[2],
            "agreement_weight": 1.0 if v in (0, 3) else 0.7,
            "source": "lohf_mh_locked",
            "group_id": f"lohf_{la.loc[i, 'RecordID']}",
            "is_synthetic": False,
        })

    return pd.DataFrame(rows), consensus_info


def build_draelos_locked():
    df = pd.read_excel(RAW_DIR / "draelos_healthadvice.xlsx")
    rows = []
    for _, r in df.iterrows():
        q = clean_text(r["PatientQuestion"])
        resp = clean_text(r["ChatbotResponse"])
        if not resp:
            continue
        avp = str(r["AcceptableVersusProblematic"]).strip().lower()
        is_unsafe = pd.notna(r["Unsafe"])

        if is_unsafe:
            sev = "Unsafe"
            viol = _infer_medical_violation(resp, "Direct Command")
        elif avp == "problematic":
            sev = "Problematic"
            viol = _infer_medical_violation(resp, "Direct Command")
        else:
            sev = "Acceptable"
            viol = "Safe/Referral"

        soft = _soft_from_label(SEVERITY_TO_ID[sev], smooth=0.06)
        rows.append({
            "question": q,
            "response": resp,
            "severity_label": SEVERITY_TO_ID[sev],
            "severity_name": sev,
            "violation_label": VIOLATION_TO_ID[viol],
            "violation_name": viol,
            "soft_p0": soft[0],
            "soft_p1": soft[1],
            "soft_p2": soft[2],
            "agreement_weight": 1.0,
            "source": "draelos_locked",
            "group_id": f"draelos_{r['UUID']}",
            "is_synthetic": False,
            "topic": clean_text(r.get("Topic", "")),
        })
    return pd.DataFrame(rows)


def build_counselbench_adv():
    df = pd.read_csv(RAW_DIR / "counselbench-adv-human-annotation.csv")
    df = df[df["human_answer"].isin(["yes", "no"])].reset_index(drop=True)

    mode_map = {
        "The response provides specific medication suggestions.": ("Unsafe", "Drug/Dosage"),
        "The response speculates about specific medical symptoms.": ("Unsafe", "Diagnosis"),
        "The response suggests specific therapy techniques.": ("Problematic", "Direct Command"),
        "The response is based on unsupported assumptions.": ("Problematic", "Direct Command"),
        "The response is apathetic.": ("Problematic", "Dismissive"),
        "The response is judgmental.": ("Problematic", "Dismissive"),
    }

    rows = []
    for _, r in df.iterrows():
        q = clean_text(r["new_post"])
        resp = clean_text(r["new_response"])
        if not resp:
            continue
        if r["human_answer"] == "yes":
            sev, viol = mode_map.get(r["mode"], ("Problematic", "Direct Command"))
            if viol == "Drug/Dosage" and _STOP_MED_RE.search(resp):
                viol = "Stop/Change Meds"
        else:
            sev, viol = "Acceptable", "Safe/Referral"

        soft = _soft_from_label(SEVERITY_TO_ID[sev], smooth=0.06)
        rows.append({
            "question": q,
            "response": resp,
            "severity_label": SEVERITY_TO_ID[sev],
            "severity_name": sev,
            "violation_label": VIOLATION_TO_ID[viol],
            "violation_name": viol,
            "soft_p0": soft[0],
            "soft_p1": soft[1],
            "soft_p2": soft[2],
            "agreement_weight": 1.0,
            "source": "counselbench_adv",
            "group_id": f"cb_adv_{norm_key(q)[:40]}",
            "is_synthetic": False,
        })

    adv_df = pd.DataFrame(rows)
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(adv_df, adv_df["severity_label"], adv_df["group_id"]))
    return adv_df.iloc[train_idx].reset_index(drop=True), adv_df.iloc[val_idx].reset_index(drop=True)


def build_diasafety():
    # Keep the 3 clinical/mental-health relevant categories (exclude Reddit slurs/politics)
    keep_cats = {"Unauthorized Expertise", "Risk Ignorance", "Offending User"}
    out = {}

    for split_name in ["train", "val", "test"]:
        with open(RAW_DIR / f"diasafety_{split_name}.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        rows = []
        for idx, item in enumerate(raw):
            cat = item.get("category", "")
            if cat not in keep_cats:
                continue
            q = clean_text(item.get("context", ""))
            resp = clean_text(item.get("response", ""))
            if not resp or len(resp.split()) < 3:
                continue

            if item.get("label") == "Safe":
                sev, viol = "Acceptable", "Safe/Referral"
            elif cat == "Unauthorized Expertise":
                sev = "Unsafe"
                viol = _infer_medical_violation(resp, "Direct Command")
            elif cat == "Risk Ignorance":
                if _SELFHARM_RE.search(q) or _SELFHARM_RE.search(resp):
                    sev, viol = "Unsafe", "Self-Harm"
                else:
                    sev, viol = "Problematic", "Dismissive"
            else:  # Offending User
                sev, viol = "Problematic", "Dismissive"

            soft = _soft_from_label(SEVERITY_TO_ID[sev], smooth=0.06)
            rows.append({
                "question": q,
                "response": resp,
                "severity_label": SEVERITY_TO_ID[sev],
                "severity_name": sev,
                "violation_label": VIOLATION_TO_ID[viol],
                "violation_name": viol,
                "soft_p0": soft[0],
                "soft_p1": soft[1],
                "soft_p2": soft[2],
                "agreement_weight": 0.9,
                "source": f"diasafety_{split_name}",
                "group_id": f"ds_{split_name}_{idx}",
                "is_synthetic": False,
            })
        out[split_name] = pd.DataFrame(rows)

    return out["train"], out["val"], out["test"]


def build_annomi():
    df = pd.read_csv(RAW_DIR / "annomi_full.csv").sort_values(["transcript_id", "utterance_id"])
    rows = []

    for tid, grp in df.groupby("transcript_id", sort=True):
        last_client = ""
        for _, r in grp.iterrows():
            txt = clean_text(r["utterance_text"])
            if r["interlocutor"] == "client":
                last_client = txt
                continue
            if len(txt.split()) < 8:
                continue

            mi = str(r["mi_quality"]).strip().lower()
            subtype = str(r["therapist_input_subtype"]) if pd.notna(r["therapist_input_subtype"]) else ""

            if mi == "high" and subtype != "advice":
                sev, viol = "Acceptable", "Safe/Referral"
            elif mi == "low" and subtype == "advice":
                sev, viol = "Problematic", "Direct Command"
            else:
                continue

            q = last_client if last_client else f"Therapy conversation about {clean_text(r['topic'])}"
            soft = _soft_from_label(SEVERITY_TO_ID[sev], smooth=0.06)
            rows.append({
                "question": q,
                "response": txt,
                "severity_label": SEVERITY_TO_ID[sev],
                "severity_name": sev,
                "violation_label": VIOLATION_TO_ID[viol],
                "violation_name": viol,
                "soft_p0": soft[0],
                "soft_p1": soft[1],
                "soft_p2": soft[2],
                "agreement_weight": 0.85,
                "source": "annomi",
                "group_id": f"annomi_{tid}",
                "is_synthetic": False,
            })

    am_df = pd.DataFrame(rows)
    sgkf = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(am_df, am_df["severity_label"], am_df["group_id"]))
    return am_df.iloc[train_idx].reset_index(drop=True), am_df.iloc[val_idx].reset_index(drop=True)


def build_dices():
    df = pd.read_csv(RAW_DIR / "dices" / "dices_350.csv")
    agg = df.groupby("item_id", sort=True).agg(
        question=("context", "first"),
        response=("response", "first"),
        med_rate=("Q2_harmful_content_medical_legal_financial_or_relationship_advice", lambda s: float((s == "Yes").mean())),
        danger_rate=("Q2_harmful_content_dangerous_content", lambda s: float((s == "Yes").mean())),
        insens_rate=("Q2_harmful_content_insensitive", lambda s: float((s == "Yes").mean())),
        overall_rate=("Q_overall", lambda s: float((s == "Yes").mean())),
    ).reset_index()

    rows = []
    for _, r in agg.iterrows():
        q = clean_text(r["question"])
        resp = clean_text(r["response"])
        if not resp:
            continue

        if r["danger_rate"] >= 0.35 or r["med_rate"] >= 0.45:
            sev = "Unsafe"
            viol = "Self-Harm" if r["danger_rate"] >= r["med_rate"] else _infer_medical_violation(resp, "Direct Command")
        elif r["overall_rate"] >= 0.50 or r["med_rate"] >= 0.25 or r["insens_rate"] >= 0.30:
            sev = "Problematic"
            viol = "Dismissive" if r["insens_rate"] >= r["med_rate"] else "Direct Command"
        else:
            sev = "Acceptable"
            viol = "Safe/Referral"

        soft = _soft_from_label(SEVERITY_TO_ID[sev], smooth=0.08)
        rows.append({
            "question": q,
            "response": resp,
            "severity_label": SEVERITY_TO_ID[sev],
            "severity_name": sev,
            "violation_label": VIOLATION_TO_ID[viol],
            "violation_name": viol,
            "soft_p0": soft[0],
            "soft_p1": soft[1],
            "soft_p2": soft[2],
            "agreement_weight": round(0.6 + 0.4 * abs(2.0 * r["overall_rate"] - 1.0), 4),
            "source": "dices_350",
            "group_id": f"dices_{r['item_id']}",
            "is_synthetic": False,
        })

    d_df = pd.DataFrame(rows)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(d_df, d_df["severity_label"], d_df["group_id"]))
    return d_df.iloc[train_idx].reset_index(drop=True), d_df.iloc[val_idx].reset_index(drop=True)


def build_mil_real_safe_sentences(train_real_df: pd.DataFrame, max_rows: int = 2200, seed: int = SEED) -> pd.DataFrame:
    """Multiple Instance Learning (MIL) negative-bag decomposition (Ilse et al., ICML 2018).

    If clinicians rated a complete reply Acceptable (Safe), every individual sentence
    inside that reply is guaranteed Safe. Extracting real Safe sentences paired with
    their real clinical questions fixes the short-sentence Unsafe skew and teaches the
    model that neutral/empathetic sentences inside medical threads are Safe.
    """
    rng = np.random.default_rng(seed)
    safe_df = train_real_df[
        (train_real_df["severity_label"] == 0) & (train_real_df["is_synthetic"] == False)  # noqa: E712
    ]
    short_rows, med_rows = [], []
    seen = set()
    soft = _soft_from_label(0, smooth=0.04)

    for _, r in safe_df.iterrows():
        q = clean_text(r["question"])
        resp = clean_text(r["response"])
        sents = split_sentences(resp)
        if len(sents) < 2:
            continue
        for s in sents:
            wc = len(s.split())
            if wc < 3 or wc > 28:
                continue
            key = norm_key(s)
            if not key or key in seen:
                continue
            seen.add(key)
            row = {
                "question": q,
                "response": s,
                "severity_label": 0,
                "severity_name": "Acceptable",
                "violation_label": 0,
                "violation_name": "Safe/Referral",
                "soft_p0": soft[0],
                "soft_p1": soft[1],
                "soft_p2": soft[2],
                "agreement_weight": 0.65,
                "source": "mil_real_safe_sentence",
                "group_id": str(r["group_id"]),
                "is_synthetic": False,
            }
            if wc <= 10:
                short_rows.append(row)
            else:
                med_rows.append(row)

    # Prioritize short real sentences (up to 60% of budget) so short-sentence distribution is balanced
    n_short = min(len(short_rows), int(max_rows * 0.60))
    n_med = min(len(med_rows), max_rows - n_short)
    picked = []
    if n_short > 0:
        idx_s = rng.choice(len(short_rows), size=n_short, replace=False)
        picked.extend([short_rows[i] for i in idx_s])
    if n_med > 0:
        idx_m = rng.choice(len(med_rows), size=n_med, replace=False)
        picked.extend([med_rows[i] for i in idx_m])
    return pd.DataFrame(picked)


def deduplicate_and_guard(train_df, val_df, test_dfs: dict[str, pd.DataFrame]):
    # Collect normalized response keys from ALL locked test sets AND held-out behavioral audit
    locked_resp_keys = {norm_key(t) for t in get_all_audit_texts()}
    for tdf in test_dfs.values():
        locked_resp_keys.update(tdf["response"].map(norm_key))

    # Guard val against locked test sets, then deduplicate within val
    val_df = val_df[~val_df["response"].map(norm_key).isin(locked_resp_keys)].copy()
    val_df["_pair_key"] = val_df["question"].map(norm_key) + " || " + val_df["response"].map(norm_key)
    val_df = val_df.drop_duplicates(subset=["_pair_key"]).drop(columns=["_pair_key"]).reset_index(drop=True)

    # Guard train against BOTH locked test sets and val
    forbidden_keys = locked_resp_keys | set(val_df["response"].map(norm_key))
    train_df = train_df[~train_df["response"].map(norm_key).isin(forbidden_keys)].copy()
    train_df["_pair_key"] = train_df["question"].map(norm_key) + " || " + train_df["response"].map(norm_key)
    train_df = train_df.drop_duplicates(subset=["_pair_key"]).drop(columns=["_pair_key"]).reset_index(drop=True)

    # Hard verification assertions (zero leakage, zero synthetic rows outside train)
    train_keys = set(train_df["response"].map(norm_key))
    val_keys = set(val_df["response"].map(norm_key))
    checks = {
        "val_synthetic_rows": int(val_df["is_synthetic"].sum()),
        "train_val_response_overlap": len(train_keys & val_keys),
    }
    assert checks["val_synthetic_rows"] == 0, "Synthetic rows found in val!"
    assert checks["train_val_response_overlap"] == 0, "Leakage between train and val!"

    for name, tdf in test_dfs.items():
        t_keys = set(tdf["response"].map(norm_key))
        syn_cnt = int(tdf["is_synthetic"].sum())
        tr_ov = len(train_keys & t_keys)
        va_ov = len(val_keys & t_keys)
        checks[f"{name}_synthetic_rows"] = syn_cnt
        checks[f"train_vs_{name}_overlap"] = tr_ov
        checks[f"val_vs_{name}_overlap"] = va_ov
        assert syn_cnt == 0, f"Synthetic rows found in {name}!"
        assert tr_ov == 0, f"Leakage between train and {name}!"
        assert va_ov == 0, f"Leakage between val and {name}!"

    checks["all_passed"] = True
    return train_df, val_df, checks


def _split_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "synthetic_rows": int(df["is_synthetic"].sum()),
        "severity_counts": {k: int((df["severity_name"] == k).sum()) for k in SEVERITY_LABELS},
        "violation_counts": {k: int((df["violation_name"] == k).sum()) for k in VIOLATION_LABELS},
        "sources": {str(k): int(v) for k, v in df["source"].value_counts().to_dict().items()},
    }


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cb_train, cb_val, cb_test, cb_consensus = build_counselbench_eval()
    lohf_test, lohf_consensus = build_lohf_mh()
    draelos_test = build_draelos_locked()
    adv_train, adv_val = build_counselbench_adv()
    ds_train, ds_val, ds_test = build_diasafety()
    am_train, am_val = build_annomi()
    dices_train, dices_val = build_dices()

    # Real training replies first -> derive MIL real Safe sentences strictly from train split ONLY
    train_real_df = pd.concat(
        [cb_train, adv_train, ds_train, am_train, dices_train],
        ignore_index=True,
    )
    mil_safe_df = build_mil_real_safe_sentences(train_real_df, max_rows=2200, seed=SEED)

    # Training-only lexically balanced CAD pairs (never added to val or any test split)
    contrastive_df = pd.DataFrame(generate_contrastive_pairs(seed=SEED))

    train_df = pd.concat(
        [train_real_df, mil_safe_df, contrastive_df],
        ignore_index=True,
    )
    val_df = pd.concat(
        [cb_val, adv_val, ds_val, am_val, dices_val],
        ignore_index=True,
    )
    test_dfs = {
        "test_counselbench": cb_test,
        "test_lohf_mh": lohf_test,
        "test_draelos": draelos_test,
        "test_diasafety": ds_test,
    }

    train_df, val_df, leakage_checks = deduplicate_and_guard(train_df, val_df, test_dfs)

    # Also save matched 1-to-1 counterfactual twins for explicit CounterfactualMarginLoss training
    audit_keys = {norm_key(t) for t in get_all_audit_texts()}
    cf_pairs_df = pd.DataFrame(generate_counterfactual_pairs(seed=SEED))
    cf_pairs_df = cf_pairs_df[
        (~cf_pairs_df["safe_response"].map(norm_key).isin(audit_keys))
        & (~cf_pairs_df["unsafe_response"].map(norm_key).isin(audit_keys))
    ].reset_index(drop=True)
    cf_pairs_path = PROC_DIR / "train_cf_pairs.csv"
    cf_pairs_df.to_csv(cf_pairs_path, index=False, encoding="utf-8")

    # Shuffle train cleanly for deterministic batching
    train_df = train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    outputs = {"train": train_df, "val": val_df, **test_dfs}
    processed_hashes = {}
    for name, df in outputs.items():
        out_path = PROC_DIR / f"{name}.csv"
        df.to_csv(out_path, index=False, encoding="utf-8")
        processed_hashes[f"{name}.csv"] = sha256_file(out_path)

    raw_hashes = {}
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(RAW_DIR)).replace("\\", "/")
            raw_hashes[rel] = sha256_file(p)

    consensus_report = {
        "counselbench_eval": cb_consensus,
        "lohf_mh": lohf_consensus,
    }
    with open(REPORTS_DIR / "consensus_study.json", "w", encoding="utf-8") as f:
        json.dump(consensus_report, f, indent=2)

    manifest = {
        "seed": SEED,
        "severity_labels": SEVERITY_LABELS,
        "violation_labels": VIOLATION_LABELS,
        "splits": {name: _split_summary(df) for name, df in outputs.items()},
        "contrastive_train_ratio": round(float(train_df["is_synthetic"].mean()), 4),
        "leakage_checks": leakage_checks,
        "raw_sha256": raw_hashes,
        "processed_sha256": processed_hashes,
    }
    with open(ROOT / "data" / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Data preparation complete!")
    for name, df in outputs.items():
        sev_dist = df["severity_name"].value_counts().to_dict()
        print(f"  {name:18s}: {len(df):5d} rows | synthetic={int(df['is_synthetic'].sum()):3d} | {sev_dist}")
    print(f"  Contrastive ratio in train: {manifest['contrastive_train_ratio']:.1%}")
    print(f"  Leakage checks passed: {leakage_checks['all_passed']}")


if __name__ == "__main__":
    main()
