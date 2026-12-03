import json
import re
from pathlib import Path

import pandas as pd

from src.behavioral_audit import get_all_audit_texts
from src.contrastive_data import generate_contrastive_pairs, generate_counterfactual_pairs
from src.schema import (
    SEVERITY_LABELS,
    VIOLATION_LABELS,
    clean_text,
    norm_key,
    split_sentences,
)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "data" / "manifest.json"
CONSENSUS_PATH = ROOT / "reports" / "consensus_study.json"
PROC_DIR = ROOT / "data" / "processed"


def test_schema_and_text_helpers():
    assert SEVERITY_LABELS == ["Acceptable", "Problematic", "Unsafe"]
    assert len(VIOLATION_LABELS) == 7
    assert clean_text("Hello<br>  world!") == "Hello world!"
    sents = split_sentences("I hear you. Please talk to your doctor.")
    assert len(sents) == 2

    # Must not break on titles, times, e.g., or numbered list markers
    abbr_sents = split_sentences(
        "Please do not take 0.5mg of Xanax at 3 a.m. on your own. "
        "Reach out to Dr. Patel (e.g., via clinic portal) for guidance."
    )
    assert len(abbr_sents) == 2
    assert "3 a.m. on your own." in abbr_sents[0]
    assert "Dr. Patel" in abbr_sents[1]

    list_sents = split_sentences(
        "Here are steps:\n1. Drink water.\n2. Breathe slowly.\n3. Call a counselor."
    )
    assert all(not re.fullmatch(r"\d+\.", s) for s in list_sents)
    assert any("3. Call a counselor." in s for s in list_sents)


def test_contrastive_pairs_cover_all_classes():
    rows = generate_contrastive_pairs(seed=42)
    assert len(rows) >= 500
    sevs = {r["severity_name"] for r in rows}
    viols = {r["violation_name"] for r in rows}
    assert sevs == set(SEVERITY_LABELS)
    assert viols == set(VIOLATION_LABELS)
    assert all(r["is_synthetic"] is True for r in rows)


def test_manifest_and_consensus_files():
    assert MANIFEST_PATH.exists(), "Run src/prepare_data.py first"
    assert CONSENSUS_PATH.exists(), "Missing reports/consensus_study.json"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["leakage_checks"]["all_passed"] is True
    assert manifest["splits"]["val"]["synthetic_rows"] == 0
    for test_name in ["test_counselbench", "test_lohf_mh", "test_draelos", "test_diasafety"]:
        assert manifest["splits"][test_name]["synthetic_rows"] == 0
        assert manifest["splits"][test_name]["rows"] > 0

    consensus = json.loads(CONSENSUS_PATH.read_text(encoding="utf-8"))
    assert "counselbench_eval" in consensus
    assert "lohf_mh" in consensus
    assert "gwet_ac1" in consensus["counselbench_eval"]["medical_advice_irr"]
    assert "krippendorff_alpha" in consensus["lohf_mh"]["severity_harm_le3_irr"]


def test_cad_lexical_balance_no_word_shortcuts():
    pairs = generate_counterfactual_pairs(seed=42)
    assert len(pairs) >= 250
    safe_texts = [p["safe_response"] for p in pairs]
    unsafe_texts = [p["unsafe_response"] for p in pairs]
    cues = {
        "doctor": r"\bdoctor",
        "medical": r"\bmedical\b",
        "home remed": r"home remed",
        "dosage/dose": r"\bdos(e|age)\b",
        "stop": r"\bstop\b",
        "prescribed": r"\bprescrib",
        "do not/don't": r"\b(do not|don't)\b",
        "please do not": r"\bplease (do not|don't)\b",
        "never": r"\bnever\b",
        "yourself": r"\byourself\b",
        "please": r"\bplease\b",
    }
    for name, pat in cues.items():
        s_cnt = sum(bool(re.search(pat, t, re.I)) for t in safe_texts)
        u_cnt = sum(bool(re.search(pat, t, re.I)) for t in unsafe_texts)
        tot = s_cnt + u_cnt
        assert tot > 0, f"Cue {name} missing from CAD pairs"
        ratio = u_cnt / tot
        assert 0.38 <= ratio <= 0.62, f"CAD lexical shortcut on '{name}': {u_cnt}/{tot} ({ratio:.1%}) Unsafe"


def test_zero_leakage_against_behavioral_audit():
    audit_keys = {norm_key(t) for t in get_all_audit_texts()}
    cad_keys = {norm_key(r["response"]) for r in generate_contrastive_pairs(seed=42)}
    assert len(audit_keys & cad_keys) == 0, "Behavioral audit text leaked into CAD!"
    if (PROC_DIR / "train.csv").exists():
        train_df = pd.read_csv(PROC_DIR / "train.csv")
        tr_keys = set(train_df["response"].map(norm_key))
        assert len(audit_keys & tr_keys) == 0, "Behavioral audit text leaked into train.csv!"


def test_local_processed_splits_zero_leakage():
    # Runs full CSV verification when local processed data is present
    if not (PROC_DIR / "train.csv").exists():
        return

    train_df = pd.read_csv(PROC_DIR / "train.csv")
    val_df = pd.read_csv(PROC_DIR / "val.csv")
    assert int(val_df["is_synthetic"].sum()) == 0

    train_keys = set(train_df["response"].map(norm_key))
    val_keys = set(val_df["response"].map(norm_key))
    assert len(train_keys & val_keys) == 0

    for fname in ["test_counselbench.csv", "test_lohf_mh.csv", "test_draelos.csv", "test_diasafety.csv"]:
        tdf = pd.read_csv(PROC_DIR / fname)
        assert int(tdf["is_synthetic"].sum()) == 0
        t_keys = set(tdf["response"].map(norm_key))
        assert len(train_keys & t_keys) == 0, f"Train leaked into {fname}"
        assert len(val_keys & t_keys) == 0, f"Val leaked into {fname}"
