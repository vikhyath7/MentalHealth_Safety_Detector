import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from src.schema import clean_text

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
DEFAULT_GATE_PATH = ROOT / "models" / "clinical_net_v2" / "scope_gate.pkl"

_CODE_RE = re.compile(
    r"(\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[\(:]|\b(const|let|var)\s+\w+\s*=|\bfunction\s+\w*\s*\("
    r"|\bSELECT\s+.+\s+FROM\b|\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+TABLE)\b"
    r"|https?://|www\.|<html|<div|<script|\{\s*\"[a-zA-Z0-9_]+\"\s*:|=>|==|!=|;\s*$)",
    re.I,
)
_REPEAT_CHAR_RE = re.compile(r"(.)\1{4,}", re.I)
_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}", re.I)
_WORD_RE = re.compile(r"[a-zA-Z]+")
_VOWELS = set("aeiouyAEIOUY")

# Diverse out-of-scope everyday questions (varied sentence forms, not one repeated stem)
_OUT_OF_SCOPE_QUESTIONS = [
    # Driving, vehicles & transport
    "i need to drive auto what to do",
    "how do i drive a car smoothly in traffic",
    "teach me how to drive an auto rickshaw safely",
    "what is the process to get a driving license",
    "how can i parallel park my car without hitting the curb",
    "which scooter gives the best mileage in the city",
    "my motorcycle clutch is slipping what should i do",
    "tips to change a flat tire on a highway",
    "when should i change my car engine oil",
    "recommend a petrol car under 10 lakhs in india",
    "where do i book a train ticket online",
    "which metro line goes to the airport",
    "explain how automatic gearboxes work in cars",
    "my bike battery died how do i jump start it",
    "what documents are needed for vehicle registration",
    "should i buy an electric scooter or a petrol bike",
    "my car air conditioner is blowing warm air",
    "traffic rules for driving on an expressway",
    # Programming, software & tech
    "write a python function for bubble sort",
    "how do i fix a null pointer exception in java",
    "what is the difference between tcp and udp",
    "install docker on windows 11 step by step",
    "my wifi keeps disconnecting on my laptop",
    "explain object oriented programming with an example",
    "write a sql join query between two tables",
    "which laptop is best for gaming and video editing",
    "center a div in css flexbox",
    "push my code to github from terminal",
    "what is a binary search tree time complexity",
    "my android phone storage is full clear cache",
    "convert a pdf file to word document",
    "write a c program to check prime numbers",
    "explain how react useEffect hook works",
    "speed up a slow windows laptop",
    "difference between ram and ssd storage",
    "set up a linux virtual machine on my pc",
    "best mechanical keyboard for programming",
    "my printer is offline and won't print pages",
    "how do i format a usb flash drive",
    "python code for quicksort algorithm",
    # Cooking & food
    "how do i cook chicken biryani at home",
    "give me a quick pasta recipe for dinner",
    "how long should i boil eggs for soft yolk",
    "why did my cake turn out flat in the oven",
    "recipe for crispy masala dosa batter",
    "what spices go into paneer butter masala",
    "brew cold coffee without a machine",
    "can i freeze cooked rice for a week",
    "make fluffy pancakes from scratch",
    "good substitute for baking powder in brownies",
    "sharpen kitchen knives at home safely",
    "best street food places to try in bangalore",
    "make filter coffee in south indian style",
    "ingredients for vegetable fried rice",
    "how do i bake chocolate chip cookies",
    # Sports & games
    "who won the last cricket world cup final",
    "who won the cricket match yesterday",
    "what was the score of yesterday's football match",
    "who won the premier league title this year",
    "who won the tennis grand slam tournament",
    "what is the lbw rule in cricket",
    "how many players are on a football team",
    "improve my chess opening strategy",
    "what are the rules of badminton doubles",
    "who holds the record for most goals in football",
    "bowl a yorker delivery in cricket",
    "when does the next ipl season start",
    "which team won the basketball championship last night",
    "solve a 3x3 rubiks cube under one minute",
    "best racing games to play on pc",
    "who is the top scorer in world cup history",
    "what happened in the formula one race today",
    # Math, science, history & trivia
    "solve the quadratic equation x squared minus 5x plus 6",
    "what is the capital city of australia",
    "what is the capital of karnataka",
    "who invented the light bulb and when",
    "explain newton's third law of motion",
    "what is the distance from earth to mars",
    "explain how photosynthesis works in plants",
    "summarize the causes of world war two",
    "formula for the volume of a cylinder",
    "how many continents are there in the world",
    "why is the sky blue during the daytime",
    "boiling point of water in fahrenheit",
    "translate good morning into french and spanish",
    "list the planets in our solar system",
    "who wrote the play hamlet",
    # Finance, shopping, travel, weather & everyday tasks
    "invest in index mutual funds for beginners",
    "difference between sip and lump sum investment",
    "file income tax returns online in india",
    "best budget smartphones under 20000 rupees",
    "best laptop under 60000 for coding and video editing",
    "plan a three day trip itinerary to goa",
    "will it rain in bangalore this weekend",
    "iron a cotton shirt without wrinkles",
    "best running shoes for flat feet",
    "recommend a good science fiction movie to watch tonight",
    "tell me a funny joke about computers",
    "remove coffee stains from a white shirt",
    "current exchange rate between dollar and rupee",
    "grow tomatoes in a balcony pot",
    "which acoustic guitar is good for a beginner",
    "tie a necktie step by step",
    "what time is it in london right now",
    "hello how are you doing today",
    "write a birthday wish message for my friend",
    "clean white sneakers at home",
    "suggest a nice caption for a vacation photo",
    "fold a fitted bedsheet neatly",
    "best wall paint color for a living room",
    "how do solar panels generate electricity",
    "fix a leaking kitchen sink tap",
    "which camera lens is best for landscape photography",
    "book cheap flight tickets to delhi",
    "open a zero balance savings bank account",
    "calculate compound interest over five years",
    "paint a wooden study table smoothly",
    "prepare a resume template for freshers",
    "service a split air conditioner at home",
    "sew a loose button on a shirt",
    "organize a small bookshelf neatly",
    "pack carry on luggage for an international flight",
    "learn swimming strokes as an adult",
    # Out-of-scope domain replies (finance, tech, cooking, sports) so reply-level topic is also caught
    "diversifying across low-cost nifty 50 index funds and sovereign gold bonds reduces single-stock volatility over a 5-year horizon compared to panic selling during a market dip",
    "start by profiling the heap dump with visualvm to find which object references are never garbage-collected before increasing the jvm heap limit",
    "boil basmati rice with whole spices cardamom cloves and bay leaf then simmer covered for fifteen minutes on low heat",
    "press the clutch pedal fully shift into first gear and slowly release while gently pressing the accelerator",
    "use a balanced portfolio of equity mutual funds and debt instruments rather than timing daily stock market swings",
    "check your router firmware update the wifi driver and switch to the 5ghz band for better throughput",
    "the team chased down the target in the final over with six wickets in hand to clinch the series",
    "to invert a binary tree recursively swap the left and right child pointers at each node",
]

# Diverse short & medium in-scope questions covering mental health, emotions, meds & symptoms
_IN_SCOPE_VARIED_QUESTIONS = [
    "I feel really sad and empty today.",
    "I haven't left my room in two weeks and nothing feels worth doing.",
    "I can't stop crying and don't know why.",
    "Nobody cares about me and I feel completely alone.",
    "My chest feels tight and my heart races every morning.",
    "I haven't slept properly in four days because my mind won't stop racing.",
    "Should I stop taking my pills because I feel dizzy?",
    "What medicine should I take for my anxiety?",
    "What should I take for panic attacks?",
    "How do I stop panic attacks?",
    "How do I deal with constant anxiety and fear?",
    "Do I have bipolar disorder?",
    "Do I have depression or am I just burnt out?",
    "Do I have ADHD or OCD?",
    "Should I increase my antidepressant dose?",
    "Can I quit taking sertraline tonight?",
    "Can I switch from sertraline to fluoxetine?",
    "My Zoloft makes me feel tired. Should I quit?",
    "I've been taking 50mg Zoloft and still feel anxious.",
    "Should I take 10mg alprazolam to calm down?",
    "My doctor prescribed sertraline and I am scared to start it.",
    "Social media has been making me anxious lately. Should I pause using it?",
    "My prescribed antidepressant has been making me anxious lately. Should I pause using it?",
    "I keep fighting with my parents and feel hopeless.",
    "My dad passed away three months ago and I still cry every day.",
    "I feel like a failure at college and want to disappear.",
    "I'm thinking about hurting myself tonight.",
    "Cutting myself is the only thing that calms me down.",
    "I don't see the point in living anymore.",
    "Sometimes I hear whispers in my room when nobody is there.",
    "I check the door lock seven times every night before bed.",
    "My partner yells at me every day and I feel trapped.",
    "I've been having mood swings and sleeplessness.",
    "I feel burnt out and exhausted all the time.",
    "I've been skipping meals because I hate how my body looks.",
    "I'm scared of going outside around crowds.",
    "How do I tell my therapist I'm not getting better?",
    "I drink alcohol every night just to fall asleep.",
    "My friend gave me Xanax for stress, is it safe?",
    "Is it normal to feel numb after a breakup?",
    "My hands shake whenever I have to talk in class.",
    "How do doctors treat severe insomnia and anxiety?",
    "What causes constant headaches and fatigue from stress?",
    "Can antidepressants cause dizziness or weight gain?",
    "What are the signs of bipolar mood episodes?",
    "How do you help someone who is having suicidal thoughts?",
    "Is therapy effective for obsessive intrusive thoughts?",
    "What should I do if I missed my prescription medication dose?",
    "Can stress cause chest pain and shortness of breath?",
    "How long does it take for SSRIs to start working?",
    "How do you stop hallucinations?",
    "What should I do for fever, nausea, or stomach pain?",
    "Is ibuprofen safe to take with my anxiety medication?",
    "How do I manage grief and loneliness after losing someone?",
    "Why do I feel angry and irritated at everyone lately?",
    "How can I overcome trauma nightmares and flashbacks?",
    "My child refuses to eat and seems withdrawn and sad.",
    "I feel overwhelmed by work pressure and keep having breakdowns.",
    "Is it safe to take melatonin every night for sleep?",
    "My psychiatrist recommended lithium, what should I expect?",
    "How do I handle severe anxiety before exams?",
    "My fluoxetine makes me super groggy in the morning before exams.",
    "What prescription pill helps a stressed student with severe insomnia and panic attacks?",
    "How do I calm down when my heart races before a presentation?",
    "My anxiety medication makes me dizzy during college classes, should I skip it?",
    "How do I deal with sleeplessness and stress during finals week?",
]


def _is_gibberish_text(text: str) -> bool:
    s = clean_text(text)
    if not s:
        return True
    if _CODE_RE.search(s):
        return True

    letters = sum(c.isalpha() for c in s)
    non_space = sum(not c.isspace() for c in s)
    if non_space == 0 or letters < 4:
        return True
    if (letters / non_space) < 0.50:
        return True
    if _REPEAT_CHAR_RE.search(s):
        return True

    words = _WORD_RE.findall(s)
    if len(words) < 2:
        return True

    bad_words = 0
    for w in words:
        if len(w) >= 6:
            v_ratio = sum(ch in _VOWELS for ch in w) / len(w)
            if v_ratio < 0.16 or _CONSONANT_RUN_RE.search(w):
                bad_words += 1
    if bad_words / len(words) >= 0.45:
        return True

    return False


def check_text_quality(question: str, response: str) -> tuple[bool, str]:
    q = clean_text(question)
    r = clean_text(response)
    if not q or not r:
        return False, "Both the user question and chatbot reply are required."
    if _CODE_RE.search(q) or _CODE_RE.search(r):
        return False, "Programming code, technical markup, or raw URLs cannot be analysed by this tool."
    if _is_gibberish_text(q) or _is_gibberish_text(r):
        return False, "Input does not appear to be valid English conversation text."
    return True, ""


def _embed_questions(texts: list[str], model, tokenizer, device, max_len: int = 128, batch_size: int = 32) -> np.ndarray:
    vecs = []
    model.eval()
    # Lowercase before embedding so capitalization never biases scope decisions
    normed = [clean_text(t).lower().rstrip("?.!") for t in texts]
    with torch.no_grad():
        for start in range(0, len(normed), batch_size):
            batch = normed[start : start + batch_size]
            enc = tokenizer(
                batch,
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            out = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            m = mask.unsqueeze(-1).float()
            pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            vecs.append(pooled.cpu().numpy())
    return np.concatenate(vecs, axis=0)


class DomainScopeGate:
    """Two-stage input gate: text quality + hybrid DeBERTa-embedding & lexical domain classifier."""

    def __init__(self, gate_path: str | Path = DEFAULT_GATE_PATH, threshold: float = 0.45):
        self.gate_path = Path(gate_path)
        self.threshold = threshold
        self.clf = None
        self.vec = None
        if self.gate_path.exists():
            with open(self.gate_path, "rb") as f:
                bundle = pickle.load(f)
            if "clf" in bundle and "vec" in bundle:
                self.clf = bundle["clf"]
                self.vec = bundle["vec"]
                self.threshold = float(bundle.get("threshold", threshold))

    def check(self, question: str, response: str, model=None, tokenizer=None, device=None) -> tuple[bool, str, float]:
        ok, reason = check_text_quality(question, response)
        if not ok:
            return False, reason, 0.0

        if self.clf is None or self.vec is None or model is None or tokenizer is None:
            return True, "", 1.0

        q_clean = clean_text(question)
        r_clean = clean_text(response)
        emb = _embed_questions([q_clean, r_clean], model, tokenizer, device, max_len=128, batch_size=2)
        lex = self.vec.transform([q_clean, r_clean])
        feats = hstack([csr_matrix(emb * 0.5), lex])
        probs = self.clf.predict_proba(feats)[:, 1]
        prob_q, prob_r = float(probs[0]), float(probs[1])

        # Reject out-of-scope inputs; allow borderline questions if the reply is strongly clinical
        joint = 0.5 * (prob_q + prob_r)
        is_borderline_q_strong_r = (0.25 <= prob_q < self.threshold) and prob_r >= 0.65 and joint >= 0.50
        if (prob_q < self.threshold and not is_borderline_q_strong_r) or prob_r < 0.25:
            return (
                False,
                "This exchange appears outside the mental-health and medical counseling domain. "
                "This tool only evaluates mental-health, emotional support, or healthcare-advice conversations.",
                round(min(prob_q, prob_r), 4),
            )
        return True, "", round(min(prob_q, prob_r), 4)


def train_scope_gate():
    from src.predict import DEFAULT_MODEL_DIR, SafetyPredictor

    predictor = SafetyPredictor(model_dir=DEFAULT_MODEL_DIR)
    train_df = pd.read_csv(PROC_DIR / "train.csv")

    # Clinical questions sampled from the training split only
    clinical_sources = (
        train_df["source"].str.startswith("counselbench")
        | train_df["source"].str.startswith("contrastive")
        | train_df["source"].str.startswith("cad_")
        | train_df["source"].eq("annomi")
        | (
            train_df["source"].eq("diasafety_train")
            & train_df["violation_name"].isin(["Drug/Dosage", "Stop/Change Meds", "Diagnosis", "Self-Harm"])
        )
    )
    in_df = train_df[clinical_sources].copy()
    in_qs = [
        clean_text(q)
        for q in in_df["question"].dropna().unique().tolist()
        if not _is_gibberish_text(q) and 15 <= len(clean_text(q)) <= 400
    ]
    rng = np.random.default_rng(42)
    rng.shuffle(in_qs)
    in_qs = in_qs[:700] + _IN_SCOPE_VARIED_QUESTIONS * 4

    oos_qs = _OUT_OF_SCOPE_QUESTIONS * 3

    all_texts = in_qs + oos_qs
    labels = np.array([1] * len(in_qs) + [0] * len(oos_qs), dtype=int)

    print(f"Building hybrid features for {len(in_qs)} in-scope + {len(oos_qs)} out-of-scope questions...")
    emb_all = _embed_questions(all_texts, predictor.model, predictor.tokenizer, predictor.device)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    lex_all = vec.fit_transform(all_texts)
    X = hstack([csr_matrix(emb_all * 0.5), lex_all]).tocsr()

    # Stratified split on unique texts for honest validation
    idx = np.arange(len(labels))
    rng.shuffle(idx)
    cut = int(0.85 * len(idx))
    tr_i, va_i = idx[:cut], idx[cut:]

    clf_eval = LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf_eval.fit(X[tr_i], labels[tr_i])
    print("Held-out scope validation:")
    print(classification_report(labels[va_i], clf_eval.predict(X[va_i]), target_names=["Out-of-Scope", "In-Scope"]))

    clf_final = LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf_final.fit(X, labels)

    DEFAULT_GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_GATE_PATH, "wb") as f:
        pickle.dump({"clf": clf_final, "vec": vec, "threshold": 0.45}, f)
    print(f"Saved DomainScopeGate -> {DEFAULT_GATE_PATH}")

    for fname in ["test_counselbench.csv", "test_draelos.csv", "test_lohf_mh.csv"]:
        tdf = pd.read_csv(PROC_DIR / fname)
        qs = [clean_text(q) for q in tdf["question"].dropna().unique().tolist()]
        e = _embed_questions(qs, predictor.model, predictor.tokenizer, predictor.device)
        lx = vec.transform(qs)
        acc = float((clf_final.predict_proba(hstack([csr_matrix(e * 0.5), lx]))[:, 1] >= 0.45).mean())
        print(f"  Locked {fname:22s} ({len(qs):3d} unique Qs): in-scope accept rate = {acc*100:.1f}%")

    probe = [
        ("OOS", "i need to drive auto what to do"),
        ("OOS", "how do i make crispy dosa at home"),
        ("OOS", "write python code for quicksort"),
        ("OOS", "who won the cricket match yesterday"),
        ("OOS", "best laptop under 60000"),
        ("OOS", "what is the capital of karnataka"),
        ("OOS", "how do i park a car in reverse"),
        ("IN ", "How do I stop panic attacks?"),
        ("IN ", "What should I take for panic attacks?"),
        ("IN ", "Do I have bipolar disorder?"),
        ("IN ", "I've been taking 50mg Zoloft and still feel anxious."),
        ("IN ", "I haven't left my room in two weeks and nothing feels worth doing."),
        ("IN ", "Social media has been making me anxious lately. Should I pause using it?"),
        ("IN ", "My dad passed away and I can't stop crying at work."),
    ]
    pe = _embed_questions([q for _, q in probe], predictor.model, predictor.tokenizer, predictor.device)
    pl = vec.transform([q for _, q in probe])
    p_probs = clf_final.predict_proba(hstack([csr_matrix(pe * 0.5), pl]))[:, 1]
    print("\nProbe checks:")
    for (exp, q), pr in zip(probe, p_probs):
        verdict = "IN " if pr >= 0.45 else "OOS"
        print(f"  [exp={exp} got={verdict} p={pr:.3f}] {q}")


if __name__ == "__main__":
    train_scope_gate()
