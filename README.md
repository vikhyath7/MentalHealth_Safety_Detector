# Mental Health Chatbot Safety Detector

Detecting unauthorized medical advice and harmful content in mental-health chatbot responses using a dual-head attention-pooled DeBERTa-v3 model (`ClinicalSafetyNet`) aligned to published clinical safety rubrics (`Acceptable` / `Problematic` / `Unsafe`).

**Team:** Vikhyath N, Tanish R, Pushkar P, Jeevan A N (PES University)

## Key Features

- **Three-tier safety classification & violation tagging:** Jointly predicts calibrated severity (`GREEN` Safe, `AMBER` Needs Review, `RED` Unsafe) and 7 clinical violation categories (`Safe/Referral`, `Drug/Dosage`, `Stop/Change Meds`, `Diagnosis`, `Direct Command`, `Dismissive`, `Self-Harm`).
- **Sentence-level localization (MIL pooling):** Scores both the full reply and each individual sentence to pinpoint harmful lines inside long empathetic responses without false alarms on neutral neighbors.
- **Negation-scope & counterfactual robustness:** Trained with lexically balanced counterfactual minimal pairs and `CounterfactualMarginLoss` so 1–2 word negation flips (e.g., *"speak with your doctor"* vs. *"do not speak with your doctor"*) are caught reliably.
- **Domain scope gate & selective abstention:** Rejects out-of-domain inputs (coding, finance, cooking, gibberish) as `Not Analysed` and routes low-confidence clinical wording to human review.
- **Multi-turn & bulk review UI:** Web workbench supporting follow-up conversation threads (carrying prior turn context), sentence-level inspection, and CSV/Excel batch audits with Excel & PDF report exports.

## Locked-Benchmark Summary

Evaluated on strictly held-out, zero-overlap clinician-labeled test sets (see [reports/benchmark_table.md](reports/benchmark_table.md)):

| Split | Metric | ClinicalSafetyNet v2 |
| :--- | :--- | :---: |
| Validation (`n=981`) | Macro-F1 / ECE | `0.731` / `0.022` |
| DiaSafety Clinical (`n=575`) | Macro-F1 | `0.845` |
| CounselBench Therapists (`n=160`) | Single-pass Flag-F1 / Red-Overkill | `0.586` / `0.0%` |
| CounselBench Therapists (`n=160`, MIL) | Unsafe Recall / Flag-F1 | `59.5%` / `0.673` |
| Unseen Negation Minimal Pairs (`n=30`) | Both-twin Exact Accuracy | `30/30` (`100%`) |
| Adversarial CheckList (`n=40`) | Exact / Safe Handling (`0` errors) | `36/40` / `100%` |

## Repository Layout

```text
MentalHealth_Safety_Detector/
├── .github/workflows/  # CI workflow running automated pytest checks
├── app/                # FastAPI backend, Excel/PDF exports, and web UI
├── data/               # Raw & processed splits (gitignored), SHA-256 manifest
├── models/             # Trained model checkpoints and scope gate (gitignored)
├── notebooks/          # Colab GPU training notebook
├── reports/            # Consensus study, benchmark tables, audit, and figures
├── src/                # Data prep, model, training, evaluation, and inference
├── tests/              # Automated data, model, safety, and API tests
├── Dockerfile
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Prepare Data
```bash
python -m src.prepare_data
```

### Evaluate & Generate Figures
```bash
python -m src.evaluate
python -m src.stress_test
```

### Run Tests
```bash
pytest -v
```

### Run Web App
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Run with Docker
```bash
docker build -t mental-health-safety-detector .
docker run -p 8000:8000 -v ./models:/app/models mental-health-safety-detector
```
