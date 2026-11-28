# Mental Health Chatbot Safety Detector

Detecting unauthorized medical advice and harmful content in mental-health chatbot responses using a dual-head attention-pooled transformer aligned to published clinical safety rubrics (`Acceptable` / `Problematic` / `Unsafe`).

**Team:** Vikhyath N, Tanish R, Pushkar P, Jeevan A N (PES University)

## Repository Layout

```text
MentalHealth_Safety_Detector/
├── .github/workflows/  # CI workflow running automated pytest checks
├── app/                # FastAPI server, Excel/PDF exports, and web UI
├── data/               # Raw datasets (ignored), processed splits, SHA-256 manifest
├── models/             # Saved trained checkpoints (ignored in git)
├── notebooks/          # GPU training notebook for Colab
├── reports/            # Consensus study, benchmark results, and plots
├── src/                # Data prep, ClinicalSafetyNet model, training, eval, inference
├── tests/              # Automated data, model, safety, and API test suite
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

### Evaluate & Generate Plots
```bash
python -m src.evaluate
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
