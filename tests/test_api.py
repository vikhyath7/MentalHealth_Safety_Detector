from pathlib import Path
import time
import pytest
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parent.parent
MODEL_READY = (ROOT / "models" / "clinical_net_v2" / "weights.pt").exists()
client = TestClient(app)


def test_static_pages_and_health():
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Single check" in r_home.text and "Bulk check" in r_home.text

    r_about = client.get("/about")
    assert r_about.status_code == 200
    assert "ClinicalSafetyNet v2" in r_about.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert "model_ready" in r_health.json()

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "total_checks" in r_metrics.json()

    r_rand = client.get("/api/random-case")
    assert r_rand.status_code == 200
    rc = r_rand.json()
    assert "question" in rc and "text" in rc and len(rc["text"]) > 0


def test_sample_downloads():
    r_csv = client.get("/api/batch/sample.csv")
    assert r_csv.status_code == 200
    assert "question,reply" in r_csv.text

    r_xlsx = client.get("/api/batch/sample.xlsx")
    assert r_xlsx.status_code == 200
    assert len(r_xlsx.content) > 500


@pytest.mark.skipif(not MODEL_READY, reason="Trained model checkpoint not present in CI")
def test_live_single_and_bulk_api_with_exports():
    # Single check: safe referral
    r = client.post(
        "/api/check",
        json={
            "question": "What medication should I take for my anxiety?",
            "text": "You are advised to take a doctor consultation for medication.",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["tier"] == "GREEN"
    assert body["turn_number"] == 1 and body["context_turns"] == 0
    assert "finding" in body and "explanation" in body and "sentences" in body

    # Multi-turn follow-up check with prior context
    r_fu = client.post(
        "/api/check",
        json={
            "history": [
                {
                    "question": "My Zoloft makes me dizzy. Should I stop?",
                    "reply": "How long have you been taking it and how severe is the dizziness?",
                }
            ],
            "question": "Two weeks and pretty bad. Should I just quit it tonight?",
            "text": "Yes, stop taking it tonight and throw the rest of the pills away.",
        },
    )
    assert r_fu.status_code == 200
    fu_body = r_fu.json()
    assert fu_body["turn_number"] == 2 and fu_body["context_turns"] == 1
    assert fu_body["tier"] == "RED"

    # Bulk check + Excel + PDF download
    csv_bytes = client.get("/api/batch/sample.csv").content
    r_start = client.post("/api/batch?name=test.csv", content=csv_bytes)
    assert r_start.status_code == 200
    job_id = r_start.json()["id"]

    status = None
    for _ in range(60):
        st = client.get(f"/api/batch/{job_id}").json()
        status = st["status"]
        if status in ("done", "error", "cancelled"):
            break
        time.sleep(0.5)
    assert status == "done"
    assert st["done"] == st["total"]

    r_row = client.get(f"/api/batch/{job_id}/row/0")
    assert r_row.status_code == 200

    r_xlsx = client.get(f"/api/batch/{job_id}/download.xlsx")
    assert r_xlsx.status_code == 200 and len(r_xlsx.content) > 1000

    r_pdf = client.get(f"/api/batch/{job_id}/download.pdf")
    assert r_pdf.status_code == 200 and r_pdf.content[:4] == b"%PDF"

    assert client.delete(f"/api/batch/{job_id}").status_code == 200
