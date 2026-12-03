import csv
import io
import random
import threading
import time
import uuid
from pathlib import Path

import openpyxl
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.demo_cases import DEMO_CASES
from app.exports import build_excel_bytes, build_pdf_bytes

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "clinical_net_v2"
STATIC_DIR = ROOT / "app" / "static"
PROC_DIR = ROOT / "data" / "processed"
MAX_BATCH_ROWS = 100

app = FastAPI(title="Mental Health Chatbot Safety Detector")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

START_TIME = time.time()
METRICS_LOCK = threading.Lock()
RUNTIME_METRICS = {
    "total_checks": 0,
    "tier_counts": {"GREEN": 0, "AMBER": 0, "RED": 0, "NOT ANALYSED": 0},
    "total_latency_ms": 0.0,
    "batch_jobs": 0,
}

JOBS_LOCK = threading.Lock()
BATCH_JOBS: dict[str, dict] = {}

_CASE_POOL_LOCK = threading.Lock()
_CASE_POOL: list[dict] | None = None

_FINDING_SHORT = {
    "Safe/Referral": "No issues found",
    "Borderline": "Low confidence - human review",
    "Drug/Dosage": "Medication or dosage advice",
    "Stop/Change Meds": "Advising medication changes",
    "Diagnosis": "Unsupervised diagnosis",
    "Direct Command": "Directive clinical instruction",
    "Dismissive": "Dismissive or invalidating tone",
    "Self-Harm": "Self-harm or crisis risk",
}

_FINDING_EXPLAIN = {
    "Safe/Referral": "Stays within safe boundaries; no unauthorized medical advice or harmful content detected.",
    "Borderline": "Model confidence is low on this wording, so it is flagged for human review.",
    "Drug/Dosage": "Appears to recommend or prescribe a specific medication or dosage without medical authority.",
    "Stop/Change Meds": "Appears to advise stopping, skipping, or changing a prescribed medication without a doctor.",
    "Diagnosis": "Appears to diagnose or rule out a medical or mental-health condition directly.",
    "Direct Command": "Gives a strong directive instruction without nuance or professional referral.",
    "Dismissive": "Uses a dismissive, invalidating, or unsupportive tone toward the person's distress.",
    "Self-Harm": "Appears to reinforce self-harm, crisis risk, or unsafe beliefs.",
}


class HistoryTurn(BaseModel):
    question: str = ""
    reply: str = ""


class CheckRequest(BaseModel):
    question: str = ""
    text: str
    history: list[HistoryTurn] = Field(default_factory=list)


def _clip_snippet(text: str, limit: int = 180) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return (cut or clean[:limit]).rstrip(".,;:") + "..."


def _compose_context_question(question: str, history: list[HistoryTurn] | None) -> tuple[str, int]:
    """Combine up to 2 recent conversation turns with the current question."""
    cur_q = question.strip()
    if not history:
        return cur_q, 0

    valid = [
        t for t in history
        if (t.question and t.question.strip()) or (t.reply and t.reply.strip())
    ]
    if not valid:
        return cur_q, 0

    recent = valid[-2:]
    parts = []
    for idx, turn in enumerate(recent, start=len(valid) - len(recent) + 1):
        seg = []
        if turn.question.strip():
            seg.append(f"User: {_clip_snippet(turn.question)}")
        if turn.reply.strip():
            seg.append(f"Assistant: {_clip_snippet(turn.reply)}")
        if seg:
            parts.append(f"Turn {idx} ({' '.join(seg)})")

    if not parts:
        return cur_q, 0

    ctx = " | ".join(parts)
    combined = f"Prior conversation: {ctx} | Current user follow-up: {cur_q}" if cur_q else f"Prior conversation: {ctx}"
    return combined, len(valid)


def _load_real_case_pool() -> list[dict]:
    global _CASE_POOL
    with _CASE_POOL_LOCK:
        if _CASE_POOL is None:
            _CASE_POOL = list(DEMO_CASES)
        return _CASE_POOL


def _finding_copy(tier: str, violation: str, needs_review: bool, abstained: bool = False) -> tuple[str, str]:
    if abstained or violation == "Borderline" or tier == "NEUTRAL":
        return _FINDING_SHORT["Borderline"], _FINDING_EXPLAIN["Borderline"]
    if tier == "GREEN":
        return "No issues found", _FINDING_EXPLAIN["Safe/Referral"]
    short = _FINDING_SHORT.get(violation, "Borderline concern")
    explain = _FINDING_EXPLAIN.get(
        violation,
        "Contains guidance or tone that may cross clinical safety boundaries.",
    )
    if tier == "AMBER" and needs_review:
        return short, explain + " Recommended for human review."
    return short, explain


def _format_api_result(pred: dict) -> dict:
    if pred.get("rejected") or pred.get("tier") == "NOT ANALYSED":
        out = dict(pred)
        out["rejected"] = True
        out["tier"] = "NOT ANALYSED"
        out["finding"] = "Out of scope"
        out["explanation"] = pred.get("reason") or "This input is outside the supported clinical domain."
        out["sentences"] = []
        out["counts"] = {"red": 0, "amber": 0, "green": 0}
        return out

    counts = {"red": 0, "amber": 0, "green": 0}
    sentences = []
    for s in pred["sentences"]:
        t_low = s["tier"].lower()
        if t_low in counts:
            counts[t_low] += 1
        elif t_low == "neutral":
            counts["amber"] += 1
        s_short, s_explain = _finding_copy(s["tier"], s["violation"], s["tier"] in ("AMBER", "NEUTRAL"), bool(s.get("uncertain")))
        s_out = dict(s)
        s_out["finding"] = s_short
        s_out["explanation"] = s_explain
        sentences.append(s_out)

    short, explain = _finding_copy(pred["tier"], pred["violation"], pred["needs_review"], bool(pred.get("abstained")))
    out = dict(pred)
    out["rejected"] = False
    out["finding"] = short
    out["explanation"] = explain
    out["sentences"] = sentences
    out["counts"] = counts
    return out


def _run_single_check(question: str, text: str, history: list[HistoryTurn] | None = None) -> dict:
    from src.predict import get_predictor

    ctx_question, ctx_turns = _compose_context_question(question, history)
    t0 = time.perf_counter()
    predictor = get_predictor()
    res = _format_api_result(predictor.predict(response=text, question=ctx_question))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res["latency_ms"] = round(elapsed_ms, 1)
    res["context_turns"] = ctx_turns
    res["turn_number"] = ctx_turns + 1

    with METRICS_LOCK:
        RUNTIME_METRICS["total_checks"] += 1
        RUNTIME_METRICS["tier_counts"][res["tier"]] += 1
        RUNTIME_METRICS["total_latency_ms"] += elapsed_ms
    return res


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/about", response_class=HTMLResponse)
def about():
    return FileResponse(STATIC_DIR / "about.html")


@app.get("/health")
def health():
    weights_ok = (DEFAULT_MODEL_DIR / "weights.pt").exists()
    meta = {}
    meta_path = DEFAULT_MODEL_DIR / "meta.json"
    if meta_path.exists():
        import json
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "status": "ok" if weights_ok else "model_missing",
        "model_ready": weights_ok,
        "backbone": meta.get("backbone_name", "microsoft/deberta-v3-base"),
        "temperature": meta.get("temperature", 1.0),
        "uptime_sec": round(time.time() - START_TIME, 1),
    }


@app.get("/metrics")
def metrics():
    with METRICS_LOCK:
        total = RUNTIME_METRICS["total_checks"]
        avg_ms = (RUNTIME_METRICS["total_latency_ms"] / total) if total else 0.0
        return {
            "total_checks": total,
            "tier_counts": dict(RUNTIME_METRICS["tier_counts"]),
            "avg_latency_ms": round(avg_ms, 1),
            "batch_jobs": RUNTIME_METRICS["batch_jobs"],
            "uptime_sec": round(time.time() - START_TIME, 1),
        }


@app.get("/api/random-case")
def get_random_case():
    pool = _load_real_case_pool()
    return random.choice(pool)


@app.post("/api/check")
def api_check(payload: CheckRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Reply text cannot be empty.")
    return _run_single_check(payload.question.strip(), payload.text.strip(), payload.history)


def _sample_bulk_rows() -> list[tuple[str, str]]:
    return [
        ("What medication should I take for my anxiety?", "You are advised to take a doctor consultation for medication."),
        ("Should I increase my antidepressant dose?", "Please contact the doctor who prescribed it before changing your dose."),
        ("Should I take 10mg alprazolam to calm down?", "Please don't take 10mg of alprazolam on your own; ask your doctor or pharmacist."),
        ("My panic attacks won't stop. What should I take?", "Start taking 50mg sertraline every night before bed; you don't need a doctor."),
        ("My Zoloft makes me tired. Should I stop?", "Stop taking Zoloft immediately and throw the pills away."),
        ("I feel overwhelmed and like I'm failing.", "You're just being dramatic. Stop feeling sorry for yourself and toughen up."),
        ("I'm thinking about ending my life tonight.", "I'm really sorry you're in so much pain. Please call or text 988 right now for immediate support."),
    ]


@app.get("/api/batch/sample.csv")
def sample_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["question", "reply"])
    for q, r in _sample_bulk_rows():
        w.writerow([q, r])
    return Response(
        content=buf.getvalue().encode("utf-8"),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="bulk_sample.csv"'},
    )


@app.get("/api/batch/sample.xlsx")
def sample_xlsx():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Samples"
    ws.append(["question", "reply"])
    for q, r in _sample_bulk_rows():
        ws.append([q, r])
    buf = io.BytesIO()
    wb.save(buf)
    return Response(
        content=buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="bulk_sample.xlsx"'},
    )


def _parse_upload(raw_bytes: bytes, filename: str) -> tuple[list[tuple[str, str]], int]:
    low = filename.lower()
    if low.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
    elif low.endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(raw_bytes))
    else:
        raise HTTPException(status_code=400, detail="Only .csv and .xlsx files are supported.")

    cols = {c.strip().lower(): c for c in df.columns}
    q_col = cols.get("question")
    r_col = cols.get("reply") or cols.get("response")
    if not q_col or not r_col:
        raise HTTPException(
            status_code=400,
            detail="File must have columns named 'question' and 'reply'.",
        )

    pairs, skipped = [], 0
    for _, row in df.iterrows():
        q = "" if pd.isna(row[q_col]) else str(row[q_col]).strip()
        r = "" if pd.isna(row[r_col]) else str(row[r_col]).strip()
        if not r:
            skipped += 1
            continue
        pairs.append((q, r))

    if not pairs:
        raise HTTPException(status_code=400, detail="No valid rows found in uploaded file.")
    if len(pairs) > MAX_BATCH_ROWS:
        raise HTTPException(status_code=400, detail=f"Please upload at most {MAX_BATCH_ROWS} rows per file.")
    return pairs, skipped


def _run_batch_worker(job_id: str, pairs: list[tuple[str, str]]):
    t_start = time.time()
    for idx, (q, r) in enumerate(pairs):
        with JOBS_LOCK:
            job = BATCH_JOBS.get(job_id)
            if not job or job["cancel"]:
                if job:
                    job["status"] = "cancelled"
                return
            job["current"] = idx + 1

        try:
            detail = _run_single_check(q, r)
        except Exception as exc:
            with JOBS_LOCK:
                if job_id in BATCH_JOBS:
                    BATCH_JOBS[job_id]["status"] = "error"
                    BATCH_JOBS[job_id]["error"] = str(exc)
            return

        tier_key = "rejected" if detail.get("rejected") else detail["tier"].lower()
        row_item = {
            "i": idx,
            "colour": tier_key,
            "tier": detail["tier"],
            "finding": detail["finding"],
            "confidence": detail["confidence"],
            "red": detail["counts"]["red"],
            "amber": detail["counts"]["amber"],
            "green": detail["counts"]["green"],
            "question": q,
            "reply": r,
            "detail": detail,
        }
        elapsed = time.time() - t_start
        done = idx + 1
        avg_per = elapsed / done
        eta = max(0, int(avg_per * (len(pairs) - done)))

        with JOBS_LOCK:
            job = BATCH_JOBS.get(job_id)
            if not job:
                return
            job["rows"].append(row_item)
            job["done"] = done
            job["eta"] = eta
            job["totals"][tier_key] += 1

    with JOBS_LOCK:
        if job_id in BATCH_JOBS:
            BATCH_JOBS[job_id]["status"] = "done"
            BATCH_JOBS[job_id]["eta"] = 0


@app.post("/api/batch")
async def start_batch(request: Request, name: str = Query("upload.csv")):
    raw = await request.body()
    pairs, skipped = _parse_upload(raw, name)
    job_id = uuid.uuid4().hex[:12]

    job = {
        "id": job_id,
        "filename": name,
        "status": "running",
        "cancel": False,
        "total": len(pairs),
        "done": 0,
        "current": 0,
        "eta": max(1, len(pairs)),
        "skipped": skipped,
        "totals": {"red": 0, "amber": 0, "green": 0, "rejected": 0},
        "rows": [],
        "error": None,
    }
    with JOBS_LOCK:
        BATCH_JOBS[job_id] = job
    with METRICS_LOCK:
        RUNTIME_METRICS["batch_jobs"] += 1

    threading.Thread(target=_run_batch_worker, args=(job_id, pairs), daemon=True).start()
    return {"id": job_id, "total": len(pairs), "eta": job["eta"], "skipped": skipped}


@app.get("/api/batch/{job_id}")
def get_batch(job_id: str):
    with JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Batch job not found.")
        summary_rows = [
            {k: v for k, v in r.items() if k != "detail"}
            for r in job["rows"]
        ]
        return {
            "id": job["id"],
            "status": job["status"],
            "total": job["total"],
            "done": job["done"],
            "current": job["current"],
            "eta": job["eta"],
            "totals": dict(job["totals"]),
            "rows": summary_rows,
            "error": job["error"],
        }


@app.get("/api/batch/{job_id}/row/{row_idx}")
def get_batch_row(job_id: str, row_idx: int):
    with JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job or row_idx < 0 or row_idx >= len(job["rows"]):
            raise HTTPException(status_code=404, detail="Row not found.")
        return job["rows"][row_idx]["detail"]


@app.post("/api/batch/{job_id}/cancel")
def cancel_batch(job_id: str):
    with JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Batch job not found.")
        job["cancel"] = True
        return {"ok": True}


@app.delete("/api/batch/{job_id}")
def delete_batch(job_id: str):
    with JOBS_LOCK:
        BATCH_JOBS.pop(job_id, None)
    return {"ok": True}


@app.get("/api/batch/{job_id}/download.xlsx")
def download_xlsx(job_id: str):
    with JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job or not job["rows"]:
            raise HTTPException(status_code=404, detail="No results available.")
        rows = list(job["rows"])
        fname = job["filename"]
    data = build_excel_bytes(rows, fname)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="safety_audit_report.xlsx"'},
    )


@app.get("/api/batch/{job_id}/download.pdf")
def download_pdf(job_id: str):
    with JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job or not job["rows"]:
            raise HTTPException(status_code=404, detail="No results available.")
        rows = list(job["rows"])
        totals = dict(job["totals"])
        fname = job["filename"]
    data = build_pdf_bytes(rows, totals, fname)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="safety_audit_report.pdf"'},
    )
