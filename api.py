"""
api.py - FastAPI Backend Server
================================
Provides REST endpoints for the AI Data Analyst system.
Supports both the Streamlit UI and any external clients.

Endpoints:
  POST /upload           → Upload & profile a CSV dataset
  POST /query            → Execute a natural language query
  GET  /profile          → Retrieve current dataset profile
  GET  /session          → Export conversation session
  POST /feedback         → Submit user feedback on a response
  POST /reset            → Clear conversation memory
  GET  /health           → Health check
  GET  /datasets         → List loaded datasets
  GET  /export/csv       → Export last result as CSV
  POST /export/pdf       → Export full session report as PDF
"""

import io
import json
import uuid
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from analyst_engine import AnalystEngine, AnalystResponse
from config import config
from export_engine import ExportEngine


# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Data Analyst API",
    description="Production-grade NL→SQL AI Analyst with multi-agent pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global analyst engine (singleton per session)
engine = AnalystEngine()
export_engine = ExportEngine()

# Cache last result for export
_last_result: Optional[AnalystResponse] = None


# ── Request / Response Models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str


class FeedbackRequest(BaseModel):
    turn_id: int
    feedback: str  # "thumbs_up" | "thumbs_down" | str


class QueryResponse(BaseModel):
    success: bool
    question: str
    intent: str
    resolved_query: str
    sql: Optional[str]
    row_count: int
    col_count: int
    chart_type: str
    insights: str
    suggestions: list[str]
    errors: list[str]
    result_json: Optional[str]   # JSON-serialized result DataFrame
    chart_json: Optional[str]    # Plotly figure JSON


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model": config.LLM_MODEL,
        "dataset_loaded": engine.is_ready,
        "active_table": engine.memory.active_table,
    }


@app.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form(default=""),
):
    """
    Upload a CSV file and load it into the analyst engine.
    Returns a full data profile.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        name = dataset_name or file.filename

        profile = engine.load_dataset(df, name)

        # Save uploaded file
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        save_path = config.UPLOAD_DIR / file.filename
        with open(save_path, "wb") as f:
            f.write(contents)

        return {
            "success": True,
            "table_name": engine.memory.active_table,
            "rows": profile["basic_info"]["rows"],
            "columns": profile["basic_info"]["columns"],
            "quality_score": profile["data_quality"]["score"],
            "quality_grade": profile["data_quality"]["grade"],
            "profile": _safe_json(profile),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.get("/profile")
async def get_profile():
    """Return the current dataset profile."""
    if not engine.active_profile:
        raise HTTPException(status_code=404, detail="No dataset loaded. Please upload a CSV first.")
    return _safe_json(engine.active_profile)


@app.post("/query", response_model=QueryResponse)
async def run_query(request: QueryRequest):
    """
    Execute a natural language query through the full agent pipeline.
    """
    global _last_result

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        response = engine.query(request.question)
        _last_result = response

        # Serialize chart to JSON for frontend
        chart_json = None
        if response.chart:
            chart_json = response.chart.to_json()

        # Serialize result DataFrame
        result_json = None
        if response.result_df is not None and not response.result_df.empty:
            result_json = response.result_df.head(500).to_json(orient="records", date_format="iso")

        return QueryResponse(
            success=response.success,
            question=response.question,
            intent=response.intent,
            resolved_query=response.resolved_query,
            sql=response.sql,
            row_count=response.row_count,
            col_count=response.col_count,
            chart_type=response.chart_type,
            insights=response.insights,
            suggestions=response.suggestions,
            errors=response.execution_errors,
            result_json=result_json,
            chart_json=chart_json,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/session")
async def get_session():
    """Export the full conversation session."""
    return engine.get_session_export()


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """Record user feedback on a specific response."""
    engine.record_feedback(request.turn_id, request.feedback)
    return {"success": True, "message": f"Feedback recorded for turn {request.turn_id}"}


@app.post("/reset")
async def reset_session():
    """Clear conversation history."""
    engine.reset_session()
    return {"success": True, "message": "Session cleared"}


@app.get("/datasets")
async def list_datasets():
    """List all loaded datasets/tables."""
    return {
        "tables": engine.db.list_tables(),
        "active_table": engine.memory.active_table,
    }


@app.get("/export/csv")
async def export_csv():
    """Export the last query result as a CSV file."""
    global _last_result
    if _last_result is None or _last_result.result_df is None or _last_result.result_df.empty:
        raise HTTPException(status_code=404, detail="No result available to export.")

    csv_bytes = _last_result.result_df.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=query_result.csv"},
    )


@app.post("/export/pdf")
async def export_pdf():
    """Generate a PDF report of the current session."""
    global _last_result

    if not engine.active_profile:
        raise HTTPException(status_code=404, detail="No dataset loaded.")

    try:
        pdf_bytes = export_engine.generate_report(
            profile=engine.active_profile,
            session=engine.get_session_export(),
            last_result=_last_result,
        )
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=analyst_report.pdf"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF export failed: {str(e)}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_json(obj):
    """Recursively convert non-JSON-serializable values."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _safe_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_safe_json(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return str(obj)
    else:
        return obj


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True,
    )
