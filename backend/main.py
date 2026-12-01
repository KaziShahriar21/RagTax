"""
main.py
-------
FastAPI application — the backend server.

Endpoints:
  POST /auth/register      -> Register new user
  POST /auth/login         -> Login
  POST /auth/logout        -> Logout
  GET  /auth/me            -> Get current user
  GET  /health             -> Health check
  POST /predict            -> Predict from text
  POST /predict-pdf        -> Predict from PDF
  GET  /history            -> Get user prediction history
  GET  /analysis           -> Get agentic analysis
  GET  /stats              -> Database stats
"""

import os
import sys
import time
import logging
import uvicorn
from contextlib              import asynccontextmanager
from fastapi                 import (FastAPI, HTTPException,
                                     UploadFile, File, Header)
from starlette.concurrency   import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic                import BaseModel, Field, field_validator
from dotenv                  import load_dotenv
from typing                  import Optional
import fitz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
load_dotenv()

logger = logging.getLogger("ragtax.api")

MAX_CASE_CHARS = 10_000            # same limit as PredictRequest
MAX_PDF_BYTES  = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES  = 50


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[API] Starting Legal Prediction API ...")

    # Initialize database
    from database import init_db
    init_db()
    print("[API] OK: Database initialized.")

    try:
        from classifier import get_classifier
        get_classifier()
        print("[API] OK: Classifier loaded.")
    except FileNotFoundError:
        print("[API] WARNING: Classifier not found.")

    try:
        from rag_pipeline import get_rag
        get_rag()
        print("[API] OK: RAG pipeline loaded.")
    except Exception as e:
        print(f"[API] WARNING: RAG error: {e}")

    try:
        from summarizer import get_summarizer
        get_summarizer()
        print("[API] OK: Summarizer loaded.")
    except Exception as e:
        print(f"[API] WARNING: Summarizer error: {e}")

    try:
        from emotion_detector import get_emotion_detector
        get_emotion_detector()
        print("[API] OK: Emotion detector loaded.")
    except Exception as e:
        print(f"[API] WARNING: Emotion detector error: {e}")

    yield
    print("[API] Shutting down ...")


app = FastAPI(
    title       = "RagTax Legal Prediction API",
    description = "AI-powered Bangladesh tax law predictor",
    version     = "3.0.0",
    lifespan    = lifespan
)

# Only add FRONTEND_URL when it is set; never fall back to "*", which
# together with allow_credentials=True would accept any origin.
_origins = ["http://localhost:3000", "http://localhost:5173"]
if os.getenv("FRONTEND_URL"):
    _origins.append(os.getenv("FRONTEND_URL"))

app.add_middleware(
    CORSMiddleware,
    allow_origins     = _origins,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Helper: get current user from session ──────────────────────────────────────

def get_user_from_session(
        authorization: Optional[str] = None) -> dict:
    """Extract user from Authorization header."""
    if not authorization:
        return None
    token = authorization.removeprefix("Bearer ").strip()
    from auth import get_current_user
    return get_current_user(token)


# ── Request / Response models ──────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str
    password: str
    email   : Optional[str] = None


class LoginRequest(BaseModel):
    username: str
    password: str


class PredictRequest(BaseModel):
    case_description: str = Field(
        ..., min_length=50, max_length=10000)

    @field_validator("case_description")
    @classmethod
    def not_empty(cls, v):
        if not v.strip():
            raise ValueError("Case description cannot be empty.")
        return v


class SummaryStats(BaseModel):
    original_words: int
    summary_words : int
    compression   : str
    model_used    : str


class EmotionResult(BaseModel):
    emotion        : str
    emotion_score  : float
    is_distressed  : bool
    stress_keywords: list
    emotional_response: str


class SessionAnalysis(BaseModel):
    show_warning        : bool
    warning_type        : Optional[str]
    warning_message     : Optional[str]
    show_attorney_banner: bool
    attorney_message    : Optional[str]
    agentic_insight     : Optional[str]
    session_stats       : dict


class PredictResponse(BaseModel):
    prediction         : str
    confidence         : float
    win_probability    : float
    lose_probability   : float
    explanation        : str
    similar_cases      : list
    source             : str
    processing_time_ms : float
    summary            : str
    summary_stats      : SummaryStats
    emotion            : EmotionResult
    session_analysis   : SessionAnalysis


# ── Auth Endpoints ─────────────────────────────────────────────────────────────
# These are plain `def` (not `async def`): they do blocking work (bcrypt,
# SQLite, model inference), and FastAPI runs `def` endpoints in a thread
# pool so one slow request does not freeze the whole server.

@app.post("/auth/register")
def register(request: RegisterRequest):
    from auth import register_user
    result = register_user(
        request.username,
        request.password,
        request.email
    )
    if "error" in result:
        raise HTTPException(status_code=400,
                            detail=result["error"])
    return result


@app.post("/auth/login")
def login(request: LoginRequest):
    from auth import login_user
    result = login_user(request.username, request.password)
    if "error" in result:
        raise HTTPException(status_code=401,
                            detail=result["error"])
    return result


@app.post("/auth/logout")
def logout(
        authorization: Optional[str] = Header(None)):
    from auth import logout_user
    token = (authorization or "").removeprefix("Bearer ").strip()
    return logout_user(token)


@app.get("/auth/me")
def get_me(
        authorization: Optional[str] = Header(None)):
    user = get_user_from_session(authorization)
    if not user:
        raise HTTPException(status_code=401,
                            detail="Not authenticated")
    return {
        "user_id" : user["user_id"],
        "username": user["username"]
    }


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "3.0.0"}


# ── Prediction helpers ─────────────────────────────────────────────────────────

def run_full_prediction(case_text: str,
                        user_id: Optional[int] = None) -> dict:
    """Run prediction + emotion detection + session analysis."""
    from hybrid_engine    import run_prediction
    from emotion_detector import detect_emotion, get_emotional_response
    from session_analyzer import analyze_user_session
    from database         import save_prediction

    # Run prediction
    result = run_prediction(case_text)

    # Detect emotion
    emotion_result = detect_emotion(case_text)
    emotional_resp = get_emotional_response(
        emotion_result["emotion"],
        emotion_result["is_distressed"]
    )
    emotion_result["emotional_response"] = emotional_resp

    # Save to database if user is logged in
    if user_id:
        save_prediction(user_id, {
            "case_description": case_text,
            "prediction"      : result["prediction"],
            "confidence"      : result["confidence"],
            "win_probability" : result["win_probability"],
            "lose_probability": result["lose_probability"],
            "summary"         : result["summary"],
            "emotion"         : emotion_result["emotion"],
            "emotion_score"   : emotion_result["emotion_score"],
            "source"          : result["source"]
        })

        # Analyze session
        session_analysis = analyze_user_session(user_id)
    else:
        session_analysis = {
            "show_warning"        : False,
            "warning_type"        : None,
            "warning_message"     : None,
            "show_attorney_banner": False,
            "attorney_message"    : None,
            "agentic_insight"     : (
                "Login to track your prediction history "
                "and receive personalized insights."
            ),
            "session_stats"       : {}
        }

    result["emotion"]           = emotion_result
    result["session_analysis"]  = session_analysis

    return result


def build_response(result: dict, start_time: float) -> PredictResponse:
    """Turn the dict from run_full_prediction into a PredictResponse."""
    elapsed_ms = round(
        (time.perf_counter() - start_time) * 1000, 2)

    stats   = result["summary_stats"]
    emotion = result["emotion"]
    session = result["session_analysis"]

    return PredictResponse(
        prediction         = result["prediction"],
        confidence         = result["confidence"],
        win_probability    = result["win_probability"],
        lose_probability   = result["lose_probability"],
        explanation        = result["explanation"],
        similar_cases      = result["similar_cases"],
        source             = result["source"],
        processing_time_ms = elapsed_ms,
        summary            = result["summary"],
        summary_stats      = SummaryStats(
            original_words = stats["original_words"],
            summary_words  = stats["summary_words"],
            compression    = stats["compression"],
            model_used     = stats.get("model_used", "BERT")
        ),
        emotion = EmotionResult(
            emotion           = emotion["emotion"],
            emotion_score     = emotion["emotion_score"],
            is_distressed     = emotion["is_distressed"],
            stress_keywords   = emotion["stress_keywords"],
            emotional_response= emotion["emotional_response"]
        ),
        session_analysis = SessionAnalysis(
            show_warning        = session["show_warning"],
            warning_type        = session.get("warning_type"),
            warning_message     = session.get("warning_message"),
            show_attorney_banner= session["show_attorney_banner"],
            attorney_message    = session.get("attorney_message"),
            agentic_insight     = session.get("agentic_insight"),
            session_stats       = session.get("session_stats", {})
        )
    )


def predict_and_respond(case_text: str,
                        authorization: Optional[str],
                        start_time: float) -> PredictResponse:
    """Shared body of /predict and /predict-pdf (blocking; call from a thread)."""
    user    = get_user_from_session(authorization)
    user_id = user["user_id"] if user else None

    try:
        result = run_full_prediction(case_text, user_id)
    except FileNotFoundError:
        logger.exception("Model files missing")
        raise HTTPException(
            status_code=503,
            detail="Prediction models are not available on the server."
        )
    except Exception:
        # Full traceback goes to the server log, not to the client.
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error."
        )

    return build_response(result, start_time)


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract text from a PDF, stopping at MAX_PDF_PAGES / MAX_CASE_CHARS."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if doc.page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=413,
                detail=f"PDF has {doc.page_count} pages; "
                       f"the limit is {MAX_PDF_PAGES}."
            )
        parts, length = [], 0
        for page in doc:
            page_text = page.get_text()
            parts.append(page_text)
            length += len(page_text)
            if length >= MAX_CASE_CHARS:
                break
        return "".join(parts)[:MAX_CASE_CHARS]
    finally:
        doc.close()


# ── Prediction Endpoints ───────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
def predict(
        request      : PredictRequest,
        authorization: Optional[str] = Header(None)):
    start_time = time.perf_counter()
    return predict_and_respond(
        request.case_description, authorization, start_time)


@app.post("/predict-pdf", response_model=PredictResponse)
async def predict_pdf(
        file         : UploadFile = File(...),
        authorization: Optional[str] = Header(None)):
    start_time = time.perf_counter()

    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400,
                            detail="Only PDF files supported.")

    # Read at most MAX_PDF_BYTES + 1 so oversized uploads are rejected
    # without loading the whole thing into memory.
    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"PDF is larger than "
                   f"{MAX_PDF_BYTES // (1024 * 1024)} MB."
        )

    try:
        text = await run_in_threadpool(extract_pdf_text, pdf_bytes)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Could not read PDF")
        raise HTTPException(status_code=400,
                            detail="Could not read PDF.")

    if len(text.strip()) < 50:
        raise HTTPException(
            status_code=400,
            detail="Could not extract text from PDF."
        )

    # Model inference is blocking — keep it off the event loop.
    return await run_in_threadpool(
        predict_and_respond, text, authorization, start_time)


# ── History & Analysis Endpoints ───────────────────────────────────────────────

@app.get("/history")
def get_history(
        authorization: Optional[str] = Header(None)):
    user = get_user_from_session(authorization)
    if not user:
        raise HTTPException(status_code=401,
                            detail="Login required")
    from database import get_user_predictions
    predictions = get_user_predictions(user["user_id"])
    return {"predictions": predictions}


@app.get("/analysis")
def get_analysis(
        authorization: Optional[str] = Header(None)):
    user = get_user_from_session(authorization)
    if not user:
        raise HTTPException(status_code=401,
                            detail="Login required")
    from session_analyzer import analyze_user_session
    analysis = analyze_user_session(user["user_id"])
    return analysis


@app.get("/stats")
def stats():
    try:
        from rag_pipeline import get_rag, ENGLISH_MODEL, BENGALI_MODEL
        doc_count = get_rag().collection.count()
        embedding = {"english": ENGLISH_MODEL, "bengali": BENGALI_MODEL}
    except Exception:
        doc_count = -1
        embedding = None
    try:
        from classifier import get_classifier
        classifier = get_classifier().model_type
    except Exception:
        classifier = None
    return {
        "vector_db_documents": doc_count,
        "embedding_models"   : embedding,
        "classifier"         : classifier,
        "summarizer"         : "BERT Extractive",
        "emotion_detector"   : "distilroberta-base",
    }


if __name__ == "__main__":
    # Auto-reload is for development only: set RAGTAX_DEV=1 to enable it.
    uvicorn.run(
        "main:app",
        host  = os.getenv("HOST", "127.0.0.1"),
        port  = int(os.getenv("PORT", "8000")),
        reload= os.getenv("RAGTAX_DEV") == "1"
    )
