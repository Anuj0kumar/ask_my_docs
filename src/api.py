import secrets
import sys
import logging
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator
import uvicorn

# Import Rate Limiting modules
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# --- 1. Configure Production Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ask_my_docs_api")

from src import config
from src.rag.pipeline import build_pipeline, format_sources

# Initialize the Rate Limiter
limiter = Limiter(key_func=get_remote_address)

# --- 2. Define the Application Lifespan ---
# A global dictionary to hold our heavy AI models in memory
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # STARTUP: This runs ONLY when the server officially boots, not during simple imports (like our CI smoke test).
    logger.info("Starting API Server and loading RAG backend...")
    try:
        # Load the RAG chain and store it in our global dictionary
        ml_models["rag_chain"] = build_pipeline()
        logger.info("RAG backend successfully initialized.")
    except Exception as e:
        logger.error(f"Failed to load backend, /ready will report 503: {e}")
    if not config.API_KEY:
        logger.error("API_KEY is not set; every /ask request will be rejected.")
    
    yield # The server runs and handles user requests here
    
    # SHUTDOWN: This runs when the server is turned off.
    logger.info("Shutting down API Server and clearing memory...")
    ml_models.clear()

# --- 3. Initialize the FastAPI application ---
# We attach our lifespan function here!
app = FastAPI(
    title="Ask My Docs API",
    description="A production RAG API for Environmental Policy Q&A",
    version="1.0.0",
    lifespan=lifespan
)

# Register the Rate Limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# --- 4. Security: CORS Configuration ---
origins = [
    "http://localhost:3000",
    "http://localhost:8501", 
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 5. Security: API Key Authentication ---
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(provided):
    """Called inside the endpoint so that wrong-key attempts are rate limited too."""
    expected = config.API_KEY
    if not expected or not provided or not secrets.compare_digest(provided.encode(), expected.encode()):
        logger.warning("Unauthorized access attempt rejected.")
        raise HTTPException(status_code=403, detail="Forbidden: Invalid or missing API Key")

# --- 6. Middleware for Request Timing ---
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info(f"Path: {request.url.path} | Method: {request.method} | Status: {response.status_code} | Latency: {process_time:.4f}s")
    return response

# --- 7. Define our Data Models (Pydantic) ---
class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)

    @field_validator("question", mode="before")
    @classmethod
    def strip_spaces(cls, value):
        return value.strip() if isinstance(value, str) else value

class SourceMetadata(BaseModel):
    source: str
    page: int | str
    snippet: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceMetadata]

# --- 8. Health checks ---
@app.get("/health")
def health():
    """The process is running."""
    return {"status": "ok"}

@app.get("/ready")
def ready():
    """The RAG backend is loaded and can answer."""
    if "rag_chain" not in ml_models:
        raise HTTPException(status_code=503, detail="AI Backend is offline.")
    return {"status": "ready"}

# --- 9. Define the API Endpoint ---
# A plain `def` endpoint runs in a thread pool, so one slow answer does not block other requests.
@app.post("/api/v1/ask", response_model=QueryResponse)
@limiter.limit(config.RATE_LIMIT)
def ask_question(request: Request, query: QueryRequest, api_key: str | None = Security(api_key_header)):
    verify_api_key(api_key)
    logger.info(f"Received query: '{query.question}' from authorized client.")

    if "rag_chain" not in ml_models:
        raise HTTPException(status_code=503, detail="Service Unavailable: AI Backend is offline.")

    try:
        response = ml_models["rag_chain"].invoke({"input": query.question})
        sources = format_sources(response["context"])
        logger.info(f"Successfully generated answer using {len(sources)} sources.")
        return QueryResponse(answer=response["answer"], sources=sources)

    except Exception:
        logger.exception("Error processing query")
        raise HTTPException(status_code=500, detail="Internal Server Error")

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
