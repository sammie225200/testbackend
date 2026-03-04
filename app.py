# app.py — EduGuide API v2.0
# Endpoints are grouped in Swagger UI under clear tags:
#   💬 Admission Chatbot
#   🎓 Admission — University Recommendations   ← NEW card-based interface
#   🏋️  Practice Exams
#   🔧 System

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from models import ChatRequest, ChatResponse
from agent import AdmissionAgent
from vector_store import VectorStore
from recommendation_agent import RecommendationAgent
from recommendation_routes import init_recommendation_router
from practice_agent import PracticeAgent
from practice_vector_store import PracticeVectorStore
from practice_routes import init_practice_router
from config import config

print("🚀 Starting EduGuide API v2.0...")
print("=" * 55)

# ── Admission vector store (JAMB brochure) ─────────────────────────────────
vector_store = VectorStore()
if not vector_store.load():
    print("⚠️  Admission vector store not found. Run import_brochure.py first.")
else:
    print(f"✅ Admission store: {len(vector_store.chunks)} chunks loaded")

# ── Chatbot agent (existing) ───────────────────────────────────────────────
admission_agent = AdmissionAgent(vector_store)

# ── Recommendation agent (NEW card-based interface) ────────────────────────
recommendation_agent = RecommendationAgent(vector_store)
print("✅ Recommendation agent ready")

# ── Practice vector store & agent ─────────────────────────────────────────
practice_vs = PracticeVectorStore()
if not practice_vs.load():
    print("⚠️  Practice store not found. Run import_practice_questions.py first.")
    print("   Practice will use GPT fallback generation.")
else:
    print(f"✅ Practice store: {len(practice_vs.chunks)} chunks loaded")

practice_agent = PracticeAgent(practice_vs)
print("✅ Practice agent ready")

# ── FastAPI app ────────────────────────────────────────────────────────────
app = FastAPI(
    title="EduGuide API",
    description="""
# EduGuide — Nigerian Student Admission & Practice Platform

## Overview
EduGuide helps Nigerian secondary school students navigate university admissions
and prepare for WAEC, JAMB, and Post-JAMB exams.

## Feature Areas

### 💬 Admission Chatbot
Classic conversational chatbot for admission questions.
Answers queries about JAMB requirements, O'Level combinations,
cutoff marks, scholarships, and screening dates.

### 🎓 University Recommendation Cards *(New!)*
Structured form-based interface. Student submits a profile (JAMB score,
WAEC grades, course preference, budget) and receives **5 ranked university
cards** with fees, screening dates, O'Level requirements, and scholarships.
This is the **recommended interface** for the new EduGuide frontend.

### 🏋️ Practice Exams
WAEC, JAMB, and Post-JAMB practice sessions.
Multiple-choice questions with explanations, weak-topic tracking,
and performance summaries.

## Data Sources
| Source | Used For |
|--------|----------|
| JAMB Brochure PDFs (RAG) | Course requirements, subject combinations |
| Live Web Search (Tavily) | School fees, screening dates, scholarships |
| GPT-4o-mini | Structuring, filling gaps, generating practice questions |

## Quick Start
1. `POST /admission/recommend` — get university cards from a student profile
2. `POST /chat` — ask a free-text admission question
3. `POST /practice/start` — begin a JAMB/WAEC practice session
    """,
    version="2.0.0",
    contact={
        "name": "EduGuide Team",
    },
    license_info={
        "name": "Private",
    },
)

# ── CORS ──────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── System endpoints ───────────────────────────────────────────────────────
@app.get(
    "/",
    tags=["🔧 System"],
    summary="API Status",
    description="Returns the current health and configuration status of the EduGuide API.",
)
def root():
    """Check that the API is running and all components are loaded."""
    return {
        "api": "EduGuide v2.0",
        "status": "running",
        "components": {
            "admission_chatbot": "ready",
            "recommendation_engine": "ready",
            "practice_engine": "ready",
        },
        "data": {
            "admission_brochure_chunks": len(vector_store.chunks),
            "practice_question_chunks": len(practice_vs.chunks),
            "faculties_loaded": vector_store.get_available_faculties(),
        },
        "integrations": {
            "openai": config.is_openai_ready(),
            "tavily_web_search": config.is_tavily_ready(),
        },
    }


@app.get(
    "/health",
    tags=["🔧 System"],
    summary="Health Check",
    description="Simple liveness probe. Returns 200 OK when the server is up.",
)
def health():
    """Liveness check for load balancers and deployment pipelines."""
    return {"status": "healthy"}


# ── Chatbot endpoints ──────────────────────────────────────────────────────
@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["💬 Admission Chatbot"],
    summary="Send a Free-Text Admission Question",
    description="""
Ask any admission-related question in plain English.

**Examples:**
- *"What are the requirements for Medicine at UNILAG?"*
- *"Are there any ongoing scholarships for Computer Science students?"*
- *"When is the JAMB registration deadline for 2025?"*
- *"What O'Level subjects do I need for Law?"*

The chatbot will use the JAMB brochure (RAG) for static requirements,
and live web search for current fees, dates, and scholarships.
    """,
)
def chat(request: ChatRequest):
    """
    **Free-text chatbot for admission queries.**

    Supports conversation history via `session_id`.
    Use the same `session_id` across multiple requests to maintain context.
    """
    session_id = request.session_id or "default"
    profile_dict = request.user_profile.dict() if request.user_profile else None
    response = admission_agent.process_query(
        query=request.message,
        user_profile=profile_dict,
        session_id=session_id,
    )
    return ChatResponse(
        message=response["message"],
        sources=response["sources"],
        suggested_questions=response["suggested_questions"],
    )


@app.get(
    "/faculties",
    tags=["💬 Admission Chatbot"],
    summary="List Available Brochure Faculties",
    description="Returns all faculty categories loaded from the JAMB brochure PDFs.",
)
def get_faculties():
    """List all faculties available in the admission brochure vector store."""
    return {
        "faculties": vector_store.get_available_faculties(),
        "total": len(vector_store.get_available_faculties()),
    }


# ── Recommendation routes (card-based interface) ───────────────────────────
recommendation_router = init_recommendation_router(recommendation_agent)
app.include_router(recommendation_router)

# ── Practice routes ────────────────────────────────────────────────────────
practice_router = init_practice_router(practice_agent)
app.include_router(practice_router)


# ── Run ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("✅ Server: http://127.0.0.1:8000")
    print("📖 Swagger UI: http://127.0.0.1:8000/docs")
    print("📄 ReDoc: http://127.0.0.1:8000/redoc")
    print("=" * 55 + "\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)


