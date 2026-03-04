# practice_models.py - Pydantic models for the practice feature

from pydantic import BaseModel, Field
from typing import Optional, Dict, List


class StartPracticeRequest(BaseModel):
    """Start a new practice session."""
    session_id: str
    exam_type: str = Field(
        ...,
        description="One of: 'waec', 'jamb', 'post_jamb'",
        example="jamb"
    )
    subject: str = Field(..., example="Mathematics")
    university: Optional[str] = Field(
        None,
        description="Required only for post_jamb exam type",
        example="University of Lagos"
    )
    total_questions: int = Field(10, ge=5, le=40)


class AnswerRequest(BaseModel):
    """Submit an answer to the current question."""
    session_id: str
    answer: str = Field(..., description="One of: A, B, C, D", example="B")


class StatusRequest(BaseModel):
    """Check current session status."""
    session_id: str


class QuitRequest(BaseModel):
    """End a session early."""
    session_id: str


class PracticeResponse(BaseModel):
    """Unified response for all practice actions."""
    message: str
    session_id: str
    status: str  # active | completed | error | no_session | invalid_answer
    exam_type: Optional[str] = None
    subject: Optional[str] = None
    total_questions: Optional[int] = None
    score: Optional[int] = None
    question_number: Optional[int] = None
    is_correct: Optional[bool] = None
    weak_topics: Optional[Dict[str, int]] = None
    strong_topics: Optional[Dict[str, int]] = None