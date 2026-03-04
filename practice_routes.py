# practice_routes.py - FastAPI routes for the practice feature

from fastapi import APIRouter
from practice_models import (
    StartPracticeRequest,
    AnswerRequest,
    StatusRequest,
    QuitRequest,
    PracticeResponse
)

router = APIRouter(prefix="/practice", tags=["Practice"])


def init_practice_router(practice_agent):
    """
    Call this in app.py to inject the practice_agent dependency.
    Returns a configured APIRouter.
    """

    @router.post("/start", response_model=PracticeResponse)
    def start_practice(request: StartPracticeRequest):
        """Start a new WAEC, JAMB, or Post-JAMB practice session."""
        result = practice_agent.process({
            "action": "start",
            "session_id": request.session_id,
            "exam_type": request.exam_type,
            "subject": request.subject,
            "university": request.university,
            "total_questions": request.total_questions
        })
        return PracticeResponse(**result)

    @router.post("/answer", response_model=PracticeResponse)
    def submit_answer(request: AnswerRequest):
        """Submit an answer (A/B/C/D) to the current question."""
        result = practice_agent.process({
            "action": "answer",
            "session_id": request.session_id,
            "answer": request.answer
        })
        return PracticeResponse(**result)

    @router.post("/status", response_model=PracticeResponse)
    def get_status(request: StatusRequest):
        """Get current session progress and topic tracking."""
        result = practice_agent.process({
            "action": "status",
            "session_id": request.session_id
        })
        return PracticeResponse(**result)

    @router.post("/quit", response_model=PracticeResponse)
    def quit_session(request: QuitRequest):
        """End a session early and get a performance summary."""
        result = practice_agent.process({
            "action": "quit",
            "session_id": request.session_id
        })
        return PracticeResponse(**result)

    @router.get("/subjects")
    def get_subjects(practice_vs):
        """List subjects available in the practice vector store."""
        return {
            "subjects": practice_vs.get_available_subjects(),
            "exam_types": practice_vs.get_available_exam_types()
        }

    return router