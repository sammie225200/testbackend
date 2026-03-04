# models.py - All data structures

from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class UserProfile(BaseModel):
    """User's academic profile"""
    olevel_subjects: Dict[str, str] = {}  # {"Mathematics": "A1", "English": "B2"}
    jamb_score: Optional[int] = None
    preferred_courses: List[str] = []
    preferred_universities: List[str] = []
    state_of_origin: Optional[str] = ""

class ChatRequest(BaseModel):
    """Request to chat endpoint"""
    message: str
    user_profile: Optional[UserProfile] = None
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    """Response from chat endpoint"""
    message: str
    sources: List[Dict[str, str]] = []
    suggested_questions: List[str] = []

class Source(BaseModel):
    """Information source"""
    title: str
    content: str
    url: Optional[str] = None