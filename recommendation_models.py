# recommendation_models.py
# Pydantic models for the university recommendation (admission card) feature.

from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Any


# ── Input models ──────────────────────────────────────────────────────────────

class WaecGrades(BaseModel):
    """
    Student's WAEC/NECO subject grades.
    Keys are subject names, values are grades (A1 – F9).
    Example: {"Mathematics": "A1", "English Language": "B2"}
    """
    Mathematics: Optional[str] = Field(None, example="A1")
    English_Language: Optional[str] = Field(None, alias="English Language", example="B2")
    Physics: Optional[str] = Field(None, example="B3")
    Chemistry: Optional[str] = Field(None, example="C4")
    Biology: Optional[str] = Field(None, example="C5")
    Further_Mathematics: Optional[str] = Field(None, alias="Further Mathematics", example="C6")
    Economics: Optional[str] = Field(None, example="A1")
    Government: Optional[str] = Field(None, example="B2")
    Literature: Optional[str] = Field(None, example="B3")
    Geography: Optional[str] = Field(None, example="C4")
    Accounting: Optional[str] = Field(None, example="A1")
    Commerce: Optional[str] = Field(None, example="B2")

    class Config:
        populate_by_name = True


class StudentProfileRequest(BaseModel):
    """
    Full student profile submitted from the EduGuide admission form.
    This replaces the old chat-style admission flow.
    All fields that the intake form collects are represented here.
    """

    # Academic
    jamb_score: int = Field(
        ...,
        ge=0, le=400,
        description="Student's JAMB/UTME score (0–400)",
        example=241
    )
    waec_grades: Dict[str, str] = Field(
        default_factory=dict,
        description="WAEC/NECO grades keyed by subject name",
        example={"Mathematics": "A1", "English Language": "B2", "Physics": "B3"}
    )
    course: str = Field(
        ...,
        description="Course of interest (e.g. 'Computer Science', 'Medicine')",
        example="Computer Science"
    )

    # Preferences
    preferred_state: Optional[str] = Field(
        None,
        description="Preferred Nigerian state for the university",
        example="Lagos"
    )
    institution_type: Optional[str] = Field(
        None,
        description="Federal University | State University | Private University | No Preference",
        example="Federal University"
    )
    budget_concern: Optional[str] = Field(
        None,
        description="Yes, budget matters | No, quality first | Scholarship only",
        example="Yes, budget matters"
    )
    budget_range: Optional[str] = Field(
        None,
        description="Annual fee budget range",
        example="Below ₦100,000"
    )
    accommodation: Optional[str] = Field(
        None,
        description="Yes | No | Doesn't matter",
        example="Yes"
    )

    # Extra preferences (Step 3 of the form)
    research_importance: Optional[str] = Field(
        None,
        description="Very Important | Somewhat | Not Important",
        example="Somewhat"
    )
    campus_size: Optional[str] = Field(
        None,
        description="Large (10k+ students) | Medium | Small & Intimate",
        example="Large (10k+ students)"
    )
    career_goal: Optional[str] = Field(
        None,
        description="Employment | Masters/PhD | Entrepreneurship",
        example="Employment"
    )


# ── Output models ─────────────────────────────────────────────────────────────

class JambInfo(BaseModel):
    student_score: int
    required_cutoff: int
    eligible: bool


class OLevelSubject(BaseModel):
    subject: str
    minimum_grade: str
    student_grade: str
    has_pass: bool


class FeeInfo(BaseModel):
    min_naira: str
    max_naira: str
    per: str = "session"
    is_estimated: bool = False


class ScholarshipInfo(BaseModel):
    name: str
    eligibility: Optional[str] = None
    url: Optional[str] = None


class ScreeningInfo(BaseModel):
    date_range: Optional[str] = None
    type: Optional[str] = None
    is_estimated: bool = False


class UniversityCard(BaseModel):
    """A single university recommendation card shown in the frontend UI."""
    rank: int
    university_name: str
    short_name: str
    type: str                          # Federal / State / Private
    state: str
    city: Optional[str] = None
    course_offered: str
    duration_years: int = 4
    match_percentage: int
    match_reason: str
    jamb: JambInfo
    olevel_requirements: List[OLevelSubject] = []
    jamb_subjects: List[str] = []
    fees: Optional[FeeInfo] = None
    scholarships: List[ScholarshipInfo] = []
    screening: Optional[ScreeningInfo] = None
    application_deadline: Optional[str] = None
    accreditation: Optional[str] = None
    notable_features: List[str] = []
    website: Optional[str] = None


class RecommendationMeta(BaseModel):
    total_found: int
    eligible_count: int
    scholarship_count: int
    best_match_percentage: int
    course_searched: str
    jamb_score: int
    faculty_detected: Optional[str] = None
    brochure_data_available: bool
    web_data_available: bool


class RecommendationResponse(BaseModel):
    """
    Full response returned by POST /admission/recommend.
    The frontend renders each item in 'recommendations' as a university card.
    """
    success: bool
    message: str
    recommendations: List[Dict[str, Any]]   # List of UniversityCard-shaped dicts
    meta: Dict[str, Any]                    # RecommendationMeta-shaped dict