# recommendation_routes.py
# FastAPI router for the EduGuide structured admission / university
# recommendation feature.  All endpoints are tagged "🎓 Admission — University
# Recommendations" so they appear as a clearly labelled group in Swagger UI.

from fastapi import APIRouter, HTTPException
from recommendation_models import StudentProfileRequest, RecommendationResponse

router = APIRouter(
    prefix="/admission",
    tags=["🎓 Admission — University Recommendations"],
)


def init_recommendation_router(recommendation_agent):
    """
    Inject the RecommendationAgent instance and register all routes.
    Call this in app.py before including the router.
    """

    @router.post(
        "/recommend",
        response_model=RecommendationResponse,
        summary="Get Top 5 University Recommendations",
        description="""
## 🎓 University Recommendation Engine

Submit a student's full profile and receive **5 ranked university cards**,
each containing:

- ✅ JAMB cutoff vs student score (eligibility indicator)
- 📚 O'Level subject requirements with per-subject pass/fail
- 💰 School fees range (live from web search where available)
- 🎁 Scholarships available at each university
- 📅 Post-JAMB screening dates
- 🏆 Match percentage based on score, grades, budget, and preferences

### Data Sources
| Data | Source |
|------|--------|
| Course requirements | JAMB Brochure (RAG) |
| O'Level subjects | JAMB Brochure (RAG) |
| School fees | Live web search (Tavily) |
| Screening dates | Live web search (Tavily) |
| Scholarships | Live web search (Tavily) |

### How to use
Fill all fields from the EduGuide intake form and POST to this endpoint.
The response is a list of 5 `UniversityCard` objects ready to render.
        """,
    )
    def get_recommendations(profile: StudentProfileRequest):
        """
        **Main endpoint for the EduGuide admission card interface.**

        Accepts a structured student profile and returns 5 ranked university
        recommendation cards. This replaces the old chat-based admission flow.
        """
        try:
            profile_dict = profile.dict()
            result = recommendation_agent.get_recommendations(profile_dict)

            if not result["success"] and not result["recommendations"]:
                raise HTTPException(
                    status_code=422,
                    detail=result.get("message", "Could not generate recommendations.")
                )

            return RecommendationResponse(**result)

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Recommendation engine error: {str(e)}"
            )

    @router.get(
        "/courses",
        summary="List Supported Courses",
        description="""
Returns all course names that the recommendation engine can match to a
faculty in the JAMB brochure. Courses not on this list will still work
but will use general (non-faculty-specific) brochure search.
        """,
    )
    def get_supported_courses():
        """List courses the engine has explicit faculty mappings for."""
        return {
            "supported_courses": list(recommendation_agent.course_to_faculty.keys()),
            "note": (
                "Courses not listed will still be processed using general "
                "JAMB brochure search. For best results, use one of these exact names."
            )
        }

    @router.get(
        "/institution-types",
        summary="List Institution Types",
        description="Returns valid values for the `institution_type` field.",
    )
    def get_institution_types():
        """Valid institution type options for the intake form."""
        return {
            "institution_types": [
                "Federal University",
                "State University",
                "Private University",
                "No Preference",
            ]
        }

    @router.get(
        "/grade-options",
        summary="List Valid WAEC/NECO Grade Values",
        description="Returns all valid grade values for the `waec_grades` field.",
    )
    def get_grade_options():
        """Valid WAEC/NECO grade options for the intake form dropdowns."""
        return {
            "grades": ["A1", "B2", "B3", "C4", "C5", "C6", "D7", "E8", "F9"],
            "passing_grades": ["A1", "B2", "B3", "C4", "C5", "C6"],
            "failing_grades": ["D7", "E8", "F9"],
            "note": "C6 is the minimum passing grade for most university admission requirements."
        }

    @router.post(
        "/validate-profile",
        summary="Validate Student Profile Before Submission",
        description="""
Validates a student profile and returns a pre-submission eligibility summary
**without** triggering the full recommendation engine.

Useful for:
- Showing real-time feedback as the student fills the form
- Checking if JAMB score meets general thresholds
- Counting how many O'Level subjects pass
        """,
    )
    def validate_profile(profile: StudentProfileRequest):
        """
        Quick eligibility check — does not call the LLM or web search.
        Returns a summary of the student's academic standing.
        """
        jamb = profile.jamb_score
        waec = profile.waec_grades

        passing = {"A1", "B2", "B3", "C4", "C5", "C6"}
        passed_subjects = [s for s, g in waec.items() if g in passing]
        failed_subjects = [s for s, g in waec.items() if g and g not in passing]

        # General JAMB thresholds (Nigeria-wide)
        if jamb >= 250:
            jamb_band = "Excellent — qualifies for all universities"
        elif jamb >= 200:
            jamb_band = "Good — qualifies for most federal universities"
        elif jamb >= 180:
            jamb_band = "Fair — qualifies for many state universities"
        elif jamb >= 160:
            jamb_band = "Below average — consider polytechnics or upgrading"
        else:
            jamb_band = "Low — very limited options; consider resitting JAMB"

        olevel_status = "Eligible" if len(passed_subjects) >= 5 else "Needs more passes"

        return {
            "jamb_score": jamb,
            "jamb_band": jamb_band,
            "total_subjects_provided": len(waec),
            "passed_subjects": passed_subjects,
            "failed_subjects": failed_subjects,
            "passed_count": len(passed_subjects),
            "olevel_status": olevel_status,
            "course": profile.course,
            "ready_to_search": jamb >= 100 and len(passed_subjects) >= 5,
            "warnings": (
                ["JAMB score is below the national minimum of 140"] if jamb < 140 else []
            ) + (
                ["Less than 5 O'Level passes — most universities require at least 5"] if len(passed_subjects) < 5 else []
            )
        }

    return router