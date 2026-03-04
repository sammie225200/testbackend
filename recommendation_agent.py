# recommendation_agent.py
# Handles the structured university recommendation feature.
# Takes a student profile form (JAMB score, WAEC grades, course, preferences)
# and returns a ranked list of 5 university match cards.
# - RAG  → course requirements, subject combinations (from JAMB brochure)
# - Web  → school fees, screening dates, scholarships (live internet search)

import re
import json
from typing import List, Dict, Any, Optional
from openai import OpenAI
from config import config


class RecommendationAgent:
    """
    Produces structured university recommendation cards
    from a student profile. No chat interface — pure form-in, cards-out.
    """

    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

        # Map broad subject areas to faculty PDF names in the vector store
        self.course_to_faculty = {
            # Sciences
            "computer science": "sciences",
            "mathematics": "sciences",
            "physics": "sciences",
            "chemistry": "sciences",
            "biology": "sciences",
            "biochemistry": "sciences",
            "microbiology": "sciences",
            "statistics": "sciences",
            # Engineering
            "engineering": "engineering",
            "civil engineering": "engineering",
            "mechanical engineering": "engineering",
            "electrical engineering": "engineering",
            "computer engineering": "engineering",
            "chemical engineering": "engineering",
            # Medical
            "medicine": "medical",
            "nursing": "medical",
            "pharmacy": "medical",
            "dentistry": "medical",
            "medical laboratory": "medical",
            "physiotherapy": "medical",
            # Law
            "law": "law",
            # Arts
            "english": "arts",
            "history": "arts",
            "philosophy": "arts",
            "linguistics": "arts",
            "theatre arts": "arts",
            # Social Sciences
            "economics": "social-sciences",
            "sociology": "social-sciences",
            "psychology": "social-sciences",
            "political science": "social-sciences",
            "mass communication": "social-sciences",
            # Administration
            "accounting": "administration",
            "business administration": "administration",
            "banking and finance": "administration",
            "marketing": "administration",
            "management": "administration",
            # Agriculture
            "agriculture": "agriculture",
            "agronomy": "agriculture",
            "animal science": "agriculture",
            # Education
            "education": "education",
        }

        # Nigerian states grouped by geo-zone for regional filtering
        self.geo_zones = {
            "South West": ["Lagos", "Ogun", "Oyo", "Osun", "Ondo", "Ekiti"],
            "South East": ["Enugu", "Anambra", "Imo", "Abia", "Ebonyi"],
            "South South": ["Rivers", "Delta", "Bayelsa", "Edo", "Cross River", "Akwa Ibom"],
            "North West": ["Kano", "Kaduna", "Katsina", "Sokoto", "Zamfara", "Kebbi", "Jigawa"],
            "North Central": ["Abuja", "Niger", "Benue", "Kogi", "Kwara", "Plateau", "Nassarawa"],
            "North East": ["Borno", "Yobe", "Adamawa", "Gombe", "Bauchi", "Taraba"],
        }

    # -------------------------------------------------------------------------
    # Faculty detection
    # -------------------------------------------------------------------------

    def _detect_faculty(self, course: str) -> Optional[str]:
        course_lower = course.lower().strip()
        for keyword, faculty in self.course_to_faculty.items():
            if keyword in course_lower:
                return faculty
        return None

    # -------------------------------------------------------------------------
    # RAG: fetch course requirements from brochure
    # -------------------------------------------------------------------------

    def _fetch_course_requirements(self, course: str, faculty: Optional[str]) -> str:
        """
        Search the JAMB brochure vector store for:
        - Required O'Level subjects
        - JAMB subject combinations
        - Minimum entry requirements
        """
        queries = [
            f"{course} requirements O'Level subjects JAMB combination",
            f"{course} admission requirements universities Nigeria",
            f"requirements for {course} in Nigerian universities",
        ]

        all_results = []
        for q in queries:
            if faculty:
                results = self.vector_store.search_by_faculty(q, faculty, k=3)
                all_results.extend(results)
            general = self.vector_store.search(q, k=3)
            all_results.extend(general)

        # Deduplicate by content
        seen = set()
        unique_results = []
        for r in all_results:
            key = r["content"][:80]
            if key not in seen:
                seen.add(key)
                unique_results.append(r)

        if not unique_results:
            return ""

        return "\n\n".join([r["content"] for r in unique_results[:8]])

    # -------------------------------------------------------------------------
    # Web search: fees, screening dates, scholarships
    # -------------------------------------------------------------------------

    def _search_web_for_university(self, university: str, course: str) -> str:
        """
        Search the internet for live data about a specific university:
        school fees, post-JAMB screening dates, and available scholarships.
        """
        if not config.is_tavily_ready():
            return ""

        try:
            from tavily import TavilyClient
            tavily = TavilyClient(api_key=config.TAVILY_API_KEY)

            queries = [
                f"{university} school fees {course} 2025",
                f"{university} post JAMB screening date 2025",
                f"{university} scholarship 2025 undergraduate",
            ]

            all_content = []
            for query in queries:
                response = tavily.search(
                    query=query,
                    search_depth="basic",
                    max_results=2,
                )
                for r in response.get("results", []):
                    all_content.append(
                        f"[{r.get('url', '')}]\n{r.get('content', '')[:300]}"
                    )

            return "\n\n".join(all_content)

        except Exception as e:
            print(f"❌ Web search error for {university}: {e}")
            return ""

    def _search_scholarships(self, course: str, institution_type: str) -> str:
        """Search for general scholarships available to Nigerian students."""
        if not config.is_tavily_ready():
            return ""

        try:
            from tavily import TavilyClient
            tavily = TavilyClient(api_key=config.TAVILY_API_KEY)

            query = (
                f"scholarships for Nigerian university students "
                f"{course} {institution_type} 2025 application"
            )
            response = tavily.search(
                query=query,
                search_depth="basic",
                max_results=4,
                include_domains=[
                    "scholarshipregion.com",
                    "opportunitiesforafricans.com",
                    "guardian.ng",
                    "premiumtimesng.com",
                    "jamb.gov.ng",
                ]
            )
            results = response.get("results", [])
            return "\n\n".join([
                f"[{r.get('url', '')}]\n{r.get('content', '')[:300]}"
                for r in results
            ])
        except Exception as e:
            print(f"❌ Scholarship search error: {e}")
            return ""

    # -------------------------------------------------------------------------
    # WAEC grade evaluation
    # -------------------------------------------------------------------------

    def _evaluate_waec_eligibility(
        self,
        waec_grades: Dict[str, str],
        required_subjects: List[str]
    ) -> Dict[str, Any]:
        """
        Check how many required subjects the student has with at least C6.
        Returns a match dict for each subject.
        """
        passing_grades = {"A1", "B2", "B3", "C4", "C5", "C6"}
        subject_matches = []
        passed_count = 0

        for subj in required_subjects:
            # Fuzzy match subject names (e.g. "Maths" vs "Mathematics")
            student_grade = None
            for key, grade in waec_grades.items():
                if (subj.lower() in key.lower()) or (key.lower() in subj.lower()):
                    student_grade = grade
                    break

            has_pass = student_grade in passing_grades if student_grade else False
            if has_pass:
                passed_count += 1

            subject_matches.append({
                "subject": subj,
                "student_grade": student_grade or "Not Provided",
                "has_pass": has_pass,
            })

        return {
            "subject_matches": subject_matches,
            "passed_count": passed_count,
            "total_required": len(required_subjects),
            "olevel_eligible": passed_count >= min(5, len(required_subjects)),
        }

    # -------------------------------------------------------------------------
    # Core LLM: generate 5 university recommendations
    # -------------------------------------------------------------------------

    def _generate_recommendations(
        self,
        profile: Dict,
        brochure_context: str,
        web_context: str,
        scholarship_context: str,
    ) -> List[Dict]:
        """
        Use GPT to produce 5 structured university recommendation cards
        based on the student's profile and all retrieved context.
        """

        waec_summary = ", ".join([
            f"{sub}: {grade}"
            for sub, grade in profile.get("waec_grades", {}).items()
            if grade
        ]) or "Not provided"

        prompt = f"""You are an expert Nigerian university admission counselor.

A student has submitted the following profile:
- JAMB Score: {profile.get('jamb_score', 'Unknown')}
- Course of Interest: {profile.get('course', 'Unknown')}
- Preferred State: {profile.get('preferred_state', 'Any')}
- Institution Type: {profile.get('institution_type', 'No preference')}
- Budget Concern: {profile.get('budget_concern', 'Not specified')}
- Budget Range: {profile.get('budget_range', 'Not specified')}
- Accommodation Needed: {profile.get('accommodation', 'Not specified')}
- Research Importance: {profile.get('research_importance', 'Not specified')}
- Campus Size Preference: {profile.get('campus_size', 'Not specified')}
- Career Goal: {profile.get('career_goal', 'Not specified')}
- WAEC/NECO Grades: {waec_summary}

JAMB BROCHURE INFORMATION (course requirements, subject combinations):
{brochure_context or "Not available — use your knowledge of Nigerian universities."}

LIVE WEB INFORMATION (school fees, screening dates):
{web_context or "Not available — provide reasonable estimates based on your knowledge."}

SCHOLARSHIP INFORMATION:
{scholarship_context or "Not available — mention common scholarships if known."}

YOUR TASK:
Recommend exactly 5 Nigerian universities that best match this student's profile.
Rank them from best match (#1) to least (#5).
Consider: JAMB cutoff vs student score, O'Level subject requirements,
budget fit, location preference, institution type, and course availability.

IMPORTANT RULES:
- Only recommend universities that actually offer {profile.get('course', 'the requested course')} in Nigeria
- Use real Nigerian university names, real cutoff marks, and real course requirements
- If brochure data is available, use it for O'Level requirements
- If web data is available, use it for fees and screening dates
- If data is missing for a field, provide a realistic estimate and mark it as "estimated"
- Match percentage = holistic score based on JAMB, O'Level, budget, location, type

OUTPUT: Respond with ONLY a valid JSON array. No markdown. No explanation outside the JSON.

[
  {{
    "rank": 1,
    "university_name": "Full official name",
    "short_name": "Abbreviation (e.g. UNILAG)",
    "type": "Federal" | "State" | "Private",
    "state": "State name",
    "city": "City name",
    "course_offered": "Exact name of the course as offered by this university",
    "duration_years": 4,
    "match_percentage": 94,
    "match_reason": "1-2 sentence explanation of why this is a good match",
    "jamb": {{
      "student_score": {profile.get('jamb_score', 0)},
      "required_cutoff": 200,
      "eligible": true
    }},
    "olevel_requirements": [
      {{"subject": "Mathematics", "minimum_grade": "C6", "student_grade": "A1", "has_pass": true}},
      {{"subject": "English Language", "minimum_grade": "C6", "student_grade": "B2", "has_pass": true}},
      {{"subject": "Physics", "minimum_grade": "C6", "student_grade": "B3", "has_pass": true}},
      {{"subject": "Chemistry", "minimum_grade": "C6", "student_grade": "C4", "has_pass": true}},
      {{"subject": "Further Mathematics", "minimum_grade": "C6", "student_grade": "Not Provided", "has_pass": false}}
    ],
    "jamb_subjects": ["Mathematics", "Physics", "Chemistry", "English Language"],
    "fees": {{
      "min_naira": "₦75,000",
      "max_naira": "₦120,000",
      "per": "session",
      "is_estimated": false
    }},
    "scholarships": [
      {{"name": "MTN Foundation Scholarship", "eligibility": "CGPA 3.5+", "url": "https://mtn.com"}}
    ],
    "screening": {{
      "date_range": "Feb 14 – Feb 28, 2025",
      "type": "Post-UTME / Screening",
      "is_estimated": false
    }},
    "application_deadline": "March 15, 2025",
    "accreditation": "NUC Accredited",
    "notable_features": ["Top 5 in Nigeria", "Strong CS department", "Active tech community"],
    "website": "https://unilag.edu.ng"
  }}
]"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a factual Nigerian university admission expert. "
                            "You only recommend real Nigerian universities that offer the requested course. "
                            "You return only valid JSON arrays with no extra text. "
                            "You use real cutoff marks, real O'Level requirements, and real university details."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=4000,
            )

            raw = response.choices[0].message.content.strip()
            # Strip markdown code fences if present
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)

            recommendations = json.loads(raw)
            print(f"✅ Generated {len(recommendations)} university recommendations")
            return recommendations[:5]

        except json.JSONDecodeError as e:
            print(f"❌ JSON parse error: {e}")
            print(f"Raw response: {raw[:300]}")
            return []
        except Exception as e:
            print(f"❌ Recommendation generation error: {e}")
            return []

    # -------------------------------------------------------------------------
    # Main entry point
    # -------------------------------------------------------------------------

    def get_recommendations(self, profile: Dict) -> Dict[str, Any]:
        """
        Full pipeline:
        1. Detect faculty from course
        2. Fetch course requirements from RAG
        3. Fetch live fees/dates/scholarships from web
        4. Generate 5 ranked university recommendation cards
        5. Return structured response
        """
        course = profile.get("course", "")
        institution_type = profile.get("institution_type", "")
        jamb_score = profile.get("jamb_score", 0)

        print(f"\n🎓 Generating recommendations for: {course} | JAMB: {jamb_score}")

        # Step 1: Detect faculty
        faculty = self._detect_faculty(course)
        print(f"📚 Detected faculty: {faculty}")

        # Step 2: RAG — course requirements from brochure
        print("📖 Fetching course requirements from brochure...")
        brochure_context = self._fetch_course_requirements(course, faculty)
        print(f"   → {len(brochure_context)} chars retrieved")

        # Step 3: Web — fees, screening dates, scholarships
        web_contexts = []
        scholarship_context = ""

        if config.is_tavily_ready():
            print("🌐 Fetching live data from web...")
            # Search for a few likely universities to get fee/date data
            sample_universities = self._get_sample_universities(course, institution_type)
            for uni in sample_universities[:3]:
                ctx = self._search_web_for_university(uni, course)
                if ctx:
                    web_contexts.append(ctx)

            scholarship_context = self._search_scholarships(course, institution_type)
            print(f"   → Web: {len(web_contexts)} sources | Scholarships: {bool(scholarship_context)}")
        else:
            print("⚠️ Tavily not configured — skipping web search")

        web_context = "\n\n---\n\n".join(web_contexts)

        # Step 4: Generate recommendations
        print("🤖 Generating university recommendations...")
        recommendations = self._generate_recommendations(
            profile=profile,
            brochure_context=brochure_context,
            web_context=web_context,
            scholarship_context=scholarship_context,
        )

        if not recommendations:
            return {
                "success": False,
                "message": (
                    "Sorry, we couldn't generate recommendations right now. "
                    "Please try again or check that your course name is correctly spelled."
                ),
                "recommendations": [],
                "meta": {}
            }

        # Step 5: Build response
        eligible_count = sum(
            1 for r in recommendations
            if r.get("jamb", {}).get("eligible", False)
        )
        scholarship_count = sum(
            len(r.get("scholarships", [])) for r in recommendations
        )
        best_match = max(
            (r.get("match_percentage", 0) for r in recommendations),
            default=0
        )

        return {
            "success": True,
            "message": f"Found {len(recommendations)} universities offering {course} that match your profile.",
            "recommendations": recommendations,
            "meta": {
                "total_found": len(recommendations),
                "eligible_count": eligible_count,
                "scholarship_count": scholarship_count,
                "best_match_percentage": best_match,
                "course_searched": course,
                "jamb_score": jamb_score,
                "faculty_detected": faculty,
                "brochure_data_available": bool(brochure_context),
                "web_data_available": bool(web_context),
            }
        }

    def _get_sample_universities(
        self, course: str, institution_type: str
    ) -> List[str]:
        """
        Return a list of well-known Nigerian universities to seed the web search.
        Filtered by institution type if provided.
        """
        federal = [
            "University of Lagos", "Obafemi Awolowo University",
            "University of Ibadan", "Ahmadu Bello University",
            "University of Nigeria Nsukka", "University of Benin",
            "University of Port Harcourt", "Bayero University Kano",
        ]
        state = [
            "Lagos State University", "Ekiti State University",
            "Rivers State University", "Ambrose Alli University",
        ]
        private = [
            "Covenant University", "Babcock University",
            "American University of Nigeria", "Landmark University",
        ]

        type_lower = institution_type.lower() if institution_type else ""
        if "federal" in type_lower:
            return federal
        elif "state" in type_lower:
            return state
        elif "private" in type_lower:
            return private
        else:
            return federal[:4] + state[:2] + private[:2]