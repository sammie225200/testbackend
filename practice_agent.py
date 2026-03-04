# practice_agent.py - Practice exam agent for WAEC, JAMB, and Post-JAMB questions

import re
import json
import random
from typing import List, Dict, Any, Optional
from openai import OpenAI
from config import config
from datetime import datetime


class PracticeAgent:
    """
    Handles practice exam sessions for WAEC, JAMB, and Post-JAMB.
    - WAEC/JAMB: pulls questions from RAG (vector store)
    - Post-JAMB: searches the internet for university-specific past questions
    """

    def __init__(self, practice_vector_store):
        self.vector_store = practice_vector_store
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

        # Active sessions: session_id -> PracticeSession
        self.sessions: Dict[str, Dict] = {}

    # =========================================================================
    # Session management
    # =========================================================================

    def _create_session(
        self,
        session_id: str,
        exam_type: str,          # "waec" | "jamb" | "post_jamb"
        subject: str,
        university: str = None,  # only for post_jamb
        total_questions: int = 10
    ) -> Dict:
        """Create a fresh practice session."""
        session = {
            "session_id": session_id,
            "exam_type": exam_type.lower(),
            "subject": subject,
            "university": university,
            "total_questions": total_questions,
            "current_question_index": 0,
            "score": 0,
            "questions": [],          # list of question dicts
            "answers_given": [],      # {question, correct_answer, user_answer, is_correct}
            "weak_topics": {},        # topic -> wrong count
            "strong_topics": {},      # topic -> correct count
            "started_at": datetime.now().isoformat(),
            "status": "active",       # active | completed
        }
        self.sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[Dict]:
        return self.sessions.get(session_id)

    def _end_session(self, session_id: str):
        session = self.sessions.get(session_id)
        if session:
            session["status"] = "completed"
            session["ended_at"] = datetime.now().isoformat()

    # =========================================================================
    # Question fetching
    # =========================================================================

    def _fetch_questions_from_rag(self, subject: str, exam_type: str, count: int) -> List[Dict]:
        """
        Pull raw text from the practice vector store, then use GPT to
        extract/generate structured MCQ questions from it.
        """
        query = f"{exam_type.upper()} {subject} past questions multiple choice"
        results = self.vector_store.search(query, k=15)

        if not results:
            print(f"⚠️ No RAG results for {exam_type} {subject}")
            return self._generate_questions_from_gpt(subject, exam_type, count)

        # Combine retrieved chunks as source material
        source_text = "\n\n".join([r["content"] for r in results])

        prompt = f"""You are an expert Nigerian exam question writer for {exam_type.upper()}.

Using the source material below, extract or create {count} multiple-choice questions for {subject}.

SOURCE MATERIAL:
{source_text}

OUTPUT FORMAT — respond with a valid JSON array only, no extra text:
[
  {{
    "question": "The full question text here?",
    "options": {{
      "A": "First option",
      "B": "Second option",
      "C": "Third option",
      "D": "Fourth option"
    }},
    "correct_answer": "A",
    "explanation": "Why A is correct...",
    "topic": "The sub-topic this tests, e.g. 'Algebra', 'Cell Biology'"
  }}
]

RULES:
- Exactly {count} questions
- Every question must have exactly 4 options (A, B, C, D)
- correct_answer must be one of: A, B, C, D
- Questions should be typical {exam_type.upper()} difficulty for Nigerian students
- Return ONLY the JSON array, no markdown, no explanation outside the array
"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert Nigerian exam question generator. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=3000
            )
            raw = response.choices[0].message.content.strip()

            # Strip markdown code fences if present
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)

            questions = json.loads(raw)
            print(f"✅ Generated {len(questions)} questions from RAG for {exam_type} {subject}")
            return questions[:count]

        except Exception as e:
            print(f"❌ RAG question generation error: {e}")
            return self._generate_questions_from_gpt(subject, exam_type, count)

    def _generate_questions_from_gpt(self, subject: str, exam_type: str, count: int) -> List[Dict]:
        """
        Fallback: generate questions purely from GPT knowledge
        when RAG has no relevant content.
        """
        prompt = f"""Generate {count} multiple-choice {exam_type.upper()} past-style questions for Nigerian students studying {subject}.

OUTPUT FORMAT — valid JSON array only:
[
  {{
    "question": "Question text?",
    "options": {{
      "A": "Option A",
      "B": "Option B",
      "C": "Option C",
      "D": "Option D"
    }},
    "correct_answer": "B",
    "explanation": "Explanation of why B is correct.",
    "topic": "Sub-topic name"
  }}
]

Return ONLY the JSON array."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert Nigerian exam question generator. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.6,
                max_tokens=3000
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)
            questions = json.loads(raw)
            print(f"✅ GPT fallback generated {len(questions)} questions")
            return questions[:count]
        except Exception as e:
            print(f"❌ GPT fallback error: {e}")
            return []

    def _fetch_post_jamb_questions(self, university: str, subject: str, count: int) -> List[Dict]:
        """
        Search the internet for Post-JAMB / screening past questions
        for a specific university, then structure them as MCQs.
        """
        if not config.is_tavily_ready():
            print("⚠️ Tavily not configured — falling back to GPT generation for Post-JAMB")
            return self._generate_post_jamb_from_gpt(university, subject, count)

        try:
            from tavily import TavilyClient
            tavily = TavilyClient(api_key=config.TAVILY_API_KEY)

            search_query = (
                f"{university} post JAMB screening past questions {subject} "
                f"multiple choice Nigeria 2023 2024 2025"
            )
            print(f"🔍 Searching web for Post-JAMB questions: {search_query}")

            response = tavily.search(
                query=search_query,
                search_depth="advanced",
                max_results=7,
            )
            results = response.get("results", [])
            print(f"✅ Found {len(results)} web sources for Post-JAMB questions")

            if not results:
                return self._generate_post_jamb_from_gpt(university, subject, count)

            web_content = "\n\n".join([
                f"SOURCE: {r.get('url', '')}\n{r.get('content', '')}"
                for r in results
            ])

            prompt = f"""You are an expert Nigerian university screening exam question writer.

A student is preparing for {university}'s Post-JAMB screening exam in {subject}.

Below is content from the internet about past Post-JAMB questions for {university}:

{web_content}

Using this content as inspiration and context, create {count} realistic multiple-choice screening questions for {university} in {subject}.

OUTPUT FORMAT — valid JSON array only:
[
  {{
    "question": "Question text?",
    "options": {{
      "A": "Option A",
      "B": "Option B",
      "C": "Option C",
      "D": "Option D"
    }},
    "correct_answer": "C",
    "explanation": "Why C is correct.",
    "topic": "Sub-topic"
  }}
]

Return ONLY the JSON array. No markdown."""

            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You generate realistic Nigerian university Post-JAMB screening questions. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=3000
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)
            questions = json.loads(raw)
            print(f"✅ Generated {len(questions)} Post-JAMB questions for {university}")
            return questions[:count]

        except Exception as e:
            print(f"❌ Post-JAMB question fetch error: {e}")
            return self._generate_post_jamb_from_gpt(university, subject, count)

    def _generate_post_jamb_from_gpt(self, university: str, subject: str, count: int) -> List[Dict]:
        """Fallback GPT generation for Post-JAMB when web search fails."""
        prompt = f"""Generate {count} realistic Post-JAMB / university screening exam questions 
for {university} in Nigeria, for the subject: {subject}.

Make them slightly harder than regular JAMB questions, matching university screening difficulty.

OUTPUT FORMAT — valid JSON array only:
[
  {{
    "question": "Question text?",
    "options": {{
      "A": "Option A",
      "B": "Option B",
      "C": "Option C",
      "D": "Option D"
    }},
    "correct_answer": "A",
    "explanation": "Why A is correct.",
    "topic": "Sub-topic"
  }}
]

Return ONLY the JSON array."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You generate Nigerian Post-JAMB screening questions. Return only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.6,
                max_tokens=3000
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)
            return json.loads(raw)[:count]
        except Exception as e:
            print(f"❌ GPT Post-JAMB fallback error: {e}")
            return []

    # =========================================================================
    # Answer processing
    # =========================================================================

    def _evaluate_answer(self, session: Dict, user_answer: str) -> Dict[str, Any]:
        """
        Check the user's answer against the current question.
        Update score, weak/strong topics, and move to the next question.
        """
        questions = session["questions"]
        idx = session["current_question_index"]

        if idx >= len(questions):
            return {"error": "No more questions in this session."}

        question = questions[idx]
        correct = question["correct_answer"].upper().strip()
        given = user_answer.upper().strip()
        is_correct = given == correct
        topic = question.get("topic", "General")

        # Update tracking
        if is_correct:
            session["score"] += 1
            session["strong_topics"][topic] = session["strong_topics"].get(topic, 0) + 1
        else:
            session["weak_topics"][topic] = session["weak_topics"].get(topic, 0) + 1

        # Record the answer
        session["answers_given"].append({
            "question_number": idx + 1,
            "question": question["question"],
            "options": question["options"],
            "user_answer": given,
            "correct_answer": correct,
            "is_correct": is_correct,
            "topic": topic,
            "explanation": question.get("explanation", "")
        })

        # Advance
        session["current_question_index"] += 1
        is_last = session["current_question_index"] >= len(questions)

        if is_last:
            self._end_session(session["session_id"])

        return {
            "is_correct": is_correct,
            "correct_answer": correct,
            "explanation": question.get("explanation", ""),
            "topic": topic,
            "is_last_question": is_last,
            "question_number": idx + 1,
            "total_questions": len(questions),
        }

    def _build_feedback_message(self, evaluation: Dict, session: Dict) -> str:
        """Build a friendly, educational feedback message after each answer."""
        q_num = evaluation["question_number"]
        total = evaluation["total_questions"]

        if evaluation["is_correct"]:
            msg = (
                f"✅ Correct! Well done!\n\n"
                f"**{evaluation['explanation']}**\n\n"
                f"*Question {q_num} of {total} — Score: {session['score']}/{q_num}*"
            )
        else:
            msg = (
                f"❌ Not quite. The correct answer is **{evaluation['correct_answer']}**.\n\n"
                f"**Explanation:** {evaluation['explanation']}\n\n"
                f"📌 *This topic ({evaluation['topic']}) is one to review — "
                f"you've missed it {session['weak_topics'].get(evaluation['topic'], 1)} time(s).*\n\n"
                f"*Question {q_num} of {total} — Score: {session['score']}/{q_num}*"
            )

        if evaluation["is_last_question"]:
            msg += "\n\n" + self._build_summary(session)

        return msg

    def _build_summary(self, session: Dict) -> str:
        """Build end-of-session performance summary."""
        total = len(session["questions"])
        score = session["score"]
        pct = round((score / total) * 100) if total > 0 else 0

        # Performance tier
        if pct >= 80:
            grade = "🏆 Excellent"
        elif pct >= 60:
            grade = "👍 Good"
        elif pct >= 40:
            grade = "📚 Fair — more practice needed"
        else:
            grade = "⚠️ Needs significant improvement"

        weak = sorted(session["weak_topics"].items(), key=lambda x: x[1], reverse=True)
        strong = sorted(session["strong_topics"].items(), key=lambda x: x[1], reverse=True)

        summary = (
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 **SESSION COMPLETE**\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"**Score:** {score}/{total} ({pct}%)\n"
            f"**Performance:** {grade}\n\n"
        )

        if strong:
            top_strong = ", ".join([t for t, _ in strong[:3]])
            summary += f"💪 **Strong areas:** {top_strong}\n"

        if weak:
            top_weak = ", ".join([t for t, _ in weak[:3]])
            summary += (
                f"📖 **Areas to review:** {top_weak}\n\n"
                f"💡 *Tip: Focus your revision on {weak[0][0]} — "
                f"you missed it {weak[0][1]} time(s) this session.*\n"
            )

        summary += "\nType **'start'** to begin a new session!"
        return summary

    # =========================================================================
    # Format question for display
    # =========================================================================

    def _format_question(self, question: Dict, number: int, total: int) -> str:
        """Format a question dict into a readable string for the user."""
        options_text = "\n".join([
            f"  **{key})** {val}"
            for key, val in question["options"].items()
        ])
        return (
            f"📝 **Question {number} of {total}**\n\n"
            f"{question['question']}\n\n"
            f"{options_text}\n\n"
            f"*Type A, B, C, or D to answer.*"
        )

    # =========================================================================
    # Main entry point
    # =========================================================================

    def process(self, request: Dict) -> Dict[str, Any]:
        """
        Main handler. Request dict shape:
        {
            "action": "start" | "answer" | "status" | "quit",
            "session_id": "abc123",
            "exam_type": "waec" | "jamb" | "post_jamb",   # only for start
            "subject": "Mathematics",                        # only for start
            "university": "University of Lagos",             # only for post_jamb start
            "total_questions": 10,                           # only for start
            "answer": "B"                                    # only for answer
        }
        """
        action = request.get("action", "").lower()
        session_id = request.get("session_id", "default")

        # ── START ─────────────────────────────────────────────────────────────
        if action == "start":
            exam_type = request.get("exam_type", "jamb").lower()
            subject = request.get("subject", "Mathematics")
            university = request.get("university", None)
            total_questions = int(request.get("total_questions", 10))

            print(f"\n🚀 Starting {exam_type.upper()} session | {subject} | {total_questions}Q")

            session = self._create_session(
                session_id, exam_type, subject, university, total_questions
            )

            # Fetch questions
            if exam_type == "post_jamb":
                if not university:
                    return {
                        "message": "⚠️ Please provide a university name for Post-JAMB practice.",
                        "session_id": session_id,
                        "status": "error"
                    }
                questions = self._fetch_post_jamb_questions(university, subject, total_questions)
            else:
                questions = self._fetch_questions_from_rag(subject, exam_type, total_questions)

            if not questions:
                return {
                    "message": (
                        "❌ Sorry, I couldn't generate questions for that subject right now. "
                        "Please try a different subject or exam type."
                    ),
                    "session_id": session_id,
                    "status": "error"
                }

            session["questions"] = questions

            first_question = self._format_question(questions[0], 1, len(questions))

            exam_label = {
                "waec": "WAEC",
                "jamb": "JAMB",
                "post_jamb": f"Post-JAMB ({university})"
            }.get(exam_type, exam_type.upper())

            return {
                "message": (
                    f"🎓 **{exam_label} Practice — {subject}**\n"
                    f"📊 {len(questions)} questions | Good luck!\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
                    f"{first_question}"
                ),
                "session_id": session_id,
                "status": "active",
                "exam_type": exam_type,
                "subject": subject,
                "total_questions": len(questions)
            }

        # ── ANSWER ────────────────────────────────────────────────────────────
        elif action == "answer":
            session = self.get_session(session_id)
            if not session:
                return {
                    "message": "⚠️ No active session found. Type **'start'** to begin a new practice session.",
                    "session_id": session_id,
                    "status": "no_session"
                }

            if session["status"] == "completed":
                return {
                    "message": "✅ This session is already complete. Type **'start'** to begin a new one!",
                    "session_id": session_id,
                    "status": "completed"
                }

            user_answer = request.get("answer", "").strip().upper()
            if user_answer not in ["A", "B", "C", "D"]:
                return {
                    "message": "⚠️ Please answer with **A**, **B**, **C**, or **D**.",
                    "session_id": session_id,
                    "status": "invalid_answer"
                }

            evaluation = self._evaluate_answer(session, user_answer)
            feedback = self._build_feedback_message(evaluation, session)

            # If not last question, attach the next one
            next_question_text = ""
            if not evaluation["is_last_question"]:
                next_idx = session["current_question_index"]
                next_q = session["questions"][next_idx]
                next_question_text = (
                    f"\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
                    + self._format_question(
                        next_q,
                        next_idx + 1,
                        len(session["questions"])
                    )
                )

            return {
                "message": feedback + next_question_text,
                "session_id": session_id,
                "status": session["status"],
                "is_correct": evaluation["is_correct"],
                "score": session["score"],
                "question_number": evaluation["question_number"],
                "total_questions": evaluation["total_questions"],
                "weak_topics": session["weak_topics"],
                "strong_topics": session["strong_topics"],
            }

        # ── STATUS ────────────────────────────────────────────────────────────
        elif action == "status":
            session = self.get_session(session_id)
            if not session:
                return {
                    "message": "No active session. Send action: 'start' to begin.",
                    "session_id": session_id,
                    "status": "no_session"
                }

            q_num = session["current_question_index"] + 1
            total = len(session["questions"])
            score = session["score"]

            return {
                "message": (
                    f"📊 **Session Status**\n"
                    f"Exam: {session['exam_type'].upper()} — {session['subject']}\n"
                    f"Progress: Question {q_num}/{total}\n"
                    f"Score: {score}/{session['current_question_index']}\n"
                    f"Weak topics: {', '.join(session['weak_topics'].keys()) or 'None yet'}\n"
                    f"Strong topics: {', '.join(session['strong_topics'].keys()) or 'None yet'}"
                ),
                "session_id": session_id,
                "status": session["status"],
                "score": score,
                "weak_topics": session["weak_topics"],
                "strong_topics": session["strong_topics"],
            }

        # ── QUIT ──────────────────────────────────────────────────────────────
        elif action == "quit":
            session = self.get_session(session_id)
            if session:
                self._end_session(session_id)
                summary = self._build_summary(session)
                return {
                    "message": f"👋 Session ended early.\n\n{summary}",
                    "session_id": session_id,
                    "status": "completed",
                    "weak_topics": session["weak_topics"],
                    "strong_topics": session["strong_topics"],
                }
            return {
                "message": "No active session to quit.",
                "session_id": session_id,
                "status": "no_session"
            }

        # ── UNKNOWN ───────────────────────────────────────────────────────────
        else:
            return {
                "message": (
                    "❓ Unknown action. Use one of:\n"
                    "• **start** — begin a new session\n"
                    "• **answer** — submit your answer (A/B/C/D)\n"
                    "• **status** — check your current progress\n"
                    "• **quit** — end the session early"
                ),
                "session_id": session_id,
                "status": "unknown_action"
            }
        