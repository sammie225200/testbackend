# agent.py - Fixed history tracking (word numbers) + all previous fixes

import re
from typing import List, Dict, Any, Optional
from openai import OpenAI
from config import config
from datetime import datetime


# Map word numbers to digits for history recall
WORD_TO_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
}


class AdmissionAgent:
    """Handles user queries about admissions with conversation memory"""

    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.conversations = {}

        # Meta questions that DON'T need RAG or web search
        self.meta_question_patterns = [
            r"what (was|is|were) my last (\d+|one|two|three|four|five|six|seven|eight|nine|ten) (message|question|chat)",
            r"what (was|is|were) my last (message|question|chat)",
            r"what (was|is|were) my (previous|past|earlier) (messages|questions|chats)",
            r"what did i (just )?(ask|say)",
            r"can you (remember|recall) (what )?i (just )?(said|asked)",
            r"what (was|is) (the )?(last )?(conversation|chat) (about)",
            r"what have we (been )?(talking about|discussed)",
            r"tell me what i (asked|said) (before|earlier|previously)",
            r"show me my (previous|past|last) (messages|questions)",
            r"who (are|is) you",
            r"what (can|are) you (do|help with)",
            r"how (do|can) i (use|talk to) you",
            r"tell me about yourself",
            r"what is your (name|purpose|function)",
            r"thank you|thanks|goodbye|bye"
        ]

        # Opinion/ranking queries that need web search
        self.opinion_keywords = [
            "best", "top", "ranked", "ranking", "worst", "most popular",
            "recommended", "which is better", "compare", "number one",
            "leading", "prestigious", "reputable"
        ]

        self.faculty_keywords = {
            "medical": ["medicine", "doctor", "nurse", "pharmacy", "dentistry", "med lab"],
            "engineering": ["engineer", "civil", "mechanical", "electrical", "computer eng"],
            "law": ["law", "legal", "llb", "barrister"],
            "sciences": ["physics", "chemistry", "biology", "mathematics", "science", "computer science"],
            "arts": ["arts", "history", "english", "literature", "philosophy"],
            "social-sciences": ["economics", "sociology", "psychology", "political"],
            "agriculture": ["agric", "farming", "soil", "crop"],
            "education": ["education", "teaching", "b.ed", "ncerd"],
            "administration": ["business", "admin", "management", "accounting"]
        }

        # All keywords that should trigger a web search
        self.dynamic_keywords = [
            # Time-sensitive JAMB info
            "cutoff", "cut off", "cut-off", "post utme", "post-utme",
            "2024", "2025", "2026", "current", "latest", "today",
            "news", "announcement", "update", "recently", "new",
            "date", "when", "next", "upcoming", "registration",
            "deadline", "closing date", "opening", "start",
            "closing", "begin", "schedule", "calendar",
            "jamb date", "exam date", "registration date",
            "result", "results", "release", "check result",

            # Scholarships & financial aid
            "scholarship", "scholarships", "bursary", "bursaries",
            "grant", "grants", "financial aid", "award", "awards",
            "funded", "funding", "sponsor", "sponsored",
            "tetfund", "ptdf", "nlng", "nnpc scholarship",
            "commonwealth", "chevening", "fulbright",

            # Screening / Post-JAMB
            "screening", "post jamb", "supplementary", "direct entry",
            "o'level verification", "credential", "credentials",
            "pre-degree", "remedial", "foundation",
            "acceptance fee", "school fees", "tuition",

            # Admission status
            "admission list", "first batch", "second batch", "third batch",
            "merit list", "admission status", "admitted", "offered admission",
            "provisional admission", "admission letter",

            # JAMB operations
            "caps", "jamb caps", "accept admission", "reject admission",
            "change course", "change institution", "jamb profile",
            "regularization", "mock exam", "jamb mock",
        ]

    # -------------------------------------------------------------------------
    # Conversation memory helpers
    # -------------------------------------------------------------------------

    def _get_conversation(self, session_id: str) -> List[Dict]:
        if session_id not in self.conversations:
            self.conversations[session_id] = []
        return self.conversations[session_id]

    def _add_to_conversation(self, session_id: str, role: str, message: str):
        conv = self._get_conversation(session_id)
        conv.append({
            "role": role,
            "message": message,
            "timestamp": datetime.now().isoformat()
        })
        if len(conv) > 20:  # Keep last 20 entries (10 exchanges)
            self.conversations[session_id] = conv[-20:]

    def _extract_requested_count(self, query: str) -> int:
        """
        Extract how many messages the user is asking for.
        Handles both digit forms ("3") and word forms ("three").
        Defaults to 1 if nothing found.
        """
        query_lower = query.lower()

        # Check for word numbers first (e.g. "last three messages")
        for word, num in WORD_TO_NUM.items():
            if re.search(rf'\blast\s+{word}\b', query_lower):
                return num

        # Check for digit numbers (e.g. "last 3 messages")
        match = re.search(r'\blast\s+(\d+)\b', query_lower)
        if match:
            return int(match.group(1))

        return 1

    # -------------------------------------------------------------------------
    # Query classification helpers
    # -------------------------------------------------------------------------

    def _is_meta_question(self, query: str) -> bool:
        query_lower = query.lower().strip()
        for pattern in self.meta_question_patterns:
            if re.search(pattern, query_lower):
                return True
        return False

    def _is_opinion_or_ranking_query(self, query: str) -> bool:
        return any(keyword in query.lower() for keyword in self.opinion_keywords)

    def needs_web_search(self, query: str) -> bool:
        """Return True when the query needs live internet data."""
        query_lower = query.lower()

        date_patterns = [
            r"when (is|will|does)",
            r"next (jamb|exam|registration|screening)",
            r"date of",
            r"what (is|are) the (date|deadline)",
            r"is (there|any) (scholarship|screening|admission)",
            r"how (do|can) i (apply|check|get)",
            r"are there (any )?(ongoing|available|current)",
        ]

        keyword_match = any(keyword in query_lower for keyword in self.dynamic_keywords)
        pattern_match = any(re.search(pattern, query_lower) for pattern in date_patterns)
        opinion_match = self._is_opinion_or_ranking_query(query_lower)

        return keyword_match or pattern_match or opinion_match

    def _context_is_relevant(self, query: str, context: str) -> bool:
        """Basic check: does the retrieved context actually address the query?"""
        if not context or len(context.strip()) < 100:
            return False
        query_words = set(re.findall(r'\b\w{4,}\b', query.lower()))
        context_lower = context.lower()
        matches = sum(1 for word in query_words if word in context_lower)
        return matches >= 2

    # -------------------------------------------------------------------------
    # Meta-question handler
    # -------------------------------------------------------------------------

    def _handle_meta_question(self, query: str, session_id: str, user_profile: Dict = None) -> Dict[str, Any]:
        """Handle questions about the conversation itself — no RAG, no web search."""
        conv = self._get_conversation(session_id)
        query_lower = query.lower()

        # All user messages in the conversation so far (most recent first)
        user_messages = [msg for msg in reversed(conv) if msg["role"] == "user"]

        # ── History recall ──────────────────────────────────────────────────
        is_history_query = any(re.search(p, query_lower) for p in [
            r"last (\d+|one|two|three|four|five|six|seven|eight|nine|ten) (message|question|chat)",
            r"last (message|question|chat)",
            r"(previous|past|earlier) (messages|questions|chats)",
            r"what did i (just )?(ask|say)",
            r"what have we (been )?(talking about|discussed)",
            r"tell me what i (asked|said)",
            r"show me my (previous|past|last)",
        ])

        if is_history_query:
            num_requested = self._extract_requested_count(query)

            # Exclude the current "what were my last X messages" query itself
            # (it was already added to conv before this handler was called)
            # So user_messages[0] is the current query — skip it
            previous_messages = user_messages[1:]  # skip the current meta-query

            if not previous_messages:
                response = (
                    "You haven't asked me anything before this! "
                    "Feel free to ask about admissions, courses, scholarships, or cut-off marks."
                )
            elif len(previous_messages) == 0:
                response = "This is our first real exchange — no previous messages to show yet!"
            else:
                available = previous_messages[:num_requested]
                actual_count = len(available)

                if actual_count < num_requested:
                    response = (
                        f"I only have {actual_count} previous message{'s' if actual_count != 1 else ''} "
                        f"from you (you asked for {num_requested}):\n\n"
                    )
                else:
                    response = (
                        f"Your last {actual_count} message{'s' if actual_count != 1 else ''}:\n\n"
                    )

                for i, msg in enumerate(available, 1):
                    response += f"{i}. \"{msg['message']}\"\n"

                response += "\nHow can I help you further?"

        # ── Identity / capability questions ────────────────────────────────
        elif re.search(r"who are you|your name|tell me about yourself", query_lower):
            response = (
                "I'm your EduGuide Admission Assistant! I help Nigerian students navigate "
                "university admissions — from JAMB requirements and course selection to "
                "scholarships and screening procedures. What would you like to know?"
            )
        elif re.search(r"what can you do|how (can|do) i use you", query_lower):
            response = (
                "I can help you with:\n"
                "• Course & O'Level subject requirements from the JAMB brochure\n"
                "• JAMB subject combinations for any course\n"
                "• University cut-off marks (current year)\n"
                "• Ongoing scholarships and financial aid opportunities\n"
                "• Post-JAMB screening procedures and dates\n"
                "• Admission lists and CAPS updates\n"
                "• JAMB registration dates and exam schedules\n\n"
                "Just ask me anything!"
            )
        elif re.search(r"thank you|thanks", query_lower):
            response = "You're welcome! Best of luck with your admission journey!"
        elif re.search(r"goodbye|bye", query_lower):
            response = "Goodbye! Feel free to come back anytime you need help!"
        else:
            response = (
                "I'm here to help with admissions! Ask about course requirements, "
                "scholarships, screening, cut-off marks, or anything JAMB-related."
            )

        if user_profile and user_profile.get("jamb_score") and user_profile["jamb_score"] > 0:
            response += (
                f" (Your JAMB score of {user_profile['jamb_score']} is noted — "
                "I'll factor that in when relevant!)"
            )

        return {
            "message": response,
            "sources": [],
            "suggested_questions": [
                "What are the requirements for Medicine?",
                "Are there any ongoing scholarships for Nigerian students?",
                "When is post-JAMB screening for UNILAG?",
                "What's the current cut-off mark for Engineering?"
            ]
        }

    # -------------------------------------------------------------------------
    # Faculty detection
    # -------------------------------------------------------------------------

    def detect_faculty(self, query: str) -> str:
        query_lower = query.lower()
        for faculty, keywords in self.faculty_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                return faculty
        return None

    # -------------------------------------------------------------------------
    # Web search
    # -------------------------------------------------------------------------

    def search_web(self, query: str) -> List[Dict]:
        """Search the web for live / current information."""
        if not config.is_tavily_ready():
            print("⚠️ Tavily API key not set. Web search disabled.")
            return []

        try:
            from tavily import TavilyClient
            tavily = TavilyClient(api_key=config.TAVILY_API_KEY)

            query_lower = query.lower()
            if any(w in query_lower for w in ["scholarship", "bursary", "grant", "award", "funded"]):
                enhanced_query = f"{query} Nigeria students 2025 application"
            elif any(w in query_lower for w in ["screening", "post utme", "post jamb"]):
                enhanced_query = f"{query} Nigeria university 2025 date venue"
            elif any(w in query_lower for w in ["admission list", "caps", "admitted"]):
                enhanced_query = f"{query} Nigeria JAMB CAPS 2025"
            else:
                enhanced_query = f"{query} Nigeria JAMB admission 2025"

            print(f"🔍 Searching web for: {enhanced_query}")

            response = tavily.search(
                query=enhanced_query,
                search_depth="advanced",
                max_results=5,
                include_domains=[
                    "jamb.gov.ng",
                    "edu.ng",
                    "nuc.edu.ng",
                    "punchng.com",
                    "vanguardngr.com",
                    "premiumtimesng.com",
                    "guardian.ng",
                    "dailypost.ng",
                    "scholarshipregion.com",
                    "opportunitiesforafricans.com",
                ]
            )

            results = response.get("results", [])
            print(f"✅ Found {len(results)} web results")
            return results

        except Exception as e:
            print(f"❌ Web search error: {e}")
            return []

    # -------------------------------------------------------------------------
    # Response generation
    # -------------------------------------------------------------------------

    def generate_response(
        self,
        query: str,
        context: str,
        has_web_results: bool = False,
        context_is_relevant: bool = True
    ) -> str:
        """Generate a grounded response using OpenAI."""

        if not context_is_relevant:
            prompt = f"""You are a helpful Nigerian university admission counselor.

QUESTION: {query}

INSTRUCTIONS:
- You do NOT have specific data in your knowledge base to answer this accurately.
- Do NOT make up university names, rankings, scholarship names, scores, or any facts.
- Politely tell the user you don't have that specific information right now.
- Suggest they check jamb.gov.ng, nuc.edu.ng, or the specific university's official website.
- Mention the kind of questions you CAN help with (JAMB subject combos, O'Level requirements, course requirements).
- Keep the response friendly and under 4 sentences.

ANSWER:"""

        else:
            source_label = "LIVE WEB INFORMATION" if has_web_results else "JAMB BROCHURE INFORMATION"

            if has_web_results:
                answer_instruction = """INSTRUCTIONS:
- You have been given LIVE web search results above. READ them carefully and summarize what is relevant to the question.
- If the results mention scholarship names, organizations, eligibility criteria, deadlines, or application links — include them in your answer.
- Be specific: name the scholarships, organizations, and any key details found in the results.
- Do NOT add facts that are not in the provided results.
- If the results don't directly answer the question, say so honestly and suggest the user check jamb.gov.ng or the university's official website.
- Naturally mention the source website (e.g. "According to guardian.ng...").
- Keep response to 4-6 sentences. Be helpful and specific."""
            else:
                answer_instruction = """INSTRUCTIONS:
- Answer ONLY based on the JAMB brochure information provided above.
- Do NOT add facts, names, dates, or scores not explicitly stated in the provided information.
- If the information doesn't clearly answer the question, say so and suggest checking jamb.gov.ng.
- Do NOT speculate or guess.
- Keep response to 3-5 sentences."""

            prompt = f"""You are a helpful Nigerian university admission counselor.

{source_label}:
{context}

QUESTION: {query}

{answer_instruction}

ANSWER:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a factual and helpful Nigerian university admission counselor. "
                            "When live web results are provided, you summarize them clearly and specifically — "
                            "including scholarship names, deadlines, and application details if present in the data. "
                            "When brochure data is provided, you stick strictly to what is written. "
                            "You NEVER fabricate any information not present in the provided data. "
                            "When you lack information, you say so clearly and direct users to jamb.gov.ng or nuc.edu.ng."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=450
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"OpenAI error: {e}")
            return "I'm having trouble answering right now. Please try again."

    # -------------------------------------------------------------------------
    # Main entry point
    # -------------------------------------------------------------------------

    def process_query(self, query: str, user_profile: Dict = None, session_id: str = "default") -> Dict[str, Any]:
        """Process a user query end-to-end and return a response dict."""

        print(f"\n🤔 Processing: {query}")
        print(f"🆔 Session: {session_id}")

        # Add to history BEFORE handling so meta-questions can see the current query
        self._add_to_conversation(session_id, "user", query)

        # STEP 1: Meta question — answer from memory only
        if self._is_meta_question(query):
            print("💬 Meta question — using conversation memory only")
            response = self._handle_meta_question(query, session_id, user_profile)
            self._add_to_conversation(session_id, "assistant", response["message"])
            return response

        # STEP 2: Normal processing
        faculty = self.detect_faculty(query)
        print(f"📚 Faculty detected: {faculty}")

        needs_web = self.needs_web_search(query)
        print(f"🌐 Web search needed: {needs_web}")

        # --- Web search ---
        web_results = []
        web_text = ""
        used_web_info = False

        if needs_web:
            web_results = self.search_web(query)
            if web_results:
                web_text = "\n\n".join([r.get("content", "") for r in web_results])
                used_web_info = True
                print(f"🌍 Web results obtained: {len(web_results)}")

        # --- Brochure search ---
        if faculty:
            brochure_results = self.vector_store.search_by_faculty(query, faculty, k=3)
            brochure_results.extend(self.vector_store.search(query, k=2))
        else:
            brochure_results = self.vector_store.search(query, k=5)

        brochure_text = "\n\n".join([r["content"] for r in brochure_results])
        print(f"📖 Brochure chunks retrieved: {len(brochure_results)}")

        # --- Build context (web takes priority) ---
        if used_web_info:
            context = f"LIVE WEB INFORMATION (from {web_results[0].get('url', 'web')}):\n{web_text}"
            if brochure_text:
                context += f"\n\nJAMB BROCHURE INFO (supplementary):\n{brochure_text}"
        else:
            context = f"JAMB BROCHURE INFO:\n{brochure_text}"

        # --- Relevance check to prevent hallucination ---
        context_relevant = self._context_is_relevant(query, context)
        if self._is_opinion_or_ranking_query(query) and not used_web_info:
            print("⚠️ Ranking query with no web results — marking context irrelevant")
            context_relevant = False

        print(f"📊 Context relevant: {context_relevant}")

        # --- Generate response ---
        response_text = self.generate_response(
            query, context,
            has_web_results=used_web_info,
            context_is_relevant=context_relevant
        )

        # --- Score-based personalization ---
        if (
            context_relevant
            and user_profile
            and user_profile.get("jamb_score")
            and user_profile["jamb_score"] > 0
        ):
            score = user_profile["jamb_score"]
            match = re.search(r'\b(\d{3})\b', response_text)
            if match:
                cutoff = int(match.group(1))
                if 100 <= cutoff <= 400:
                    if score >= cutoff:
                        response_text += f" ✅ With your JAMB score of {score}, you meet this cutoff!"
                    else:
                        response_text += (
                            f" ⚠️ Your JAMB score of {score} is below this cutoff — "
                            "you may need to improve."
                        )

        # --- Build sources list ---
        sources = []
        if used_web_info:
            for r in web_results[:3]:
                sources.append({
                    "title": r.get("title", "Web Source"),
                    "url": r.get("url", ""),
                    "content": r.get("content", "")[:150] + "..."
                })
        elif context_relevant and brochure_results:
            for r in brochure_results[:3]:
                faculty_name = r["metadata"].get("faculty", "general")
                sources.append({
                    "title": f"JAMB Brochure — {faculty_name.replace('-', ' ').title()}",
                    "content": r["content"][:150] + "...",
                    "source_file": r["metadata"].get("source", "")
                })

        # --- Suggested follow-up questions ---
        if used_web_info:
            suggested = [
                "Are there any ongoing scholarships for Nigerian students?",
                "When is post-JAMB screening for universities?",
                "What are the latest cut-off marks?",
                f"What are the JAMB requirements for {faculty or 'Medicine'}?"
            ]
        elif not context_relevant:
            suggested = [
                "What are the JAMB subject requirements for Computer Science?",
                "What O'Level subjects do I need for Law?",
                "Are there scholarships available for Nigerian students?",
                "What is the cut-off mark for UNILAG Medicine?"
            ]
        else:
            suggested = [
                f"What are the requirements for {faculty or 'Medicine'}?",
                "Are there scholarships I can apply for?",
                "What's the post-JAMB screening process?",
                "What's the cut-off mark for this course?"
            ]

        self._add_to_conversation(session_id, "assistant", response_text)

        return {
            "message": response_text,
            "sources": sources,
            "suggested_questions": suggested[:3]
        }