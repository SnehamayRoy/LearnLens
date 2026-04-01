"""
llm.py — All Claude API calls
- generate_study_guide()   → summary, key points, topics
- generate_quiz()          → MCQ questions with explanations
- chat_with_context()      → RAG-grounded QA
- find_resources()         → web resource recommendations
"""
import os, json, re, base64, mimetypes
from typing import List, Dict, Any

import anthropic

_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-sonnet-4-20250514"


# ── Helper: call Claude and parse JSON response ────────────────
def _call(system: str, user: str, max_tokens: int = 2000) -> str:
    msg = _client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text


def _parse_json(raw: str) -> Any:
    """Strip markdown fences and parse JSON."""
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
    # Find the outermost JSON object or array
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if match:
        return json.loads(match.group(1))
    return json.loads(cleaned)


def extract_image_text(image_path: str, source: str = "") -> str:
    """
    Use Claude vision to extract study-relevant text from an image.
    Returns plain text suitable for chunking and summarization.
    """
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    msg = _client.messages.create(
        model=MODEL,
        max_tokens=1200,
        system=(
            "You are extracting educational content from an uploaded image. "
            "Read all visible text, diagrams, labels, and formulas. "
            "Return plain text only, suitable for study notes. "
            "Do not add markdown fences."
        ),
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Extract all useful study content from this image. Source: {source or 'uploaded image'}",
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": encoded,
                        },
                    },
                ],
            }
        ],
    )
    return msg.content[0].text.strip()


# ── Study guide ────────────────────────────────────────────────
def generate_study_guide(content: str, source: str) -> Dict:
    """
    Given raw extracted content, produce a structured study guide.
    Returns: { title, summary, keyPoints, topics }
    """
    system = """You are an expert educator. Given source material, produce a structured study guide as a JSON object.
Return ONLY the raw JSON object — no markdown fences, no extra text.

Schema:
{
  "title": "concise descriptive title",
  "summary": "3-4 sentence engaging educational summary covering the core concept, its significance, and key aspects",
  "keyPoints": [
    "Key point 1 — full explanation sentence",
    "Key point 2 — full explanation sentence",
    "Key point 3 — full explanation sentence",
    "Key point 4 — full explanation sentence",
    "Key point 5 — full explanation sentence",
    "Key point 6 — full explanation sentence"
  ],
  "topics": ["Topic 1", "Topic 2", "Topic 3", "Topic 4", "Topic 5"]
}

Rules:
- Exactly 6 keyPoints, each a complete informative sentence
- Exactly 5 topics (short noun phrases)
- Summary must be grounded in the provided content
- Return ONLY valid JSON"""

    user = f"Source: {source}\n\nContent:\n{content[:12000]}"
    raw = _call(system, user, max_tokens=1500)

    try:
        return _parse_json(raw)
    except Exception:
        # Graceful fallback
        return {
            "title": source[:80],
            "summary": "Content has been processed and is ready for study.",
            "keyPoints": ["Review the content above for key insights."],
            "topics": ["Main Topic"],
        }


# ── Quiz generation ────────────────────────────────────────────
def generate_quiz(content: str, topics: List[str]) -> List[Dict]:
    """
    Generate 7 progressive MCQ questions grounded in the content.
    Returns list of: { question, options, correct, explanation }
    """
    topics_str = ", ".join(topics) if topics else "the content"

    system = """You are an expert educator creating a quiz. Generate exactly 7 multiple-choice questions.
Return ONLY a raw JSON array — no markdown, no extra text.

Schema:
[
  {
    "question": "Clear question text?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "correct": 0,
    "explanation": "Detailed explanation of why this answer is correct, what the concept means, and why other options are wrong."
  }
]

Rules:
- Exactly 7 questions with exactly 4 options each
- "correct" is the 0-based index of the correct answer
- Questions should progress from basic recall → applied understanding → analysis
- All questions must be answerable from the provided content
- Explanations must be thorough (2-3 sentences)
- Return ONLY the JSON array"""

    user = f"Topics: {topics_str}\n\nContent to base questions on:\n{content[:10000]}"
    raw = _call(system, user, max_tokens=3000)

    try:
        quiz = _parse_json(raw)
        # Validate structure
        validated = []
        for q in quiz:
            if (
                isinstance(q, dict)
                and "question" in q
                and "options" in q
                and "correct" in q
                and "explanation" in q
                and len(q["options"]) == 4
                and isinstance(q["correct"], int)
                and 0 <= q["correct"] <= 3
            ):
                validated.append(q)
        return validated if validated else _fallback_quiz()
    except Exception:
        return _fallback_quiz()


def _fallback_quiz():
    return [{
        "question": "What is the primary subject of this content?",
        "options": ["The main topic covered", "An unrelated subject", "A different field entirely", "None of the above"],
        "correct": 0,
        "explanation": "The content focuses on the primary topic that was ingested. Please review the summary for details.",
    }]


# ── RAG-grounded chat ──────────────────────────────────────────
def chat_with_context(
    question: str,
    context: str,
    history: List[Dict],
    study_guide: Dict,
) -> str:
    """
    Answer a question using RAG-retrieved context.
    `history` is list of {role, content} dicts (last N turns).
    """
    title = study_guide.get("title", "the topic")
    summary = study_guide.get("summary", "")
    topics = ", ".join(study_guide.get("topics", []))

    system = f"""You are LearnLens, an expert AI tutor helping a student learn about "{title}".

STUDY GUIDE CONTEXT:
Summary: {summary}
Core topics: {topics}

RETRIEVED DOCUMENT CHUNKS (most relevant to this question):
{context if context else "[No specific chunks retrieved — answer from general study guide context]"}

INSTRUCTIONS:
- Answer the student's question clearly and educationally
- Ground your answer in the provided document chunks when possible
- If the chunks don't contain the answer, use your general knowledge but note it
- Use concrete examples and analogies
- Keep responses focused (2-4 paragraphs)
- Do not use markdown formatting symbols like ** or # in your response"""

    messages = []
    # Include recent conversation history
    for turn in history[-6:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})

    # Add current question
    messages.append({"role": "user", "content": question})

    msg = _client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=system,
        messages=messages,
    )
    return msg.content[0].text


# ── Resource discovery ─────────────────────────────────────────
def find_resources(title: str, topics: List[str]) -> List[Dict]:
    """
    Ask Claude to generate realistic, relevant learning resource links.
    In production you'd swap this for SerpAPI / Tavily / YouTube Data API.
    """
    topics_str = ", ".join(topics[:5])

    system = """You are a research assistant. Generate a list of 6 high-quality learning resources.
Return ONLY a raw JSON array — no markdown, no extra text.

Schema:
[
  {
    "title": "Resource title",
    "type": "video",
    "description": "One sentence describing what this covers",
    "url": "https://..."
  }
]

Rules:
- Include: 2 YouTube videos, 2 Wikipedia/encyclopedia articles, 1 Coursera/edX course, 1 academic/reference resource
- For YouTube URLs use: https://www.youtube.com/results?search_query=ENCODED+QUERY
- For Wikipedia: https://en.wikipedia.org/wiki/Topic_Name
- For Coursera: https://www.coursera.org/search?query=topic
- URLs must be real, working URL patterns (search pages are fine)
- Return ONLY the JSON array"""

    user = f"Topic: {title}\nSubtopics: {topics_str}"
    raw = _call(system, user, max_tokens=1000)

    try:
        resources = _parse_json(raw)
        return resources if isinstance(resources, list) else []
    except Exception:
        # Return sensible fallback resources
        q = title.replace(" ", "+")
        return [
            {"title": f"{title} — YouTube search", "type": "video",
             "description": "Video lessons and explanations", "url": f"https://www.youtube.com/results?search_query={q}"},
            {"title": f"{title} — Wikipedia", "type": "article",
             "description": "Encyclopedia overview and references", "url": f"https://en.wikipedia.org/wiki/Special:Search?search={q}"},
            {"title": f"{title} — Coursera", "type": "course",
             "description": "Online courses from top universities", "url": f"https://www.coursera.org/search?query={q}"},
        ]
