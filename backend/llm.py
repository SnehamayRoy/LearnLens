"""
llm.py — All Gemini API calls
- generate_study_guide()   → summary, key points, topics
- generate_quiz()          → MCQ questions with explanations
- chat_with_context()      → RAG-grounded QA
- find_resources()         → web resource recommendations
"""
import base64
import json
import mimetypes
import os
import re
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def _parse_json(raw: str) -> Any:
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if match:
        return json.loads(match.group(1))
    return json.loads(cleaned)


def _extract_text(payload: Dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {payload}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if "text" in part).strip()
    if not text:
        raise RuntimeError(f"Gemini returned no text: {payload}")
    return text


def _call(parts: List[Dict[str, Any]], system: str, max_tokens: int = 2000, temperature: float = 0.2) -> str:
    response = requests.post(
        API_URL,
        params={"key": GEMINI_API_KEY},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    return _extract_text(response.json())


def _chat(messages: List[Dict[str, Any]], system: str, max_tokens: int = 900, temperature: float = 0.2) -> str:
    response = requests.post(
        API_URL,
        params={"key": GEMINI_API_KEY},
        json={
            "system_instruction": {"parts": [{"text": system}]},
            "contents": messages,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    return _extract_text(response.json())


def extract_image_text(image_path: str, source: str = "") -> str:
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return _call(
        parts=[
            {"text": f"Extract all useful study content from this image. Source: {source or 'uploaded image'}"},
            {"inline_data": {"mime_type": mime, "data": encoded}},
        ],
        system=(
            "You extract educational content from images. "
            "Read visible text, labels, formulas, and key diagram elements. "
            "Return plain text only, suitable for study notes."
        ),
        max_tokens=1200,
    )


def generate_study_guide(content: str, source: str) -> Dict:
    system = """You are an expert educator. Given source material, produce a structured study guide as a JSON object.
Return ONLY the raw JSON object.

Schema:
{
  "title": "concise descriptive title",
  "summary": "3-4 sentence educational summary",
  "keyPoints": [
    "Key point 1",
    "Key point 2",
    "Key point 3",
    "Key point 4",
    "Key point 5",
    "Key point 6"
  ],
  "topics": ["Topic 1", "Topic 2", "Topic 3", "Topic 4", "Topic 5"]
}

Rules:
- Exactly 6 keyPoints
- Exactly 5 topics
- Keep everything grounded in the provided content
- Return valid JSON only"""

    raw = _call(
        parts=[{"text": f"Source: {source}\n\nContent:\n{content[:12000]}"}],
        system=system,
        max_tokens=1500,
    )
    try:
        return _parse_json(raw)
    except Exception:
        return {
            "title": source[:80],
            "summary": "Content has been processed and is ready for study.",
            "keyPoints": ["Review the content above for key insights."],
            "topics": ["Main Topic"],
        }


def generate_quiz(content: str, topics: List[str]) -> List[Dict]:
    topics_str = ", ".join(topics) if topics else "the content"
    system = """You are an expert educator creating a quiz. Generate exactly 7 multiple-choice questions.
Return ONLY a raw JSON array.

Schema:
[
  {
    "question": "Clear question text?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "correct": 0,
    "explanation": "Detailed explanation."
  }
]

Rules:
- Exactly 7 questions
- Exactly 4 options each
- "correct" is the 0-based correct option index
- All questions must be answerable from the provided content
- Return valid JSON only"""

    raw = _call(
        parts=[{"text": f"Topics: {topics_str}\n\nContent:\n{content[:10000]}"}],
        system=system,
        max_tokens=3000,
    )
    try:
        quiz = _parse_json(raw)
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


def _fallback_quiz() -> List[Dict]:
    return [{
        "question": "What is the primary subject of this content?",
        "options": ["The main topic covered", "An unrelated subject", "A different field entirely", "None of the above"],
        "correct": 0,
        "explanation": "The content focuses on the primary topic that was ingested. Review the summary for details.",
    }]


def chat_with_context(question: str, context: str, history: List[Dict], study_guide: Dict) -> str:
    title = study_guide.get("title", "the topic")
    summary = study_guide.get("summary", "")
    topics = ", ".join(study_guide.get("topics", []))

    system = f"""You are LearnLens, an expert AI tutor helping a student learn about "{title}".

STUDY GUIDE CONTEXT:
Summary: {summary}
Core topics: {topics}

RETRIEVED DOCUMENT CHUNKS:
{context if context else "[No specific chunks retrieved — answer from general study guide context]"}

INSTRUCTIONS:
- Answer clearly and educationally
- Ground the answer in the provided chunks when possible
- If the chunks do not contain the answer, say that clearly
- Keep responses focused and concise
- Do not use markdown headings or bold formatting"""

    messages = []
    for turn in history[-6:]:
        role = "model" if turn.get("role") == "assistant" else "user"
        content = turn.get("content")
        if content:
            messages.append({"role": role, "parts": [{"text": content}]})
    messages.append({"role": "user", "parts": [{"text": question}]})
    return _chat(messages=messages, system=system, max_tokens=800)


def find_resources(title: str, topics: List[str]) -> List[Dict]:
    topics_str = ", ".join(topics[:5])
    system = """You are a research assistant. Generate a list of 6 high-quality learning resources.
Return ONLY a raw JSON array.

Schema:
[
  {
    "title": "Resource title",
    "type": "video",
    "description": "One sentence description",
    "url": "https://..."
  }
]

Rules:
- Include 2 YouTube resources, 2 encyclopedia/reference resources, 1 course, and 1 academic/reference resource
- Search/result URLs are acceptable
- Return valid JSON only"""

    raw = _call(
        parts=[{"text": f"Topic: {title}\nSubtopics: {topics_str}"}],
        system=system,
        max_tokens=1000,
    )
    try:
        resources = _parse_json(raw)
        return resources if isinstance(resources, list) else []
    except Exception:
        q = title.replace(" ", "+")
        return [
            {"title": f"{title} — YouTube search", "type": "video", "description": "Video lessons and explanations", "url": f"https://www.youtube.com/results?search_query={q}"},
            {"title": f"{title} — Wikipedia", "type": "article", "description": "Encyclopedia overview and references", "url": f"https://en.wikipedia.org/wiki/Special:Search?search={q}"},
            {"title": f"{title} — Coursera", "type": "course", "description": "Online courses from top universities", "url": f"https://www.coursera.org/search?query={q}"},
        ]
