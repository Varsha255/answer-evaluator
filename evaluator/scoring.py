"""
Scoring engine.

Combines:
  1. Semantic similarity (BERT embeddings, cosine similarity) -- 70% weight
  2. Keyword coverage (does the student's answer mention the key terms
     present in the model answer?) -- 30% weight

The blend keeps the system robust: pure embedding similarity can be
fooled by short, vague-but-on-topic answers, while pure keyword
matching can be fooled by keyword-stuffing. Combining both mirrors how
a human grader checks both "did they understand the concept" and
"did they cover the required points".
"""

from .preprocessing import extract_keywords, preprocess
from .embeddings import semantic_similarity

SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3


def _keyword_coverage(model_answer: str, student_answer: str):
    model_keywords = extract_keywords(model_answer, top_n=15)
    if not model_keywords:
        return 1.0, [], []

    student_tokens = set(preprocess(student_answer))
    matched = [kw for kw in model_keywords if kw in student_tokens]
    missing = [kw for kw in model_keywords if kw not in student_tokens]
    coverage = len(matched) / len(model_keywords)
    return coverage, matched, missing


def _feedback_label(pct: float) -> str:
    if pct >= 90:
        return "Excellent"
    if pct >= 75:
        return "Good"
    if pct >= 55:
        return "Satisfactory"
    if pct >= 35:
        return "Needs Improvement"
    return "Poor"


def _length_note(student_answer: str, model_answer: str):
    s_len = len(student_answer.split())
    m_len = len(model_answer.split())
    if m_len == 0:
        return None
    ratio = s_len / m_len
    if s_len < 4:
        return "Answer is very short -- add more supporting detail."
    if ratio < 0.3:
        return "Answer looks underdeveloped compared to the expected depth."
    return None


def evaluate_answer(question: str, model_answer: str, student_answer: str, max_marks: float = 10.0):
    """Run the full evaluation pipeline and return a structured result."""
    model_answer = (model_answer or "").strip()
    student_answer = (student_answer or "").strip()

    if not student_answer:
        return {
            "semantic_similarity_pct": 0.0,
            "keyword_coverage_pct": 0.0,
            "matched_keywords": [],
            "missing_keywords": extract_keywords(model_answer, top_n=15),
            "final_score": 0.0,
            "max_marks": max_marks,
            "percentage": 0.0,
            "grade_label": "Poor",
            "engine": "n/a",
            "notes": ["No answer was submitted."],
        }

    sem_score, engine = semantic_similarity(model_answer, student_answer)
    kw_coverage, matched, missing = _keyword_coverage(model_answer, student_answer)

    blended = (SEMANTIC_WEIGHT * sem_score) + (KEYWORD_WEIGHT * kw_coverage)
    blended = max(0.0, min(1.0, blended))

    final_score = round(blended * max_marks, 2)
    percentage = round(blended * 100, 1)

    notes = []
    length_note = _length_note(student_answer, model_answer)
    if length_note:
        notes.append(length_note)
    if missing:
        notes.append("Missing key terms: " + ", ".join(missing[:6]))

    return {
        "semantic_similarity_pct": round(sem_score * 100, 1),
        "keyword_coverage_pct": round(kw_coverage * 100, 1),
        "matched_keywords": matched,
        "missing_keywords": missing,
        "final_score": final_score,
        "max_marks": max_marks,
        "percentage": percentage,
        "grade_label": _feedback_label(percentage),
        "engine": engine,
        "notes": notes,
    }
