"""Hybrid NLP scoring: TF-IDF cosine similarity + skill overlap + experience fit."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agent.extractor import CandidateProfile


# Weights for final score (must sum to 1.0)
WEIGHT_SIMILARITY = 0.50
WEIGHT_SKILLS = 0.35
WEIGHT_EXPERIENCE = 0.15


@dataclass
class ScoreBreakdown:
    similarity_score: float
    skill_score: float
    experience_score: float
    final_score: float
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    jd_skills: list[str] = field(default_factory=list)


def extract_jd_skills(job_description: str) -> list[str]:
    """Pull likely required skills from a JD using the shared skill vocabulary + section cues."""
    from agent.extractor import COMMON_SKILLS

    lower = job_description.lower()
    found: list[str] = []
    for skill in COMMON_SKILLS:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill.lower()) + r"(?![A-Za-z0-9])"
        if re.search(pattern, lower):
            found.append(skill)
    return found


def required_years_from_jd(job_description: str) -> float | None:
    patterns = [
        r"(\d+)\+?\s*(?:-|to)?\s*\d*\s*years?\s+(?:of\s+)?experience",
        r"minimum\s+(?:of\s+)?(\d+)\s*years?",
        r"at\s+least\s+(\d+)\s*years?",
    ]
    for pattern in patterns:
        match = re.search(pattern, job_description, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def compute_similarity(job_description: str, resume_text: str) -> float:
    """TF-IDF cosine similarity mapped to a readable 0–100 band.

    With only two documents, raw cosine values are often small (~0.05–0.25).
    We keep rank order by applying a monotonic square-root stretch so scores
    are easier to interpret in shortlists without changing who ranks above whom
    for a fixed JD.
    """
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform([job_description, resume_text])
    sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    sim = max(0.0, min(1.0, sim))
    stretched = (sim ** 0.5) * 100.0
    return round(stretched, 2)


def compute_skill_score(
    jd_skills: list[str],
    candidate_skills: list[str],
) -> tuple[float, list[str], list[str]]:
    """Jaccard-style overlap against JD skills, scaled to 0–100."""
    if not jd_skills:
        return 50.0, [], []

    jd_set = {s.lower(): s for s in jd_skills}
    cand_set = {s.lower() for s in candidate_skills}

    matched = [jd_set[k] for k in jd_set if k in cand_set]
    missing = [jd_set[k] for k in jd_set if k not in cand_set]

    score = (len(matched) / len(jd_set)) * 100.0
    return round(score, 2), matched, missing


def compute_experience_score(
    required_years: float | None,
    candidate_years: float | None,
) -> float:
    """Score experience fit. Neutral 70 if either side is unknown."""
    if required_years is None or candidate_years is None:
        return 70.0
    if candidate_years >= required_years:
        # Mild bonus for extra experience, capped
        bonus = min(15.0, (candidate_years - required_years) * 3.0)
        return round(min(100.0, 85.0 + bonus), 2)
    # Linear penalty below requirement
    ratio = candidate_years / required_years if required_years else 0
    return round(max(0.0, ratio * 85.0), 2)


def score_candidate(
    job_description: str,
    profile: CandidateProfile,
    *,
    jd_skills: list[str] | None = None,
    required_years: float | None = None,
) -> ScoreBreakdown:
    jd_skills = jd_skills if jd_skills is not None else extract_jd_skills(job_description)
    if required_years is None:
        required_years = required_years_from_jd(job_description)

    similarity = compute_similarity(job_description, profile.raw_text)
    skill_score, matched, missing = compute_skill_score(jd_skills, profile.skills)
    exp_score = compute_experience_score(required_years, profile.years_experience)

    final = (
        WEIGHT_SIMILARITY * similarity
        + WEIGHT_SKILLS * skill_score
        + WEIGHT_EXPERIENCE * exp_score
    )

    return ScoreBreakdown(
        similarity_score=similarity,
        skill_score=skill_score,
        experience_score=exp_score,
        final_score=round(final, 2),
        matched_skills=matched,
        missing_skills=missing,
        jd_skills=jd_skills,
    )


def breakdown_to_dict(b: ScoreBreakdown) -> dict[str, Any]:
    return {
        "similarity_score": b.similarity_score,
        "skill_score": b.skill_score,
        "experience_score": b.experience_score,
        "final_score": b.final_score,
        "matched_skills": b.matched_skills,
        "missing_skills": b.missing_skills,
        "weights": {
            "similarity": WEIGHT_SIMILARITY,
            "skills": WEIGHT_SKILLS,
            "experience": WEIGHT_EXPERIENCE,
        },
    }
