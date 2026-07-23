"""Unit tests for hybrid NLP scoring."""

from __future__ import annotations

from agent.extractor import CandidateProfile
from agent.scorer import (
    WEIGHT_EXPERIENCE,
    WEIGHT_SIMILARITY,
    WEIGHT_SKILLS,
    compute_experience_score,
    compute_similarity,
    compute_skill_score,
    extract_jd_skills,
    required_years_from_jd,
    score_candidate,
)


def test_weights_sum_to_one():
    assert abs(WEIGHT_SIMILARITY + WEIGHT_SKILLS + WEIGHT_EXPERIENCE - 1.0) < 1e-9


def test_extract_jd_skills_finds_keywords():
    jd = "Looking for Python, NLP, RAG, Docker, and scikit-learn experience."
    skills = extract_jd_skills(jd)
    assert "Python" in skills
    assert "NLP" in skills
    assert "RAG" in skills
    assert "Docker" in skills


def test_required_years_from_jd():
    assert required_years_from_jd("at least 2 years of experience") == 2.0
    assert required_years_from_jd("minimum of 3 years") == 3.0
    assert required_years_from_jd("No years mentioned here") is None


def test_skill_overlap_perfect_and_none():
    jd_skills = ["Python", "NLP", "Docker"]
    perfect, matched, missing = compute_skill_score(jd_skills, ["Python", "NLP", "Docker", "Git"])
    assert perfect == 100.0
    assert set(matched) == set(jd_skills)
    assert missing == []

    zero, matched0, missing0 = compute_skill_score(jd_skills, ["Java", "Spring"])
    assert zero == 0.0
    assert matched0 == []
    assert set(missing0) == set(jd_skills)


def test_experience_score_meets_and_below():
    assert compute_experience_score(2.0, 3.0) >= 85.0
    assert compute_experience_score(2.0, 1.0) < 85.0
    assert compute_experience_score(None, 5.0) == 70.0


def test_similarity_higher_for_related_text():
    jd = "Python NLP agent RAG TF-IDF resume screening machine learning"
    related = "Built a Python NLP resume screening agent using TF-IDF and RAG"
    unrelated = "Expert in plumbing, carpentry, and residential renovations"
    assert compute_similarity(jd, related) > compute_similarity(jd, unrelated)


def test_score_candidate_ranks_better_profile_higher():
    jd = (
        "Junior AI Research Associate. Required skills: Python, NLP, RAG, "
        "scikit-learn, LLM, Git. 1 years experience preferred."
    )
    strong = CandidateProfile(
        name="Strong",
        email="s@example.com",
        years_experience=2.0,
        skills=["Python", "NLP", "RAG", "scikit-learn", "LLM", "Git"],
        education=["B.Tech CS"],
        experience_summary="Built LLM agents and NLP pipelines",
        raw_text=(
            "Strong candidate. Python NLP RAG scikit-learn LLM Git. "
            "Built resume screening and research agents with TF-IDF."
        ),
        source_file="strong.txt",
    )
    weak = CandidateProfile(
        name="Weak",
        email="w@example.com",
        years_experience=0.0,
        skills=["Excel"],
        education=["BCA"],
        experience_summary="Manual reporting",
        raw_text="Weak candidate. Excel spreadsheets and office admin work only.",
        source_file="weak.txt",
    )
    strong_score = score_candidate(jd, strong)
    weak_score = score_candidate(jd, weak)
    assert strong_score.final_score > weak_score.final_score
    assert "Python" in strong_score.matched_skills
