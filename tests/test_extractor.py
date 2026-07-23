"""Unit tests for heuristic profile extraction."""

from __future__ import annotations

from agent.extractor import extract_profile


SAMPLE = """
Priya Example
priya.example@email.com | Bengaluru

Summary
Python NLP engineer with 2 years of experience building RAG agents.

Skills
Python, NLP, RAG, scikit-learn, Git, Docker

Experience
AI Intern — Example Labs — 2 years experience
- Built document Q&A with citations

Education
B.Tech Computer Science — Example University (2023)
M.Sc Data Science — Example University (2024)
"""


def test_heuristic_extracts_core_fields():
    profile = extract_profile(SAMPLE, source_file="priya.txt", use_llm=False)
    assert profile.extraction_method == "heuristic"
    assert profile.email == "priya.example@email.com"
    assert profile.years_experience == 2.0
    assert "Python" in profile.skills
    assert "NLP" in profile.skills
    assert any("B.Tech" in e or "Computer Science" in e for e in profile.education)
    assert profile.name is not None
