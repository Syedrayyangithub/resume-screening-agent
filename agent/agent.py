"""Orchestrates parse → extract → score → reason → rank."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent import llm, prompts
from agent.extractor import CandidateProfile, extract_profile
from agent.parser import list_resumes, parse_resume
from agent.scorer import (
    ScoreBreakdown,
    breakdown_to_dict,
    extract_jd_skills,
    required_years_from_jd,
    score_candidate,
)


@dataclass
class RankedCandidate:
    rank: int
    profile: CandidateProfile
    scores: ScoreBreakdown
    reasoning: dict[str, Any]


def load_job_description(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        raise ValueError(f"Job description is empty: {path}")
    return text


def screen_resumes(
    job_description: str,
    resume_paths: list[Path],
    *,
    use_llm: bool = True,
) -> list[RankedCandidate]:
    """Screen all resumes and return a ranked shortlist (best first)."""
    jd_skills = extract_jd_skills(job_description)
    required_years = required_years_from_jd(job_description)

    scored: list[tuple[CandidateProfile, ScoreBreakdown, dict[str, Any]]] = []

    for path in resume_paths:
        text = parse_resume(path)
        if not text:
            continue
        profile = extract_profile(text, source_file=path.name, use_llm=use_llm)
        scores = score_candidate(
            job_description,
            profile,
            jd_skills=jd_skills,
            required_years=required_years,
        )
        reasoning = _build_reasoning(job_description, profile, scores, use_llm=use_llm)
        scored.append((profile, scores, reasoning))

    scored.sort(key=lambda item: item[1].final_score, reverse=True)

    ranked: list[RankedCandidate] = []
    for idx, (profile, scores, reasoning) in enumerate(scored, start=1):
        ranked.append(
            RankedCandidate(
                rank=idx,
                profile=profile,
                scores=scores,
                reasoning=reasoning,
            )
        )
    return ranked


def screen_folder(
    jd_path: Path,
    resumes_dir: Path,
    *,
    use_llm: bool = True,
) -> list[RankedCandidate]:
    jd = load_job_description(jd_path)
    resumes = list_resumes(resumes_dir)
    if not resumes:
        raise FileNotFoundError(f"No resumes found in {resumes_dir}")
    return screen_resumes(jd, resumes, use_llm=use_llm)


def _build_reasoning(
    job_description: str,
    profile: CandidateProfile,
    scores: ScoreBreakdown,
    *,
    use_llm: bool,
) -> dict[str, Any]:
    if use_llm and llm.is_configured():
        try:
            profile_payload = {
                "name": profile.name,
                "years_experience": profile.years_experience,
                "skills": profile.skills,
                "education": profile.education,
                "experience_summary": profile.experience_summary,
                "notable_projects": profile.notable_projects,
                "matched_skills": scores.matched_skills,
                "missing_skills": scores.missing_skills,
            }
            return llm.chat_json(
                prompts.REASON_SYSTEM,
                prompts.reason_user_prompt(
                    job_description,
                    profile.name or profile.source_file,
                    json.dumps(profile_payload, indent=2),
                    scores.similarity_score,
                    scores.skill_score,
                    scores.final_score,
                ),
            )
        except Exception as exc:
            return _fallback_reasoning(profile, scores, note=f"LLM reasoning failed: {exc}")

    return _fallback_reasoning(profile, scores)


def _fallback_reasoning(
    profile: CandidateProfile,
    scores: ScoreBreakdown,
    note: str | None = None,
) -> dict[str, Any]:
    # Bands tuned for hybrid TF-IDF + skill scores (raw TF-IDF is often modest).
    if scores.final_score >= 70:
        rec = "Strong Yes"
    elif scores.final_score >= 55:
        rec = "Yes"
    elif scores.final_score >= 40:
        rec = "Maybe"
    else:
        rec = "No"

    strengths = []
    if scores.matched_skills:
        strengths.append(f"Matched skills: {', '.join(scores.matched_skills[:8])}")
    if profile.years_experience is not None:
        strengths.append(f"Reported experience: {profile.years_experience} years")
    if not strengths:
        strengths.append("Partial topical overlap with the job description")

    gaps = []
    if scores.missing_skills:
        gaps.append(f"Missing skills: {', '.join(scores.missing_skills[:8])}")
    else:
        gaps.append("No major skill gaps detected against parsed JD keywords")

    fit = (
        f"Final score {scores.final_score}/100 "
        f"(similarity {scores.similarity_score}, skills {scores.skill_score}, "
        f"experience {scores.experience_score})."
    )
    result = {
        "fit_summary": fit,
        "strengths": strengths,
        "gaps": gaps,
        "recommendation": rec,
    }
    if note:
        result["note"] = note
    return result


def ranked_to_records(ranked: list[RankedCandidate]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in ranked:
        records.append(
            {
                "rank": item.rank,
                "name": item.profile.name,
                "email": item.profile.email,
                "source_file": item.profile.source_file,
                "years_experience": item.profile.years_experience,
                "skills": item.profile.skills,
                "education": item.profile.education,
                "experience_summary": item.profile.experience_summary,
                "extraction_method": item.profile.extraction_method,
                "scores": breakdown_to_dict(item.scores),
                "reasoning": item.reasoning,
            }
        )
    return records


def save_json(records: list[dict[str, Any]], path: Path, meta: dict[str, Any] | None = None) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "meta": meta or {},
        "candidates": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_csv(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "name",
        "email",
        "source_file",
        "years_experience",
        "final_score",
        "similarity_score",
        "skill_score",
        "experience_score",
        "matched_skills",
        "missing_skills",
        "recommendation",
        "fit_summary",
        "skills",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            scores = row.get("scores") or {}
            reasoning = row.get("reasoning") or {}
            writer.writerow(
                {
                    "rank": row.get("rank"),
                    "name": row.get("name"),
                    "email": row.get("email"),
                    "source_file": row.get("source_file"),
                    "years_experience": row.get("years_experience"),
                    "final_score": scores.get("final_score"),
                    "similarity_score": scores.get("similarity_score"),
                    "skill_score": scores.get("skill_score"),
                    "experience_score": scores.get("experience_score"),
                    "matched_skills": "; ".join(scores.get("matched_skills") or []),
                    "missing_skills": "; ".join(scores.get("missing_skills") or []),
                    "recommendation": reasoning.get("recommendation"),
                    "fit_summary": reasoning.get("fit_summary"),
                    "skills": "; ".join(row.get("skills") or []),
                }
            )
