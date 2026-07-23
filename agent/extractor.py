"""Extract structured candidate profiles from resume text."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from agent import llm, prompts


@dataclass
class CandidateProfile:
    name: str | None
    email: str | None
    years_experience: float | None
    skills: list[str] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    experience_summary: str = ""
    notable_projects: list[str] = field(default_factory=list)
    source_file: str = ""
    raw_text: str = ""
    extraction_method: str = "heuristic"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Keep raw_text out of ranking JSON to reduce size; callers can include it if needed
        return data


def extract_profile(resume_text: str, source_file: str = "", *, use_llm: bool = True) -> CandidateProfile:
    """Build a CandidateProfile via LLM when available, else heuristics."""
    profile: CandidateProfile | None = None

    if use_llm and llm.is_configured():
        try:
            data = llm.chat_json(
                prompts.EXTRACT_SYSTEM,
                prompts.extract_user_prompt(resume_text),
            )
            profile = _from_llm_dict(data, resume_text, source_file)
        except Exception:
            profile = None

    if profile is None:
        profile = _heuristic_extract(resume_text, source_file)

    return profile


def _from_llm_dict(data: dict[str, Any], resume_text: str, source_file: str) -> CandidateProfile:
    skills = data.get("skills") or []
    education = data.get("education") or []
    projects = data.get("notable_projects") or []
    years = data.get("years_experience")
    try:
        years_val = float(years) if years is not None else None
    except (TypeError, ValueError):
        years_val = None

    return CandidateProfile(
        name=_as_str_or_none(data.get("name")) or _guess_name(resume_text, source_file),
        email=_as_str_or_none(data.get("email")) or _find_email(resume_text),
        years_experience=years_val,
        skills=[str(s).strip() for s in skills if str(s).strip()],
        education=[str(e).strip() for e in education if str(e).strip()],
        experience_summary=str(data.get("experience_summary") or "").strip(),
        notable_projects=[str(p).strip() for p in projects if str(p).strip()],
        source_file=source_file,
        raw_text=resume_text,
        extraction_method="llm",
    )


def _heuristic_extract(resume_text: str, source_file: str) -> CandidateProfile:
    skills = _find_skills(resume_text)
    return CandidateProfile(
        name=_guess_name(resume_text, source_file),
        email=_find_email(resume_text),
        years_experience=_guess_years(resume_text),
        skills=skills,
        education=_find_education(resume_text),
        experience_summary=_first_paragraph(resume_text),
        notable_projects=[],
        source_file=source_file,
        raw_text=resume_text,
        extraction_method="heuristic",
    )


def _as_str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _guess_name(text: str, source_file: str) -> str:
    for line in text.splitlines()[:8]:
        clean = line.strip()
        if not clean or "@" in clean or "http" in clean.lower():
            continue
        if re.search(r"\d{3,}", clean):
            continue
        if len(clean.split()) <= 5 and len(clean) < 60:
            return clean
    stem = source_file.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
    return stem.title() if stem else "Unknown Candidate"


def _find_email(text: str) -> str | None:
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match.group(0) if match else None


def _guess_years(text: str) -> float | None:
    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:\+)?\s*years?\s+(?:of\s+)?experience",
        r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\+?\s*years?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


COMMON_SKILLS = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "Rust", "SQL",
    "HTML", "CSS", "React", "Angular", "Vue", "Node.js", "Django", "Flask", "FastAPI",
    "Spring", "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Git", "Linux",
    "Machine Learning", "Deep Learning", "NLP", "PyTorch", "TensorFlow", "scikit-learn",
    "Pandas", "NumPy", "Spark", "Hadoop", "Airflow", "Kafka", "PostgreSQL", "MySQL",
    "MongoDB", "Redis", "REST", "GraphQL", "CI/CD", "Agile", "Scrum", "Jira",
    "Power BI", "Tableau", "Excel", "LangChain", "OpenAI", "LLM", "RAG",
    "Data Analysis", "Data Engineering", "ETL", "MLOps", "Prompt Engineering",
]


def _find_skills(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for skill in COMMON_SKILLS:
        # Word-ish match; allow dots in Node.js etc.
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill.lower()) + r"(?![A-Za-z0-9])"
        if re.search(pattern, lower):
            found.append(skill)
    return found


def _find_education(text: str) -> list[str]:
    degrees = []
    patterns = [
        r"((?:B\.?Tech|B\.?E\.?|M\.?Tech|M\.?S\.?|MBA|B\.?Sc|M\.?Sc|Ph\.?D|Bachelor|Master)[^\n]{0,80})",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            degrees.append(match.group(1).strip(" ,;-"))
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for d in degrees:
        key = d.lower()
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique[:5]


def _first_paragraph(text: str) -> str:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if not blocks:
        return text[:400]
    return blocks[0][:500]
