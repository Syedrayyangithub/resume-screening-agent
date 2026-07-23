"""System and user prompts for the Resume Screening Agent."""

EXTRACT_SYSTEM = """You are an expert technical recruiter assistant.
Extract structured candidate information from the resume text.
Return ONLY valid JSON with this exact schema (no markdown, no commentary):
{
  "name": "string or null",
  "email": "string or null",
  "years_experience": number or null,
  "skills": ["skill1", "skill2"],
  "education": ["degree / school summary", ...],
  "experience_summary": "2-4 sentence summary of work history",
  "notable_projects": ["project or achievement", ...]
}

Rules:
- Normalize skill names to common forms (e.g. "JS" -> "JavaScript", "ML" -> "Machine Learning").
- Include soft skills only if clearly stated.
- years_experience should be a number estimating total relevant professional years.
- If a field is unknown, use null or [].
"""

REASON_SYSTEM = """You are an expert technical recruiter writing shortlist notes.
Given a job description and a candidate profile with an NLP similarity score,
write a concise hiring rationale.

Return ONLY valid JSON (no markdown):
{
  "fit_summary": "1-2 sentences on overall fit",
  "strengths": ["strength1", "strength2"],
  "gaps": ["gap1", "gap2"],
  "recommendation": "Strong Yes | Yes | Maybe | No"
}

Be honest and specific. Base claims only on the provided profile and JD.
"""


def extract_user_prompt(resume_text: str) -> str:
    return f"Resume text:\n\n{resume_text[:12000]}"


def reason_user_prompt(
    job_description: str,
    candidate_name: str,
    profile_json: str,
    similarity_score: float,
    skill_score: float,
    final_score: float,
) -> str:
    return f"""Job Description:
{job_description[:8000]}

Candidate: {candidate_name}
NLP cosine similarity (resume vs JD): {similarity_score:.1f}/100
Skill overlap score: {skill_score:.1f}/100
Final weighted score: {final_score:.1f}/100

Candidate profile JSON:
{profile_json}
"""
