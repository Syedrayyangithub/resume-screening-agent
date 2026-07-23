# Scoring Method

This note explains how the Resume Screening Agent computes relevance scores.

## Goal

Produce a **reproducible, explainable** 0–100 score for each resume against a job description, then rank candidates. The LLM is used for **structure + narrative**, not as the sole source of the number.

## Pipeline

```
Resume file ──► parse text ──► extract profile (skills / years / education)
                                      │
Job description ──────────────────────┼──► hybrid NLP score ──► optional LLM rationale
                                      │
                                      └──► ranked JSON + CSV
```

## Final score formula

```
final_score =
    0.50 * similarity_score
  + 0.35 * skill_score
  + 0.15 * experience_score
```

All component scores are on a **0–100** scale.

### 1. Similarity score (50%) — TF-IDF cosine

1. Build a `TfidfVectorizer` on the pair `(job_description, resume_text)`
2. Settings: English stop words, unigrams + bigrams, max 5000 features
3. Compute cosine similarity between the two vectors
4. Apply a monotonic square-root stretch: `score = sqrt(cosine) * 100`

With only two documents, raw cosine is often ~0.05–0.25. The stretch keeps the same ordering while making shortlist numbers easier to read.

**Why TF-IDF?**  
It rewards shared distinctive terms between JD and resume without needing a paid embedding API. Reviewers can re-run and get the same number.

### 2. Skill score (35%) — overlap against JD skills

1. Detect skills in the JD using a shared vocabulary (Python, NLP, RAG, Docker, …)
2. Detect skills in the candidate profile (LLM extraction preferred; keyword scan fallback)
3. Score = `(matched_skills / jd_skills) * 100`

Also stored for transparency:

- `matched_skills`
- `missing_skills`

### 3. Experience score (15%) — years fit

1. Parse a required-years hint from the JD (e.g. “0–2 years”, “at least 2 years”)
2. Compare to candidate `years_experience`
3. If candidate meets/exceeds requirement → high score (≈85–100)
4. If below → scaled down proportionally
5. If either side is unknown → neutral **70** (avoid punishing missing data too harshly)

## LLM role

When `GROQ_API_KEY` is set:

| Step | LLM used? | Purpose |
|------|-----------|---------|
| Parse PDF/DOCX/TXT | No | Deterministic libraries |
| Extract name/skills/education | Yes | Structured JSON profile |
| Numeric scoring | No | sklearn + rules above |
| Strengths / gaps / recommendation | Yes | Recruiter-style shortlist note |

Without an API key, extraction + rationale fall back to heuristics so the demo still runs.

## Why not “just ask the LLM to score”?

Pure LLM scoring is hard to reproduce, easy to bias, and weaker for the challenge rubric item on **NLP similarity method**. A hybrid approach shows:

- real NLP computation (TF-IDF cosine)
- clear feature design (skills + experience)
- LLM value where it shines (language understanding / writing)

## Known failure cases

- **Scanned PDFs** with no text layer → empty parse (need OCR)
- **Unlisted skills** (niche libraries) → missed unless LLM extraction catches them
- **Inflated resumes** → similarity can rise without true capability
- **Overqualified candidates** (e.g. 8 years DL research) may still score mid/high on topical overlap even if role fit is poor — experience weight is intentionally small for a junior JD
- **Bigrams/stop words** can undervalue short resumes that list skills without narrative

## What I'd change next

1. Add embedding cosine (e.g. `all-MiniLM-L6-v2`) and report both TF-IDF and embedding ranks
2. Learn weights from a labeled shortlist instead of fixed 50/35/15
3. Add a calibration set of expected orderings for regression testing
