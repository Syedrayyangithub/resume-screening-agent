# Resume Screening Agent

**Rooman AI Challenge — Intermediate Agent**

Ranks a folder of resumes against a job description using hybrid NLP similarity scoring, then writes an ordered shortlist with per-candidate reasoning.

> My agent takes a **job description + a folder of resumes** and produces a **scored, ordered shortlist (JSON/CSV)** with match reasoning.

---

## What it does

1. Parses resumes in **PDF / DOCX / TXT**
2. Extracts **skills, experience, education** (LLM when configured; heuristic fallback otherwise)
3. Scores each candidate with a **hybrid NLP method** (TF-IDF cosine + skill overlap + experience fit)
4. Asks an LLM for a short **fit / strengths / gaps** note (optional)
5. Saves a ranked shortlist to **JSON** and **CSV**

Handles **13 sample resumes** out of the box (challenge requires 10+).

---

## Quick start (Windows / macOS / Linux)

### 1. Create a virtual environment

```bash
cd "AI Agent"
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API key (recommended)

1. Create a free key at [https://console.groq.com/keys](https://console.groq.com/keys)
2. Copy the example env file and paste your key:

```bash
copy .env.example .env
```

On macOS/Linux: `cp .env.example .env`

Edit `.env`:

```
GROQ_API_KEY=gsk_your_real_key_here
```

> The agent still runs **without** a key using heuristic extraction + NLP scoring. With a key you get better skill extraction and richer reasoning text.

### 4. Run the agent

```bash
python main.py
```

Outputs:

- `output/ranked_candidates.json`
- `output/ranked_candidates.csv`

### Useful flags

```bash
# Heuristic-only mode (no LLM calls)
python main.py --no-llm

# Custom JD / resumes folder
python main.py --jd data/job_description.txt --resumes data/resumes
```

### 5. Run tests (optional but recommended)

```bash
pytest -q
```

---

## Sample data included

| Path | Purpose |
|------|---------|
| `data/job_description.txt` | Junior AI Research Associate JD |
| `data/resumes/` | 13 sample resumes (TXT + 1 DOCX) |
| `samples/sample_ranked_candidates.json` | Example ranked output |
| `samples/sample_ranked_candidates.csv` | Example ranked output (CSV) |
| `SCORING.md` | Full scoring-method write-up |

---

## Scoring method (short version)

Final score (0–100):

```
final = 0.50 * TF-IDF_cosine_similarity
      + 0.35 * skill_overlap
      + 0.15 * experience_fit
```

| Signal | How it works |
|--------|----------------|
| **TF-IDF cosine** | Vectorizes JD + resume text (`1–2` grams), cosine similarity with square-root stretch to 0–100 |
| **Skill overlap** | Skills detected in JD vs candidate; matched / required × 100 |
| **Experience fit** | Compares candidate years vs years mentioned in JD |

The LLM does **not** invent the numeric score. It extracts structured fields and writes human-readable rationale on top of the NLP scores.

Details + limitations: see [`SCORING.md`](SCORING.md).

---

## Project layout

```
.
├── main.py                 # CLI entrypoint
├── agent/
│   ├── parser.py           # PDF / DOCX / TXT parsing
│   ├── extractor.py        # LLM + heuristic profile extraction
│   ├── scorer.py           # TF-IDF + skill + experience scoring
│   ├── llm.py              # Groq API wrapper
│   ├── prompts.py          # System prompts
│   └── agent.py            # Orchestration + JSON/CSV export
├── data/
│   ├── job_description.txt
│   └── resumes/            # 13 sample resumes
├── tests/                  # pytest suite (parser, scorer, e2e)
├── output/                 # Generated on each run
├── samples/                # Checked-in demo outputs
├── requirements.txt
├── .env.example
├── SCORING.md
└── README.md
```

---

## Agent-specific deliverables checklist

- [x] Job Description (`data/job_description.txt`)
- [x] Folder of sample resumes (`data/resumes/`, 13 files)
- [x] Ranked output CSV/JSON (`output/` after run; also `samples/`)
- [x] Note explaining scoring method (`SCORING.md`)

---

## Tradeoffs & what I'd improve with more time

**Chose**

- **Groq + Llama** — free, fast, good enough for extraction/reasoning
- **TF-IDF cosine** — transparent, deterministic, no embedding API cost; easy to explain to reviewers
- **Hybrid weights** — similarity alone misses keyword gaps; skill overlap alone misses narrative fit
- **CLI first** — challenge says UI is optional; reproducibility matters more
- **Heuristic fallback** — reviewers can still run the demo if the API key is missing

**Limitations**

- Sample resumes are TXT for reliability; PDF/DOCX parsers are implemented but layout-heavy PDFs can still extract poorly
- Skill vocabulary is a curated list — uncommon tech may be missed without the LLM
- Experience parsing is approximate (regex / LLM estimate)
- No learning-to-rank / embedding model yet
- LLM rationales can still be slightly generic

**With more time**

- Add sentence-transformer embeddings and compare against TF-IDF
- Parse real PDF/DOCX campus resumes and harden layout handling
- Add unit tests + a tiny evaluation set with expected ranking order
- Optional Streamlit UI for non-technical reviewers
- Cache LLM extractions to speed reruns

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `GROQ_API_KEY is missing` | Add key to `.env`, or run `python main.py --no-llm` |
| `No resumes found` | Check `--resumes` path; only `.pdf` `.docx` `.txt` `.md` are read |
| Empty PDF text | Some scanned PDFs need OCR (not included); use TXT/DOCX for those |
| PowerShell activation blocked | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |

---

## License

Built for the Rooman Technologies 24-Hour AI Agent Challenge (selection round).
