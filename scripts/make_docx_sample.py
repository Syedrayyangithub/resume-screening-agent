# Optional helper: build a tiny DOCX resume to prove DOCX parsing works.
# Run: python scripts/make_docx_sample.py

from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "resumes" / "13_sam_okonkwo.docx"


def main() -> None:
    doc = Document()
    doc.add_heading("Sam Okonkwo", level=1)
    doc.add_paragraph("sam.okonkwo@email.com | Lagos / Remote")
    doc.add_heading("Summary", level=2)
    doc.add_paragraph(
        "Junior AI builder with 1 year experience creating LLM agents, RAG demos, "
        "and NLP utilities in Python. Comfortable documenting tradeoffs and shipping CLIs."
    )
    doc.add_heading("Skills", level=2)
    doc.add_paragraph(
        "Python, NLP, TF-IDF, scikit-learn, Pandas, NumPy, Groq, OpenAI API, RAG, "
        "LangChain, FastAPI, Git, JSON, CSV, Prompt Engineering, SQLite"
    )
    doc.add_heading("Experience", level=2)
    doc.add_paragraph(
        "AI Intern — BrightApps (2025–Present) — 1 year experience\n"
        "- Built a meeting-notes agent that outputs JSON action items\n"
        "- Added TF-IDF baselines for document similarity experiments"
    )
    doc.add_heading("Education", level=2)
    doc.add_paragraph("B.Sc Computer Science — University of Lagos (2024)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
