"""Unit tests for resume text parsing."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document

from agent.parser import list_resumes, parse_resume


ROOT = Path(__file__).resolve().parents[1]
RESUMES = ROOT / "data" / "resumes"


def test_parse_txt_resume():
    path = RESUMES / "01_aisha_rahman.txt"
    text = parse_resume(path)
    assert "Aisha Rahman" in text
    assert "Python" in text


def test_parse_docx_resume():
    path = RESUMES / "13_sam_okonkwo.docx"
    text = parse_resume(path)
    assert "Sam Okonkwo" in text
    assert "Python" in text or "NLP" in text


def test_list_resumes_finds_supported_files():
    files = list_resumes(RESUMES)
    assert len(files) >= 10
    suffixes = {p.suffix.lower() for p in files}
    assert ".txt" in suffixes
    assert ".docx" in suffixes


def test_unsupported_extension_raises(tmp_path: Path):
    bad = tmp_path / "resume.xlsx"
    bad.write_bytes(b"not-a-resume")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_resume(bad)


def test_parse_generated_docx(tmp_path: Path):
    path = tmp_path / "candidate.docx"
    doc = Document()
    doc.add_paragraph("Test Candidate")
    doc.add_paragraph("Skills: Python, NLP")
    doc.save(path)
    text = parse_resume(path)
    assert "Test Candidate" in text
    assert "Python" in text
