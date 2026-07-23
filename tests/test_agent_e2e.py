"""End-to-end screening tests (no LLM / no network)."""

from __future__ import annotations

import json
from pathlib import Path

from agent.agent import ranked_to_records, save_csv, save_json, screen_folder
from agent.parser import list_resumes


ROOT = Path(__file__).resolve().parents[1]
JD = ROOT / "data" / "job_description.txt"
RESUMES = ROOT / "data" / "resumes"


def test_screen_folder_ranks_at_least_ten_candidates():
    ranked = screen_folder(JD, RESUMES, use_llm=False)
    assert len(ranked) >= 10
    scores = [item.scores.final_score for item in ranked]
    assert scores == sorted(scores, reverse=True)
    assert ranked[0].rank == 1
    assert ranked[-1].rank == len(ranked)


def test_ai_oriented_candidates_outrank_unrelated():
    ranked = screen_folder(JD, RESUMES, use_llm=False)
    by_file = {item.profile.source_file: item.rank for item in ranked}

    # Strong AI/NLP profiles should beat clearly unrelated ones
    assert by_file["01_aisha_rahman.txt"] < by_file["04_kabir_singh.txt"]
    assert by_file["07_sneha_gupta.txt"] < by_file["08_vikram_joshi.txt"]
    assert by_file["11_neha_kapoor.txt"] < by_file["02_rohan_mehta.txt"]


def test_exports_json_and_csv(tmp_path: Path):
    ranked = screen_folder(JD, RESUMES, use_llm=False)
    records = ranked_to_records(ranked)

    json_path = tmp_path / "ranked.json"
    csv_path = tmp_path / "ranked.csv"
    save_json(records, json_path, meta={"candidate_count": len(records)})
    save_csv(records, csv_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["meta"]["candidate_count"] == len(records)
    assert len(payload["candidates"]) == len(list_resumes(RESUMES))
    assert "final_score" in payload["candidates"][0]["scores"]

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "rank,name,email" in csv_text.splitlines()[0]
    assert len(csv_text.splitlines()) == len(records) + 1
