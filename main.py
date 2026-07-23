#!/usr/bin/env python3
"""CLI for the Resume Screening Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from agent.agent import ranked_to_records, save_csv, save_json, screen_folder
from agent.llm import is_configured
from agent.parser import list_resumes

ROOT = Path(__file__).resolve().parent
DEFAULT_JD = ROOT / "data" / "job_description.txt"
DEFAULT_RESUMES = ROOT / "data" / "resumes"
DEFAULT_OUT_JSON = ROOT / "output" / "ranked_candidates.json"
DEFAULT_OUT_CSV = ROOT / "output" / "ranked_candidates.csv"

console = Console()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resume Screening Agent — rank resumes against a job description.",
    )
    parser.add_argument(
        "--jd",
        type=Path,
        default=DEFAULT_JD,
        help=f"Path to job description text file (default: {DEFAULT_JD})",
    )
    parser.add_argument(
        "--resumes",
        type=Path,
        default=DEFAULT_RESUMES,
        help=f"Folder of resumes PDF/DOCX/TXT (default: {DEFAULT_RESUMES})",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"JSON output path (default: {DEFAULT_OUT_JSON})",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=DEFAULT_OUT_CSV,
        help=f"CSV output path (default: {DEFAULT_OUT_CSV})",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM extraction/reasoning; use heuristic NLP scoring only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.jd.exists():
        console.print(f"[red]Job description not found:[/red] {args.jd}")
        return 1
    if not args.resumes.exists():
        console.print(f"[red]Resumes folder not found:[/red] {args.resumes}")
        return 1

    resume_files = list_resumes(args.resumes)
    use_llm = not args.no_llm

    console.print("[bold]Resume Screening Agent[/bold]")
    console.print(f"JD: {args.jd}")
    console.print(f"Resumes: {len(resume_files)} files in {args.resumes}")
    if use_llm and is_configured():
        console.print("Mode: LLM extraction + hybrid NLP scoring")
    elif use_llm and not is_configured():
        console.print(
            "[yellow]GROQ_API_KEY not set — falling back to heuristic extraction "
            "+ NLP scoring. Copy .env.example to .env for fuller AI reasoning.[/yellow]"
        )
        use_llm = True  # extract_profile will auto-fallback
    else:
        console.print("Mode: heuristic extraction + NLP scoring (--no-llm)")

    console.print("\nScreening candidates...")
    ranked = screen_folder(args.jd, args.resumes, use_llm=use_llm)
    records = ranked_to_records(ranked)

    meta = {
        "job_description": str(args.jd),
        "resumes_dir": str(args.resumes),
        "candidate_count": len(records),
        "llm_enabled": use_llm and is_configured(),
    }
    save_json(records, args.out_json, meta=meta)
    save_csv(records, args.out_csv)

    table = Table(title="Ranked Shortlist")
    table.add_column("Rank", justify="right")
    table.add_column("Name")
    table.add_column("Score", justify="right")
    table.add_column("Sim", justify="right")
    table.add_column("Skills", justify="right")
    table.add_column("Rec")
    table.add_column("File")

    for row in records:
        scores = row["scores"]
        table.add_row(
            str(row["rank"]),
            str(row.get("name") or "—"),
            f"{scores['final_score']:.1f}",
            f"{scores['similarity_score']:.1f}",
            f"{scores['skill_score']:.1f}",
            str((row.get("reasoning") or {}).get("recommendation") or "—"),
            str(row.get("source_file") or ""),
        )

    console.print()
    console.print(table)
    console.print(f"\n[green]Saved[/green] {args.out_json}")
    console.print(f"[green]Saved[/green] {args.out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
