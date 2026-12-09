"""Headless demo: runs one corporate-style research query end to end.

Usage (from the repo root, with Ollama running and qwen2.5:7b pulled):
    python demo/run_demo.py

Writes demo/sample_report.md and demo/sample_report.pdf.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from controllers.research_controller import run_deep_research  # noqa: E402
from services.agents_service import extracted_links  # noqa: E402

QUERY = "What are the main benefits and risks of using generative AI for enterprise customer support?"
BREADTH = 2
DEPTH = 1

if __name__ == "__main__":
    print(f"Query: {QUERY}\n")
    report, pdf_bytes, _ = run_deep_research(QUERY, BREADTH, DEPTH)

    out = Path(__file__).parent
    (out / "sample_report.md").write_text(
        f"# Demo report\n\n**Query:** {QUERY}\n\n{report}\n\n## Sources\n"
        + "\n".join(f"- {u}" for u in extracted_links) + "\n"
    )
    (out / "sample_report.pdf").write_bytes(pdf_bytes)
    print(f"\nSaved report to {out}/sample_report.md and sample_report.pdf")
