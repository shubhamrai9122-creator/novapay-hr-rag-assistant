"""Checks the generated answers to Q1-Q5 against facts read by hand from the PDF.

A question passes when:
  - every required fact appears in the answer (case-insensitive), and
  - the expected page is among the cited sources,
  - or, for questions the PDF cannot answer, the answer is exactly [not found] with no sources.

Run:  python evaluate.py      (writes eval_report.md)
"""

import json
import sys

import config
from main import QUESTIONS
from rag import answer_with_details

EXPECTED = [
    {"page": 11, "facts": ["1-year", "12-month", "25%", "4 years", "48 months", "quarterly"],
     "text": "1-year (12-month) cliff, 25% vests at the cliff; 4-year (48-month) total vesting, remaining 75% quarterly over 12 quarters"},
    {"page": None, "facts": [], "text": "[not found] (no cafeteria or lunch menu in the manual)"},
    {"page": 27, "facts": ["$350", "per night"],
     "text": "$350 USD per night, excluding local occupancy taxes"},
    {"page": 39, "facts": ["6 weeks", "6 months"],
     "text": "6 weeks (30 working days) of 100% paid paternity leave, within 6 months (26 weeks) of birth/adoption"},
    {"page": None, "facts": [], "text": "[not found] (no consumer credit card in the HR manual)"},
]


def check(result: dict, exp: dict) -> tuple[bool, str]:
    if exp["page"] is None:
        ok = result["answer"] == config.NOT_FOUND and not result["sources"]
        return ok, "exact [not found]" if ok else "expected exactly [not found]"
    missing = [f for f in exp["facts"] if f.lower() not in result["answer"].lower()]
    page_ok = any(f"page {exp['page']} " in s for s in result["sources"])
    if missing:
        return False, f"missing: {', '.join(missing)}"
    if not page_ok:
        return False, f"page {exp['page']} not cited"
    return True, f"all facts present, page {exp['page']} cited"


def main() -> int:
    rows, passed = [], 0
    for i, (q, exp) in enumerate(zip(QUESTIONS, EXPECTED), start=1):
        r = answer_with_details(q)
        ok, note = check(r, exp)
        passed += ok
        top = r["chunks"][0] if r["chunks"] else None
        rows.append({"id": f"Q{i}", "question": q, "expected": exp["text"], "actual": r["answer"],
                     "sources": r["sources"], "pass": ok, "note": note,
                     "top_chunk": f"{top['id']} ({top['score']:.2f})" if top else "-", "reason": r["reason"]})
        print(f"Q{i}: {'PASS' if ok else 'FAIL'}  - {note}  [top chunk {rows[-1]['top_chunk']}, {r['reason']}]")

    print(f"\n{passed}/{len(rows)} passed")
    with open("eval_report.md", "w") as f:
        f.write("# Evaluation report\n\n| # | Expected | Actual | Sources | Top re-ranked chunk (score) | Result |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['id']} | {r['expected']} | {r['actual']} | {', '.join(r['sources']) or '–'} | "
                    f"{r['top_chunk']} | {'✅ PASS' if r['pass'] else '❌ FAIL'} ({r['note']}) |\n")
        f.write(f"\n**{passed}/{len(rows)} passed**\n")
    with open("eval_report.json", "w") as f:
        json.dump(rows, f, indent=2)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
