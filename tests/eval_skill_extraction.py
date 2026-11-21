"""
Measures skill-extraction precision and recall against hand labels.

This is the only source for a parser precision figure on the resume or in
an interview. Labels must be made by a person reading the resume, BEFORE
looking at the parser's output, so they are independent of it.

Labels file: data/parser_eval/labels.jsonl, one JSON object per line:
  {"id": "...", "source": "kaggle" | "pdf", "text": "...", "pdf": "file.pdf",
   "category": "...", "gold_skills": ["Python", "React", ...] | null}
  - Kaggle entries carry their text (the dataset is CC0).
  - PDF entries carry only a file name in data/parser_eval/pdfs/ (gitignored);
    real students' resume text is never written to the labels file.
  - gold_skills uses canonical names from app/services/skill_vocabulary.py:
    every vocabulary skill the resume genuinely claims. null = not labelled yet.

Commands (run from hiring-bazaar-api with the venv active):
  python tests/eval_skill_extraction.py template --n 20
      Adds n unlabelled Kaggle resumes (tech categories, seeded sample) and
      every PDF in data/parser_eval/pdfs/ that is not listed yet.
  python tests/eval_skill_extraction.py vocabulary
      Prints the canonical skill names to label with.
  python tests/eval_skill_extraction.py evaluate
      Scores the hybrid parser and the pattern-only ablation on every
      labelled entry: micro precision / recall / F1 with 95% bootstrap CIs
      over resumes, plus every false positive and false negative.

Scope: only skills in the vocabulary can be extracted, so recall is
"recall over vocabulary skills". Skills outside the vocabulary should not
be labelled; they are a vocabulary-coverage question, not an extraction
error.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

EVAL_DIR = Path("data/parser_eval")
LABELS_PATH = EVAL_DIR / "labels.jsonl"
PDF_DIR = EVAL_DIR / "pdfs"
KAGGLE_PATH = Path("data/UpdatedResumeDataSet.csv")
TECH_CATEGORIES = {
    "Java Developer", "Python Developer", "Data Science", "DevOps Engineer", "Web Designing",
    "Testing", "Automation Testing", "Hadoop", "Blockchain", "DotNet Developer", "Database",
    "ETL Developer", "Network Security Engineer", "SAP Developer", "Business Analyst",
}
BOOTSTRAP_SAMPLES = 5000


def load_labels() -> list[dict]:
    if not LABELS_PATH.exists():
        return []
    return [json.loads(line) for line in LABELS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_labels(entries: list[dict]) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")


def cmd_template(n: int, seed: int) -> None:
    import pandas as pd

    entries = load_labels()
    existing = {e["id"] for e in entries}

    df = pd.read_csv(KAGGLE_PATH).drop_duplicates("Resume").reset_index(drop=True)
    pool = [(i, row) for i, row in df.iterrows() if row["Category"] in TECH_CATEGORIES]
    random.Random(seed).shuffle(pool)
    added = 0
    for i, row in pool:
        if added >= n:
            break
        entry_id = f"kaggle-{i}"
        if entry_id in existing:
            continue
        entries.append({"id": entry_id, "source": "kaggle", "category": row["Category"],
                        "text": row["Resume"], "gold_skills": None})
        added += 1

    pdfs = sorted(PDF_DIR.glob("*.pdf")) if PDF_DIR.exists() else []
    for pdf in pdfs:
        entry_id = f"pdf-{pdf.stem}"
        if entry_id not in existing:
            entries.append({"id": entry_id, "source": "pdf", "pdf": pdf.name, "gold_skills": None})
            added += 1

    save_labels(entries)
    print(f"Added {added} unlabelled entries ({len(pdfs)} PDFs in {PDF_DIR}). {LABELS_PATH} now has {len(entries)}.")
    print("Fill gold_skills for each entry without looking at the parser's output.")


def cmd_vocabulary() -> None:
    from app.services.skill_vocabulary import SKILL_VOCABULARY

    for skill, aliases in SKILL_VOCABULARY.items():
        print(f"{skill:<26} aliases: {', '.join(sorted(aliases))}")


def _bootstrap_ci(per_resume: list[tuple[int, int, int]], metric: str, rng: np.random.Generator) -> tuple[float, float]:
    counts = np.array(per_resume)  # columns: true positives, false positives, false negatives
    values = []
    for _ in range(BOOTSTRAP_SAMPLES):
        tp, fp, fn = counts[rng.integers(0, len(counts), len(counts))].sum(axis=0)
        denominator = tp + fp if metric == "precision" else tp + fn
        values.append(tp / denominator if denominator else 0.0)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def cmd_evaluate(seed: int) -> None:
    from app.services.resume_parser import ResumeParser
    from app.services.skill_extractor import SkillExtractor
    from app.services.skill_vocabulary import SKILL_VOCABULARY

    labelled = [e for e in load_labels() if e.get("gold_skills") is not None]
    if not labelled:
        sys.exit(f"No labelled entries in {LABELS_PATH}. Run 'template', then fill gold_skills.")

    vocabulary = {s.lower(): s for s in SKILL_VOCABULARY}
    unknown = sorted({g for e in labelled for g in e["gold_skills"] if g.lower() not in vocabulary})
    if unknown:
        sys.exit(f"gold_skills must use canonical vocabulary names; unknown: {unknown}")

    parsers = {"hybrid (patterns + semantic)": ResumeParser(), "pattern-only (ablation)": ResumeParser(SkillExtractor())}
    rng = np.random.default_rng(seed)
    print(f"Labelled resumes: {len(labelled)} "
          f"({sum(e['source'] == 'kaggle' for e in labelled)} Kaggle, {sum(e['source'] == 'pdf' for e in labelled)} PDF)\n")

    for name, parser in parsers.items():
        per_resume: list[tuple[int, int, int]] = []
        errors: list[str] = []
        for entry in labelled:
            parsed = parser.parse(str(PDF_DIR / entry["pdf"])) if entry["source"] == "pdf" else parser.parse_text(entry["text"])
            predicted = {s.lower() for s in parsed["skills"]}
            gold = {g.lower() for g in entry["gold_skills"]}
            tp, fp, fn = len(predicted & gold), len(predicted - gold), len(gold - predicted)
            per_resume.append((tp, fp, fn))
            if fp or fn:
                errors.append(f"  {entry['id']:<14} FP {sorted(vocabulary[s] for s in predicted - gold)}  "
                              f"FN {sorted(vocabulary[s] for s in gold - predicted)}")
        tp, fp, fn = np.array(per_resume).sum(axis=0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        p_lo, p_hi = _bootstrap_ci(per_resume, "precision", rng)
        r_lo, r_hi = _bootstrap_ci(per_resume, "recall", rng)
        print("=" * 78)
        print(name.upper())
        print("=" * 78)
        print(f"  precision {precision:.3f}  95% CI [{p_lo:.3f}, {p_hi:.3f}]   (TP {tp}, FP {fp})")
        print(f"  recall    {recall:.3f}  95% CI [{r_lo:.3f}, {r_hi:.3f}]   (FN {fn}; over vocabulary skills)")
        print(f"  F1        {f1:.3f}")
        print("  Errors:")
        print("\n".join(errors) if errors else "  none")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    template = sub.add_parser("template")
    template.add_argument("--n", type=int, default=20)
    template.add_argument("--seed", type=int, default=42)
    sub.add_parser("vocabulary")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.command == "template":
        cmd_template(args.n, args.seed)
    elif args.command == "vocabulary":
        cmd_vocabulary()
    else:
        cmd_evaluate(args.seed)


if __name__ == "__main__":
    main()
