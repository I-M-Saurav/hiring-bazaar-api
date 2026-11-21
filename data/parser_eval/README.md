# Parser evaluation set

`labels.jsonl` holds the resumes used to measure skill-extraction
precision and recall (`tests/eval_skill_extraction.py`). A parser
precision figure may only be quoted (resume, interviews) once it has been
measured here.

## How to label

1. List the canonical skill names:
   `python tests/eval_skill_extraction.py vocabulary`
2. For each entry with `"gold_skills": null`, read the resume text (for a
   PDF entry, open `pdfs/<file>`) and set `gold_skills` to every
   vocabulary skill the resume genuinely claims, using the canonical names
   exactly (for example `"Node.js"`, `"REST API"`).
3. Label **before** looking at the parser's output for that resume, so the
   labels stay independent of it.
4. Rules:
   - Count a skill if the person claims it anywhere: skills section,
     projects, experience.
   - Do not count abbreviations that are not the technology: "H.S.C." is
     not C, "go live" is not Go, "Central Railway" is not Railway.
   - Skip skills that are not in the vocabulary; they are a vocabulary
     coverage question, not an extraction error.
5. Run `python tests/eval_skill_extraction.py evaluate`.

## Sources

- **Kaggle entries** (`source: "kaggle"`): sampled with seed 42 from the
  tech categories of `UpdatedResumeDataSet.csv` (CC0); their text is stored
  in `labels.jsonl`. These are mostly experienced professionals, not
  students.
- **PDF entries** (`source: "pdf"`): put real student resumes (with the
  owner's consent) in `pdfs/`, which is gitignored, then run
  `python tests/eval_skill_extraction.py template --n 0` to list them.
  Only the file name goes into `labels.jsonl`. Student resumes are the
  population this platform is for, so aim for 10-20 of them.
