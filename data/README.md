# data/

CSV files in this folder are gitignored (`data/*.csv`). This README records
where each file came from, its licence, and what it can and cannot be used
for, so every number derived from it can be traced and defended.

Profiled 2026-11-21.

## synthetic_candidates.csv (generated)

- Source: `tests/test_synthetic_data_manual.py` (seed 42, 800 rows). Regenerate any time.
- Simulated placement funnel calibrated to the Section 10 targets. See
  `app/services/synthetic_data_generator.py` for the generative assumptions.
- Columns `cgpa_standing` and `p_*` are simulator internals, used only for oracle
  ROC-AUC diagnostics. Never use them as model features.
- **Use:** training data for the three readiness sub-models.

## neuralframe_resume_job_match.csv

- Source: Kaggle `saugataroyarghya/resume-dataset` ("Resume Dataset", Neuralframe AI,
  used in the Bitfest 2025 Datathon). Original file name `resume_data.csv`, 17,004,490 bytes.
- **Licence: CC BY-NC 4.0 (non-commercial, attribution required).** Use only for
  offline evaluation and research. Do not ship it in the product, the deployed
  demo data or any commercial deliverable. Credit Neuralframe AI wherever it is used.
- Shape: 9,544 rows x 35 columns = 343 unique resumes x 28 job descriptions
  (each resume scored against every job).
- Resume side is structured fields only (skills list, degrees, majors, positions,
  responsibilities, certifications). **There is no raw resume text**, so it cannot
  measure the PDF parser end to end.
- Job side: `job_position_name`, `skills_required` (18% missing),
  `educationaL_requirements`, `experiencere_requirement`, `responsibilities.1`.
  Column names contain the original typos and a BOM on `job_position_name`.
- `matched_score` (0-1, mean 0.66): the production method is undocumented.
  Spot checks: separates clear cross-domain mismatches well (an ML resume scores
  0.05 against "Civil Engineer"), but is noisy at the top (an MS Office /
  MS Project mechanical resume scores 0.91 against "AI Engineer").
  Treat it as a coarse relevance label, not fine-grained ground truth.
- Grades (`educational_results`) are numeric for only ~16% of resumes and mostly
  on a 4.0 scale, so it is not useful for CGPA features.
- **Use:** coarse evaluation of the matching pipeline (per-job Spearman correlation,
  separation of high-score vs low-score pairs, bi-encoder vs cross-encoder),
  and a source of real, cross-domain skill lists.

## engineering_placements_2013_14.csv

- Source: Kaggle `tejashvi14/engineering-placements-prediction`, original file
  `collegePlace.csv`. Licence CC0 (public domain).
- Described as one university's on-campus placement records for 2013-2014.
  Provenance cannot be verified.
- Shape: 2,966 rows; columns Age, Gender, Stream, Internships, CGPA (integer 5-9),
  Hostel, HistoryOfBacklogs, PlacedOrNot. 1,829 rows are exact duplicates.
- **Red flags:** placement is a step function of CGPA (CGPA >= 8: 1,080/1,080
  placed; CGPA <= 7: ~30%). Backlogs have no effect (56% vs 53%), and mean CGPA is
  identical across streams (7.04-7.12). Either this reflects a hard eligibility
  cutoff or the labels are generated. It is not credible evidence of how CGPA and
  skills trade off.
- **Use:** none for training or validation claims. At most an illustration of a
  hard CGPA cutoff, which this platform applies as a constraint outside the ML
  ranking anyway.

## UpdatedResumeDataSet.csv

- Source: Kaggle `jillanisofttech/updated-resume-dataset`. Licence CC0.
- 962 rows, but only 166 unique resumes. Columns: Category, Resume (text). 25
  categories, mostly experienced professionals. No outcome labels.
- Through the current parser: 54/166 resumes have no detected skills;
  skill_depth 10th-90th percentile is 0.30-0.49.
- Showed parser false positives: "go" (matches "go live"), "railway"
  (Indian Railways), "ts", and Cisco "IOS".
- **Use:** small raw-text sample for parser spot checks.
