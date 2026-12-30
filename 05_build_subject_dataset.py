import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DATA_ROOT = ROOT / "data" / "raw"

matches = list(DATA_ROOT.rglob("bcs_preliminary_question_bank.json"))

if not matches:
    raise FileNotFoundError("Question bank not found.")

with open(matches[0], "r", encoding="utf-8") as f:
    data = json.load(f)

questions = pd.DataFrame(data["questions"])
exams = pd.DataFrame(data["exams"])

# Extract exam number
exams["exam_number"] = (
    exams["slug"].str.extract(r"(\d+)").astype(int)
)

# Preserve all records with a valid subject classification.
# Empty question text is not automatically discarded.
questions["has_question_text"] = (
    questions["question"]
    .fillna("")
    .astype(str)
    .str.strip()
    .ne("")
)

# Count questions by exam and subject
summary = (
    questions.groupby(
        ["exam_slug", "subject_id", "subject_en"],
        as_index=False
    )
    .agg(
        question_count=("question_number", "count"),
        questions_with_text=("has_question_text", "sum")
    )
)

# Add exam metadata
summary = summary.merge(
    exams[
        ["slug", "title", "date", "exam_number",
         "total_questions", "actual_questions"]
    ],
    left_on="exam_slug",
    right_on="slug",
    how="left"
)

# Calculate each subject's percentage of its exam
summary["subject_percentage"] = (
    summary["question_count"]
    / summary["actual_questions"]
    * 100
)

summary = summary.sort_values(
    ["exam_number", "subject_id"]
)

# Save long-format dataset
output_dir = ROOT / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    output_dir / "exam_subject_long.csv",
    index=False,
    encoding="utf-8-sig"
)

# Create wide-format dataset
wide_counts = summary.pivot(
    index=["exam_number", "title", "date"],
    columns="subject_en",
    values="question_count"
).fillna(0)

wide_percentages = summary.pivot(
    index=["exam_number", "title", "date"],
    columns="subject_en",
    values="subject_percentage"
).fillna(0)

wide_counts.columns = [
    f"{name}_count" for name in wide_counts.columns
]

wide_percentages.columns = [
    f"{name}_percentage" for name in wide_percentages.columns
]

wide = pd.concat(
    [wide_counts, wide_percentages],
    axis=1
).reset_index()

wide.to_csv(
    output_dir / "exam_subject_wide.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDATASET CREATED SUCCESSFULLY")

print("\nLong-format shape:", summary.shape)
print("Wide-format shape:", wide.shape)

print("\nSubject totals:")
print(
    summary.groupby("subject_en")["question_count"]
    .sum()
    .sort_values(ascending=False)
)

print("\nFirst 10 exam-subject records:")
print(summary.head(10).to_string(index=False))

print("\nSaved files:")
print(output_dir / "exam_subject_long.csv")
print(output_dir / "exam_subject_wide.csv")