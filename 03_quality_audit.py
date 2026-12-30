import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent / "data" / "raw"

matches = list(ROOT.rglob("bcs_preliminary_question_bank.json"))

if not matches:
    raise FileNotFoundError("Consolidated question bank not found.")

with open(matches[0], "r", encoding="utf-8") as f:
    data = json.load(f)

questions = pd.DataFrame(data["questions"])
exams = pd.DataFrame(data["exams"])

# Extract the numerical BCS exam number
exams["exam_number"] = exams["slug"].str.extract(r"(\d+)").astype(int)

print("\n========== 1. EXAM COVERAGE ==========")
print("Total exams:", len(exams))
print("Total questions:", len(questions))

print(
    exams[
        ["exam_number", "title", "date",
         "total_questions", "actual_questions"]
    ].sort_values("exam_number").to_string(index=False)
)

print("\n========== 2. QUESTIONS PER EXAM ==========")
print(
    questions.groupby("exam_slug").size()
    .sort_index()
    .to_string()
)

print("\n========== 3. SUBJECT DISTRIBUTION ==========")
print(
    questions.groupby(["subject_id", "subject_en"])
    .size()
    .sort_values(ascending=False)
    .to_string()
)

print("\n========== 4. MISSING DATA ==========")
columns = [
    "question", "option_a", "option_b",
    "option_c", "option_d", "correct_answer",
    "subject_id", "exam_slug"
]

for col in columns:
    print(f"{col}: {questions[col].isna().sum()} missing")

print("\nEmpty question text:",
      questions["question"].astype(str).str.strip().eq("").sum())

print("\nEmpty solve notes:",
      questions["solve_note"].fillna("").astype(str).str.strip().eq("").sum())

print("\n========== 5. ANSWER VALIDITY ==========")
valid_answers = ["A", "B", "C", "D"]

print(
    "Invalid answers:",
    (~questions["correct_answer"].isin(valid_answers)).sum()
)

print("\n========== 6. DUPLICATE RECORDS ==========")

print(
    "Duplicate exam/question numbers:",
    questions.duplicated(
        subset=["exam_slug", "question_number"]
    ).sum()
)

print(
    "Duplicate question text within the same exam:",
    questions.duplicated(
        subset=["exam_slug", "question"]
    ).sum()
)

print(
    "Repeated question text across the entire dataset:",
    questions.duplicated(
        subset=["question"]
    ).sum()
)

print("\n========== 7. SUBJECT COVERAGE PER EXAM ==========")

coverage = pd.crosstab(
    questions["exam_slug"],
    questions["subject_en"]
)

print(coverage.to_string())

print("\n========== 8. DATE AND EXAM ORDER CHECK ==========")

exams["date"] = pd.to_datetime(exams["date"], errors="coerce")

date_check = exams.sort_values("exam_number")

print(
    date_check[
        ["exam_number", "title", "date"]
    ].to_string(index=False)
)

print("\n========== AUDIT COMPLETE ==========")