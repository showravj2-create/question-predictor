import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent / "data" / "raw"
path = next(ROOT.rglob("bcs_preliminary_question_bank.json"))

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data["questions"])

# 1. Empty question text
empty = df[
    df["question"].fillna("").astype(str).str.strip().eq("")
]

print("\n========== EMPTY QUESTIONS ==========")
print("Count:", len(empty))

print(empty[
    ["exam_slug", "question_number", "subject_en",
     "question", "correct_answer"]
].to_string(index=False))


# 2. Invalid answers
valid = ["A", "B", "C", "D"]

invalid = df[
    ~df["correct_answer"].fillna("").astype(str).str.strip().str.upper().isin(valid)
]

print("\n========== INVALID ANSWERS ==========")
print("Count:", len(invalid))

print(invalid[
    ["exam_slug", "question_number", "question", "correct_answer"]
].to_string(index=False))


# 3. Duplicate question numbers or texts within exams
duplicates = df[
    df.duplicated(
        subset=["exam_slug", "question"],
        keep=False
    )
].sort_values(["exam_slug", "question"])

print("\n========== DUPLICATE QUESTIONS WITHIN EXAMS ==========")
print("Affected records:", len(duplicates))

print(duplicates[
    ["exam_slug", "question_number", "question", "subject_en"]
].to_string(index=False))


# 4. Check the number of questions per exam
print("\n========== EXAM QUESTION COUNTS ==========")

print(
    df.groupby("exam_slug")
    .agg(
        total_questions=("question_number", "count"),
        unique_numbers=("question_number", "nunique"),
        subjects=("subject_en", "nunique")
    ).to_string()
)

print("\n========== INVESTIGATION COMPLETE ==========")