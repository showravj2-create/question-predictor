import json
from pathlib import Path

path = (
    Path(__file__).parent
    / "data"
    / "raw"
    / "data"
    / "processed"
    / "bcs_preliminary_question_bank.json"
)

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\nTOP-LEVEL STRUCTURE")
for key, value in data.items():
    print(f"\n{key}: {type(value).__name__}")

    if isinstance(value, dict):
        print("Keys:", list(value.keys())[:30])
        print("Count:", len(value))

    elif isinstance(value, list):
        print("Count:", len(value))

print("\nEXAM INFORMATION")
exams = data.get("exams", [])
print("Number of exams:", len(exams))

if exams:
    print(json.dumps(exams[:3], ensure_ascii=False, indent=2))

print("\nQUESTION INFORMATION")
questions = data.get("questions", [])
print("Number of questions:", len(questions))

if questions:
    print("\nFirst 3 questions:")
    print(json.dumps(questions[:3], ensure_ascii=False, indent=2))

print("\nTAXONOMY")
print(json.dumps(data.get("taxonomy"), ensure_ascii=False, indent=2)[:6000])