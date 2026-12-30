
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).parent / "data" / "raw"

print("=" * 65)
print("BCS DATASET AUDIT")
print("=" * 65)

if not ROOT.exists():
    raise FileNotFoundError(f"Dataset not found: {ROOT}")

files = [
    p for p in ROOT.rglob("*")
    if p.is_file()
    and ".git" not in p.parts
]

print(f"\nTotal files found: {len(files)}")

# 1. File inventory
print("\n--- FILE INVENTORY ---")

for file in files:
    print(
        f"{file.relative_to(ROOT)} "
        f"({file.stat().st_size / 1024:.1f} KB)"
    )

# 2. Examine structured datasets
print("\n--- DATASET DETAILS ---")

for file in files:
    suffix = file.suffix.lower()

    try:
        if suffix == ".csv":
            df = pd.read_csv(file, encoding="utf-8-sig")

        elif suffix == ".json":
            with open(file, encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                df = pd.json_normalize(data)
            elif isinstance(data, dict):
                print(f"\nJSON: {file.name}")
                print("Top-level keys:", list(data.keys())[:30])
                continue
            else:
                continue

        elif suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(file)

        else:
            continue

        print(f"\nFILE: {file.name}")
        print("Rows:", len(df))
        print("Columns:", list(df.columns))
        print("\nSample records:")
        print(df.head(3).to_string(index=False))

        print("\nMissing values:")
        print(df.isna().sum().to_dict())

    except Exception as e:
        print(f"\nCould not inspect {file.name}: {e}")

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)
