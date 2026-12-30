# -*- coding: utf-8 -*-
"""
BCS 52nd Special Question Forecasting System
============================================

Free, Colab-ready historical-question retrieval and topic-pattern model.

What it does:
1. Downloads the public 10th-50th BCS question bank from GitHub.
2. Keeps the five subjects used in the 52nd Special BCS MCQ paper.
3. Builds multilingual TF-IDF features and clusters similar question patterns.
4. Ranks recurring/recent question patterns and retrieves representative past MCQs.
5. Saves the trained model to Google Drive so later Colab sessions can load it.
6. Provides a menu for generating a 150-question practice paper or searching by topic.

Important:
- This is a statistical forecast based on 41 historical exams, not access to the
  future paper. It ranks historically recurring patterns and retrieves examples.
- It does not fabricate new MCQs or claim that old questions will repeat verbatim.
- The 52nd Special BCS official circular specifies 30 MCQs each in Bangla,
  English, Bangladesh Affairs, International Affairs and Mathematical Reasoning.
- The detailed 52nd subject-wise syllabus should be checked against the latest
  BPSC publication when it becomes available.

No paid API, GPU, or paid model is used.
"""

from __future__ import annotations

import os
import re
import sys
import json
import time
import warnings
from pathlib import Path
from collections import Counter, defaultdict

warnings.filterwarnings("ignore")

# ---------------------------- Configuration ---------------------------- #

DATA_URL = (
    "https://raw.githubusercontent.com/SangbitDas/bcs-dataset/"
    "main/bcs_preliminary_question_bank.json"
)

MODEL_FILENAME = "bcs52_question_forecaster.joblib"
OUTPUT_DIR_NAME = "bcs52_forecast_outputs"

# The official 52nd Special BCS MCQ distribution: 30 questions per subject.
TARGET_SUBJECTS = {
    1: ("Bangla Language & Literature", 30),
    2: ("English Language & Literature", 30),
    3: ("Bangladesh Affairs", 30),
    4: ("International Affairs", 30),
    8: ("Mathematical Reasoning", 30),
}

EXAM_NUMBER_RE = re.compile(r"(\d+)")


# ------------------------------ Utilities ------------------------------ #

def say(text=""):
    print(text, flush=True)


def clean_text(value):
    if value is None:
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def exam_number_from_slug(slug):
    match = EXAM_NUMBER_RE.search(str(slug))
    return int(match.group(1)) if match else -1


def get_runtime_paths():
    """Use Google Drive in Colab; otherwise use the current directory."""
    base = Path.cwd()

    try:
        import google.colab  # noqa: F401
        from google.colab import drive

        drive.mount("/content/drive", force_remount=False)
        base = Path("/content/drive/MyDrive") / "BCS52_Question_Forecaster"
        base.mkdir(parents=True, exist_ok=True)
        say(f"Persistent Google Drive folder: {base}")
    except Exception:
        # Running outside Colab: save beside the script/current notebook.
        base = Path.cwd() / "BCS52_Question_Forecaster"
        base.mkdir(parents=True, exist_ok=True)
        say(f"Google Drive not detected. Saving locally to: {base}")

    return base


def download_question_bank(cache_dir):
    """Download the canonical JSON once and reuse the local cached copy."""
    import requests

    cache_dir.mkdir(parents=True, exist_ok=True)
    json_path = cache_dir / "bcs_preliminary_question_bank.json"

    if json_path.exists() and json_path.stat().st_size > 100_000:
        say(f"Using cached question bank: {json_path}")
        return json_path

    say("Downloading the historical BCS question bank...")
    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()

    if len(response.content) < 100_000:
        raise RuntimeError("Downloaded file is unexpectedly small; refusing to use it.")

    json_path.write_bytes(response.content)
    say(f"Downloaded {len(response.content):,} bytes.")
    return json_path


def load_and_prepare_questions(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = data.get("questions", [])
    if not questions:
        raise ValueError("The downloaded question bank contains no questions.")

    rows = []
    for q in questions:
        try:
            subject_id = int(q.get("subject_id"))
        except (TypeError, ValueError):
            continue

        if subject_id not in TARGET_SUBJECTS:
            continue

        question = clean_text(q.get("question"))
        if not question:
            continue

        exam_slug = clean_text(q.get("exam_slug"))
        exam_number = exam_number_from_slug(exam_slug)
        if exam_number < 0:
            continue

        rows.append({
            "exam_slug": exam_slug,
            "exam_number": exam_number,
            "question_number": q.get("question_number"),
            "subject_id": subject_id,
            "subject": TARGET_SUBJECTS[subject_id][0],
            "question": question,
            "option_a": clean_text(q.get("option_a")),
            "option_b": clean_text(q.get("option_b")),
            "option_c": clean_text(q.get("option_c")),
            "option_d": clean_text(q.get("option_d")),
            "correct_answer": clean_text(q.get("correct_answer")).upper(),
            "solve_note": clean_text(q.get("solve_note")),
        })

    if len(rows) < 500:
        raise RuntimeError(
            f"Only {len(rows)} usable questions found in the five target subjects."
        )

    # Remove exact duplicate records within the same exam/question number.
    seen = set()
    deduplicated = []
    for row in rows:
        key = (row["exam_slug"], str(row["question_number"]))
        if key not in seen:
            seen.add(key)
            deduplicated.append(row)

    return deduplicated, data.get("metadata", {})


# ----------------------------- Model training -------------------------- #

def train_model(rows):
    """
    Train a compact, CPU-friendly model.

    FeatureUnion combines word n-grams and character n-grams. Character
    features help with Bangla spelling/morphological variation; word features
    preserve phrase-level similarity.
    """
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics.pairwise import cosine_similarity

    texts = [r["question"] for r in rows]

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            max_features=50000,
            sublinear_tf=True,
            strip_accents=None,
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            max_features=70000,
            sublinear_tf=True,
        )),
    ])

    say("Building text features (CPU only)...")
    X = features.fit_transform(texts)

    # Cluster separately by subject so unrelated subjects cannot mix.
    subject_models = {}
    subject_cluster_stats = {}

    for subject_id, (subject_name, target_count) in TARGET_SUBJECTS.items():
        indices = [i for i, r in enumerate(rows) if r["subject_id"] == subject_id]
        if len(indices) < 30:
            say(f"Warning: too few questions for {subject_name}; skipping.")
            continue

        # A modest number of clusters keeps each group interpretable enough
        # for a small historical corpus.
        n_clusters = min(14, max(4, len(indices) // 35))
        n_clusters = min(n_clusters, len(indices) - 1)

        X_subject = X[indices]
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=2026,
            batch_size=256,
            n_init=5,
            max_iter=150,
            reassignment_ratio=0.01,
        )

        labels = kmeans.fit_predict(X_subject)

        cluster_rows = defaultdict(list)
        for local_pos, global_idx in enumerate(indices):
            cluster_rows[int(labels[local_pos])].append(global_idx)

        exam_numbers = sorted({rows[i]["exam_number"] for i in indices})
        max_exam = max(exam_numbers)
        min_exam = min(exam_numbers)
        span = max(1, max_exam - min_exam)

        stats = {}
        for cluster_id, member_indices in cluster_rows.items():
            by_exam = Counter(rows[i]["exam_number"] for i in member_indices)
            exams_present = len(by_exam)
            total_exam_count = len(exam_numbers)

            # Recent history is weighted more heavily, but older recurrence
            # still contributes.
            recent_weighted = 0.0
            recency_weight_total = 0.0
            for exam_no, count in by_exam.items():
                age = max_exam - exam_no
                weight = 0.5 ** (age / 8.0)
                recent_weighted += weight * min(count, 5)
                recency_weight_total += weight

            recent_rate = (
                recent_weighted / recency_weight_total
                if recency_weight_total else 0.0
            )
            recurrence_rate = exams_present / max(1, total_exam_count)
            last_seen = max(by_exam)
            recency = (last_seen - min_exam) / span

            # Ranking score: recurrence + recent activity + latest appearance.
            score = (
                0.50 * recurrence_rate
                + 0.35 * min(1.0, recent_rate / 3.0)
                + 0.15 * recency
            )

            stats[cluster_id] = {
                "indices": member_indices,
                "exam_count": exams_present,
                "total_exams": total_exam_count,
                "recurrence_rate": recurrence_rate,
                "recent_rate": recent_rate,
                "last_seen": last_seen,
                "score": float(score),
                "question_count": len(member_indices),
            }

        subject_models[subject_id] = {
            "subject_name": subject_name,
            "target_count": target_count,
            "indices": indices,
            "labels": labels,
            "kmeans": kmeans,
            "clusters": stats,
            "exam_numbers": exam_numbers,
        }
        subject_cluster_stats[subject_id] = stats

        say(
            f"  {subject_name}: {len(indices)} questions, "
            f"{n_clusters} pattern clusters"
        )

    model = {
        "version": 1,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
        "feature_union": features,
        "matrix": X,
        "subject_models": subject_models,
        "target_subjects": TARGET_SUBJECTS,
        "source_url": DATA_URL,
        "historical_exam_range": (
            min(r["exam_number"] for r in rows),
            max(r["exam_number"] for r in rows),
        ),
    }

    return model


# -------------------------- Forecast generation ------------------------ #

def get_cluster_representatives(model, subject_id, cluster_id, limit=10):
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    rows = model["rows"]
    sm = model["subject_models"][subject_id]
    cluster = sm["clusters"][cluster_id]
    member_indices = cluster["indices"]

    centroid = sm["kmeans"].cluster_centers_[cluster_id]
    member_matrix = model["matrix"][member_indices]
    similarities = cosine_similarity(member_matrix, centroid.reshape(1, -1)).ravel()

    ranked = sorted(
        zip(member_indices, similarities),
        key=lambda x: x[1],
        reverse=True
    )

    result = []
    used_text = set()
    for idx, similarity in ranked:
        row = rows[idx]
        normalized = re.sub(r"\W+", "", row["question"].lower())
        if normalized in used_text:
            continue
        used_text.add(normalized)

        item = dict(row)
        item["representative_similarity"] = float(similarity)
        item["pattern_score"] = cluster["score"]
        item["cluster_id"] = int(cluster_id)
        item["cluster_exam_count"] = cluster["exam_count"]
        item["cluster_last_seen"] = cluster["last_seen"]
        result.append(item)

        if len(result) >= limit:
            break

    return result


def forecast_subject(model, subject_id, n_questions=30):
    """Rank patterns, then select representative historical questions."""
    sm = model["subject_models"].get(subject_id)
    if sm is None:
        return []

    clusters = sorted(
        sm["clusters"].items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )

    candidates = []
    for cluster_id, stats in clusters:
        reps = get_cluster_representatives(
            model, subject_id, cluster_id, limit=max(5, n_questions)
        )
        for item in reps:
            # Representative similarity distinguishes central examples from
            # less typical members of a recurring pattern.
            item["forecast_score"] = (
                0.65 * item["pattern_score"]
                + 0.35 * item["representative_similarity"]
            )
            candidates.append(item)

    candidates.sort(key=lambda x: x["forecast_score"], reverse=True)

    # Prefer diversity: no more than two questions from the same cluster
    # until all strong clusters have been represented.
    selected = []
    per_cluster = Counter()
    used = set()

    for item in candidates:
        key = (item["exam_slug"], str(item["question_number"]))
        if key in used:
            continue
        if per_cluster[item["cluster_id"]] >= 2:
            continue
        selected.append(item)
        used.add(key)
        per_cluster[item["cluster_id"]] += 1
        if len(selected) >= n_questions:
            break

    # Fill any remaining slots from the best available candidates.
    if len(selected) < n_questions:
        for item in candidates:
            key = (item["exam_slug"], str(item["question_number"]))
            if key in used:
                continue
            selected.append(item)
            used.add(key)
            if len(selected) >= n_questions:
                break

    return selected


def generate_full_forecast(model, output_dir):
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    all_predictions = []

    for subject_id, (subject_name, count) in TARGET_SUBJECTS.items():
        predictions = forecast_subject(model, subject_id, count)
        for rank, item in enumerate(predictions, start=1):
            all_predictions.append({
                "subject": subject_name,
                "rank": rank,
                "forecast_score": round(item["forecast_score"], 4),
                "historical_pattern_exam_count": item["cluster_exam_count"],
                "pattern_last_seen_exam": item["cluster_last_seen"],
                "source_exam": item["exam_slug"],
                "source_question_number": item["question_number"],
                "historical_question": item["question"],
                "option_a": item["option_a"],
                "option_b": item["option_b"],
                "option_c": item["option_c"],
                "option_d": item["option_d"],
                "historical_answer": item["correct_answer"],
                "historical_explanation": item["solve_note"],
            })

    df = pd.DataFrame(all_predictions)
    csv_path = output_dir / "52nd_special_ranked_question_forecast.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    txt_path = output_dir / "52nd_special_practice_paper.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("52nd BCS SPECIAL: HISTORICAL-PATTERN PRACTICE PAPER\n")
        f.write("=" * 68 + "\n")
        f.write(
            "These are ranked historical questions selected from recurring "
            "patterns. They are not leaked or guaranteed future questions.\n\n"
        )

        for subject_id, (subject_name, count) in TARGET_SUBJECTS.items():
            f.write(f"\n{subject_name.upper()} ({count} marks)\n")
            f.write("-" * 68 + "\n")
            subject_rows = df[df["subject"] == subject_name]

            for _, row in subject_rows.iterrows():
                f.write(
                    f"\n{int(row['rank'])}. {row['historical_question']}\n"
                )
                for option, col in [
                    ("A", "option_a"), ("B", "option_b"),
                    ("C", "option_c"), ("D", "option_d")
                ]:
                    if row[col]:
                        f.write(f"   {option}. {row[col]}\n")
                f.write(
                    f"   Historical answer: {row['historical_answer']}\n"
                    f"   Source: {row['source_exam']}, "
                    f"Q{row['source_question_number']}\n"
                    f"   Forecast score: {row['forecast_score']}\n"
                )

    return csv_path, txt_path, df


# ------------------------------ Search mode ---------------------------- #

def search_questions(model, query, subject_id=None, top_k=10):
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    query = clean_text(query)
    if not query:
        return []

    query_vector = model["feature_union"].transform([query])
    similarities = cosine_similarity(query_vector, model["matrix"]).ravel()

    candidate_indices = []
    for i, row in enumerate(model["rows"]):
        if subject_id is None or row["subject_id"] == subject_id:
            candidate_indices.append(i)

    ranked = sorted(
        candidate_indices,
        key=lambda i: similarities[i],
        reverse=True
    )[:top_k]

    results = []
    for idx in ranked:
        row = dict(model["rows"][idx])
        row["similarity"] = float(similarities[idx])
        results.append(row)

    return results


# ------------------------------- User menu ----------------------------- #

def print_question(item, number=None):
    prefix = f"{number}. " if number is not None else ""
    say(f"\n{prefix}{item['question']}")
    for option, key in [
        ("A", "option_a"), ("B", "option_b"),
        ("C", "option_c"), ("D", "option_d")
    ]:
        if item.get(key):
            say(f"   {option}. {item[key]}")
    say(
        f"   [Historical source: {item['exam_slug']} Q"
        f"{item['question_number']}; answer: {item['correct_answer']}]"
    )


def interactive_menu(model, output_dir):
    subject_lookup = {
        str(k): v[0] for k, v in TARGET_SUBJECTS.items()
    }

    while True:
        say("\n" + "=" * 68)
        say("BCS 52nd SPECIAL QUESTION FORECASTER")
        say("=" * 68)
        say("1. Generate the full 150-question ranked practice paper")
        say("2. Search likely historical questions by topic or keyword")
        say("3. Show the highest-ranked questions for one subject")
        say("4. Show model and dataset information")
        say("0. Exit")

        choice = input("\nChoose: ").strip()

        if choice == "1":
            csv_path, txt_path, df = generate_full_forecast(model, output_dir)
            say(f"\nGenerated {len(df)} ranked historical question examples.")
            say(f"CSV: {csv_path}")
            say(f"Practice paper: {txt_path}")
            say("Remember: the ranking is a study aid, not a guarantee.")
            continue

        if choice == "2":
            query = input("Enter a topic, keyword, or question: ").strip()
            say("Subjects:")
            for key, name in subject_lookup.items():
                say(f"  {key}: {name}")
            raw_subject = input(
                "Subject ID (Enter for all five subjects): "
            ).strip()
            subject_id = int(raw_subject) if raw_subject in subject_lookup else None
            results = search_questions(model, query, subject_id, top_k=10)

            if not results:
                say("No matching questions found.")
            else:
                for i, item in enumerate(results, start=1):
                    print_question(item, i)
                    say(f"   Text similarity: {item['similarity']:.3f}")
                    if item.get("solve_note"):
                        say(f"   Explanation: {item['solve_note'][:500]}")
            continue

        if choice == "3":
            say("Subjects:")
            for key, name in subject_lookup.items():
                say(f"  {key}: {name}")
            raw_subject = input("Enter subject ID: ").strip()
            if raw_subject not in subject_lookup:
                say("Invalid subject ID.")
                continue

            subject_id = int(raw_subject)
            predictions = forecast_subject(model, subject_id, 30)
            say(f"\nTop historical pattern examples: {subject_lookup[raw_subject]}")
            for i, item in enumerate(predictions, start=1):
                print_question(item, i)
                say(
                    f"   Pattern score: {item['forecast_score']:.3f}; "
                    f"seen in {item['cluster_exam_count']} exams; "
                    f"last seen in {item['cluster_last_seen']}th BCS"
                )
            continue

        if choice == "4":
            low, high = model["historical_exam_range"]
            say(f"Questions used: {len(model['rows']):,}")
            say(f"Historical exam-number range: {low}th to {high}th BCS")
            say(f"Trained at: {model['trained_at']}")
            for subject_id, sm in model["subject_models"].items():
                say(
                    f"{sm['subject_name']}: "
                    f"{len(sm['indices'])} questions, "
                    f"{len(sm['clusters'])} clusters, "
                    f"target {sm['target_count']} questions"
                )
            continue

        if choice == "0":
            say("Session ended. Your saved model remains in Google Drive.")
            break

        say("Please choose 0, 1, 2, 3, or 4.")


# --------------------------------- Main --------------------------------- #

def main():
    try:
        import joblib
        import sklearn  # noqa: F401
        import pandas  # noqa: F401
        import requests  # noqa: F401
    except ImportError as exc:
        say(f"Missing package: {exc}")
        say("Run: !pip -q install numpy pandas scikit-learn joblib requests")
        return

    storage_dir = get_runtime_paths()
    data_dir = storage_dir / "data"
    output_dir = storage_dir / OUTPUT_DIR_NAME
    model_path = storage_dir / MODEL_FILENAME

    if model_path.exists():
        say("\nSaved model found. Loading it without retraining...")
        model = joblib.load(model_path)
        say("Model loaded.")
    else:
        say("\nNo saved model found. Training for the first time...")
        json_path = download_question_bank(data_dir)
        rows, metadata = load_and_prepare_questions(json_path)

        say(f"Usable questions in the five target subjects: {len(rows):,}")
        say("Subject counts:")
        for subject_id, (subject_name, _) in TARGET_SUBJECTS.items():
            count = sum(r["subject_id"] == subject_id for r in rows)
            say(f"  {subject_name}: {count}")

        model = train_model(rows)

        # Save atomically to reduce the chance of a partial artifact.
        temporary_path = model_path.with_suffix(".tmp")
        joblib.dump(model, temporary_path, compress=3)
        temporary_path.replace(model_path)

        say(f"\nSaved trained model: {model_path}")
        say("Next time, mount the same Google Drive and it will load this model.")

    interactive_menu(model, output_dir)


if __name__ == "__main__":
    main()
