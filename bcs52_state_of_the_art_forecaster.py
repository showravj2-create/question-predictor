# BCS 52nd Special Question Pattern Forecaster
# Free: Python/scikit-learn only; no paid API or GPU.
# First run trains + evaluates + saves to Google Drive. Later runs load saved model.
#
# Forecast target: recurrence of a question PATTERN, not guaranteed verbatim questions.
# Evaluation is chronological. Metrics are reported honestly; no accuracy is promised.

import json, math, re, time, warnings
from pathlib import Path
from collections import Counter, defaultdict
warnings.filterwarnings("ignore")

REPO_API = "https://api.github.com/repos/SangbitDas/bcs-dataset/git/trees/main?recursive=1"
RAW_BASE = "https://raw.githubusercontent.com/SangbitDas/bcs-dataset/main/"
BANK = "bcs_preliminary_question_bank.json"
MODEL_FILE = "bcs52_pattern_model.joblib"
SEED = 2026
SUBJECTS = {
    1: ("Bangla Language & Literature", 30),
    2: ("English Language & Literature", 30),
    3: ("Bangladesh Affairs", 30),
    4: ("International Affairs", 30),
    8: ("Mathematical Reasoning", 30),
}

def log(x=""): print(x, flush=True)
def clean(x): return re.sub(r"\s+", " ", str(x or "")).strip()
def exam_number(slug):
    m = re.search(r"\d+", str(slug))
    return int(m.group()) if m else -1

def setup():
    try:
        import google.colab  # noqa
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        root = Path("/content/drive/MyDrive/BCS52_Question_Forecaster")
    except Exception:
        root = Path.cwd() / "BCS52_Question_Forecaster"
    for d in ("data", "reports"): (root / d).mkdir(parents=True, exist_ok=True)
    return root

def get_bank(root):
    import requests
    dest = root / "data" / BANK
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    log("Locating the consolidated question bank in GitHub...")
    r = requests.get(REPO_API, timeout=60); r.raise_for_status()
    paths = [x["path"] for x in r.json().get("tree", [])
             if x.get("type") == "blob" and x["path"].endswith(BANK)]
    if not paths: raise FileNotFoundError("Consolidated question bank not found in source repository.")
    paths.sort(key=lambda x: ("processed" not in x.lower(), len(x)))
    url = RAW_BASE + paths[0]
    log("Downloading " + url)
    r = requests.get(url, timeout=120); r.raise_for_status()
    if len(r.content) < 100_000: raise RuntimeError("Downloaded dataset is unexpectedly small.")
    dest.write_bytes(r.content)
    return dest

def load_rows(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows, seen = [], set()
    for q in data.get("questions", []):
        try: sid = int(q.get("subject_id"))
        except Exception: continue
        if sid not in SUBJECTS: continue
        text = clean(q.get("question"))
        slug = clean(q.get("exam_slug")); en = exam_number(slug)
        qn = clean(q.get("question_number"))
        if not text or en < 0 or (slug, qn) in seen: continue
        seen.add((slug, qn))
        rows.append({
            "exam": en, "exam_slug": slug, "qnum": qn, "sid": sid,
            "subject": SUBJECTS[sid][0], "question": text,
            "a": clean(q.get("option_a")), "b": clean(q.get("option_b")),
            "c": clean(q.get("option_c")), "d": clean(q.get("option_d")),
            "answer": clean(q.get("correct_answer")).upper(),
            "explanation": clean(q.get("solve_note"))
        })
    rows.sort(key=lambda z: (z["exam"], int(z["qnum"]) if z["qnum"].isdigit() else 0))
    if len(rows) < 500: raise RuntimeError(f"Only {len(rows)} usable questions found: {len(rows)}")
    return rows

def vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1,2), min_df=2, max_features=40000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5),
            min_df=2, max_features=50000, sublinear_tf=True))
    ])

def features(members, history, latest):
    c = Counter(r["exam"] for r in members)
    coverage = len(c) / max(1, len(history))
    age = latest - max(c)
    recent = math.exp(-age / 7)
    last3 = sum(v for e,v in c.items() if e >= latest-2)
    prev3 = sum(v for e,v in c.items() if latest-5 <= e <= latest-3)
    trend = (last3-prev3)/(1+last3+prev3)
    weighted = sum(v*math.exp(-(latest-e)/7) for e,v in c.items())
    return [coverage, math.log1p(len(members)), math.log1p(len(c)),
            recent, math.log1p(weighted), trend,
            len(members)/max(1,len(c)), len(c)/max(1,len(members))]

def fit_patterns(past, latest, vec):
    from sklearn.cluster import MiniBatchKMeans
    import numpy as np
    X = vec.transform([r["question"] for r in past])
    models = {}
    for sid,(name,_) in SUBJECTS.items():
        ix = [i for i,r in enumerate(past) if r["sid"] == sid]
        if len(ix) < 25: continue
        k = max(3, min(10, len(ix)//45, len(ix)-1))
        km = MiniBatchKMeans(n_clusters=k, random_state=SEED, n_init=4,
                             batch_size=256, max_iter=100)
        labels = km.fit_predict(X[ix])
        groups = defaultdict(list)
        for local, global_i in enumerate(ix): groups[int(labels[local])].append(past[global_i])
        hist = sorted({r["exam"] for r in past if r["sid"] == sid})
        clusters = {}
        for cid, members in groups.items():
            f = features(members, hist, latest)
            raw = .40*f[0] + .20*f[3] + .20*min(1,f[4]/3) + .10*max(-1,f[5]) + .10*min(1,f[2]/2)
            clusters[cid] = {"rows":members, "features":f, "raw":raw,
                "count":len(members), "exam_count":len({r["exam"] for r in members}),
                "last_seen":max(r["exam"] for r in members)}
        models[sid] = {"kmeans":km, "clusters":clusters}
    return models

def fold_labels(actual, vec, models):
    from sklearn.metrics.pairwise import cosine_similarity
    hits = Counter()
    for sid, sm in models.items():
        test = [r for r in actual if r["sid"] == sid]
        if not test: continue
        Xt = vec.transform([r["question"] for r in test])
        labels = sm["kmeans"].predict(Xt)
        sims = cosine_similarity(Xt, sm["kmeans"].cluster_centers_)
        for i, lab in enumerate(labels):
            if float(sims[i, int(lab)]) >= .12: hits[(sid,int(lab))] += 1
    return hits

def chronological_oof(rows):
    import numpy as np
    exams = sorted({r["exam"] for r in rows})
    start = max(8, int(len(exams)*.35))
    folds = exams[start:]
    XX, yy, ff = [], [], []
    log(f"Rolling-origin backtest: {len(folds)} held-out exams.")
    for n, target in enumerate(folds,1):
        past = [r for r in rows if r["exam"] < target]
        actual = [r for r in rows if r["exam"] == target]
        if len(past) < 200 or not actual: continue
        vec = vectorizer()
        vec.fit([r["question"] for r in past])  # strictly past-only vocabulary
        models = fit_patterns(past, max(r["exam"] for r in past), vec)
        hits = fold_labels(actual, vec, models)
        for sid,sm in models.items():
            for cid,cl in sm["clusters"].items():
                XX.append(cl["features"])
                yy.append(int(hits.get((sid,cid),0)>0))
                ff.append(target)
        if n % 5 == 0 or n == len(folds): log(f"  completed {n}/{len(folds)}")
    return np.asarray(XX,float), np.asarray(yy,int), np.asarray(ff,int)

def ece(y,p,bins=8):
    import numpy as np
    edges=np.linspace(0,1,bins+1); out=0.
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(p>=lo)&((p<hi) if hi<1 else (p<=hi))
        if m.any(): out += m.mean()*abs(y[m].mean()-p[m].mean())
    return float(out)

def backtest_and_calibrate(X,y,folds):
    """
    Expanding-window meta-model predictions, followed by a separate sigmoid
    (Platt) calibration layer. No row is scored by a base model trained on its
    own fold or a later fold.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss,log_loss,accuracy_score,roc_auc_score,average_precision_score
    import numpy as np

    unique = sorted(set(folds.tolist()))
    if len(unique) < 8 or len(set(y)) < 2:
        raise RuntimeError("Not enough chronological folds/outcome variation for reliable calibration.")

    score_parts, y_parts, fold_parts = [], [], []
    for j, current_fold in enumerate(unique):
        earlier = [f for f in unique if f < current_fold]
        if len(earlier) < 3:
            continue
        train_mask = np.isin(folds, earlier)
        test_mask = folds == current_fold
        if len(set(y[train_mask])) < 2 or not test_mask.any():
            continue
        sc = StandardScaler().fit(X[train_mask])
        base = LogisticRegression(C=.5, max_iter=2000, random_state=SEED)
        base.fit(sc.transform(X[train_mask]), y[train_mask])
        scores = base.decision_function(sc.transform(X[test_mask]))
        score_parts.extend(scores.tolist())
        y_parts.extend(y[test_mask].tolist())
        fold_parts.extend([current_fold] * int(test_mask.sum()))

    scores = np.asarray(score_parts, dtype=float)
    ys = np.asarray(y_parts, dtype=int)
    fs = np.asarray(fold_parts, dtype=int)
    usable_folds = sorted(set(fs.tolist()))
    if len(usable_folds) < 5 or len(set(ys)) < 2:
        raise RuntimeError("Insufficient expanding-window predictions for calibration.")

    # Calibrate on earlier OOF predictions; evaluate on later OOF predictions.
    cut = max(3, int(.70 * len(usable_folds)))
    cal_folds, test_folds = set(usable_folds[:cut]), set(usable_folds[cut:])
    cal_mask, test_mask = np.isin(fs, list(cal_folds)), np.isin(fs, list(test_folds))
    if len(set(ys[cal_mask])) < 2 or len(set(ys[test_mask])) < 2:
        raise RuntimeError("Calibration/test period lacks both classes; metrics are not estimable.")

    platt = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    platt.fit(scores[cal_mask].reshape(-1,1), ys[cal_mask])
    p = np.clip(platt.predict_proba(scores[test_mask].reshape(-1,1))[:,1], 1e-6, 1-1e-6)
    yt = ys[test_mask]
    order = np.argsort(-p); k = min(10,len(yt)); top = order[:k]
    hits = int(yt[top].sum())
    baseline_p = float(ys[cal_mask].mean())
    baseline = np.full(len(yt), np.clip(baseline_p,1e-6,1-1e-6))

    metrics = {
        "evaluation": "expanding-window chronological backtest; pattern recurrence target",
        "calibration_folds": sorted(cal_folds),
        "test_folds": sorted(test_folds),
        "test_pattern_cases": int(len(yt)),
        "test_positive_rate": float(yt.mean()),
        "brier_score": float(brier_score_loss(yt,p)),
        "baseline_brier_score": float(brier_score_loss(yt,baseline)),
        "log_loss": float(log_loss(yt,p)),
        "baseline_log_loss": float(log_loss(yt,baseline)),
        "accuracy_at_0.5_sanity_check": float(accuracy_score(yt,p>=.5)),
        "expected_calibration_error": ece(yt,p),
        "precision_at_10": hits/max(1,k),
        "recall_at_10": hits/max(1,int(yt.sum())),
    }
    if len(set(yt)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(yt,p))
        metrics["pr_auc_average_precision"] = float(average_precision_score(yt,p))

    # Final deployment model is trained on every historical OOF case.
    final_scaler = StandardScaler().fit(X)
    final_base = LogisticRegression(C=.5,max_iter=2000,random_state=SEED)
    final_base.fit(final_scaler.transform(X),y)

    # Final Platt layer learns from expanding-window scores only.
    final_platt = LogisticRegression(C=1.0,max_iter=2000,random_state=SEED)
    final_platt.fit(scores.reshape(-1,1),ys)
    return final_scaler, final_base, final_platt, metrics

def build_final_model(rows,scaler,base,platt):
    vec=vectorizer(); vec.fit([r["question"] for r in rows])
    models=fit_patterns(rows,max(r["exam"] for r in rows),vec)
    return {"version":2,"trained_at":time.strftime("%Y-%m-%d %H:%M:%S"),
        "latest_exam":max(r["exam"] for r in rows),"rows":rows,
        "vectorizer":vec,"subject_models":models,"scaler":scaler,
        "base_model":base,"platt_calibrator":platt,"subjects":SUBJECTS}

def prob(model,cl):
    x=model["scaler"].transform([cl["features"]])
    raw_score=model["base_model"].decision_function(x).reshape(-1,1)
    return float(model["platt_calibrator"].predict_proba(raw_score)[0,1])

def forecast(model,sid,n=30):
    from sklearn.metrics.pairwise import cosine_similarity
    sm=model["subject_models"].get(sid)
    if not sm: return []
    out=[]
    for cid,cl in sm["clusters"].items():
        p=prob(model,cl); members=cl["rows"]
        Xm=model["vectorizer"].transform([r["question"] for r in members])
        sims=cosine_similarity(Xm,sm["kmeans"].cluster_centers_[cid].reshape(1,-1)).ravel()
        for i in sorted(range(len(members)),key=lambda z:sims[z],reverse=True)[:3]:
            r=dict(members[i]); r.update(probability=p,pattern_exams=cl["exam_count"],
                last_seen=cl["last_seen"],cluster=cid)
            out.append(r)
    out.sort(key=lambda r:(r["probability"],r["exam"]),reverse=True)
    selected=[]; used=set(); per=Counter()
    for r in out:
        key=(r["exam_slug"],r["qnum"])
        if key in used or per[r["cluster"]]>=2: continue
        selected.append(r); used.add(key); per[r["cluster"]]+=1
        if len(selected)>=n: break
    for r in out:
        key=(r["exam_slug"],r["qnum"])
        if len(selected)>=n: break
        if key not in used: selected.append(r); used.add(key)
    return selected

def write_forecast(model,root,metrics):
    import pandas as pd
    records=[]
    for sid,(name,count) in SUBJECTS.items():
        for rank,r in enumerate(forecast(model,sid,count),1):
            records.append({
                "subject":name,"rank":rank,
                "pattern_reappearance_probability":round(r["probability"],4),
                "historical_exams_with_pattern":r["pattern_exams"],
                "last_seen_exam":r["last_seen"],"source_exam":r["exam_slug"],
                "source_question_number":r["qnum"],"historical_question_example":r["question"],
                "option_A":r["a"],"option_B":r["b"],"option_C":r["c"],"option_D":r["d"],
                "historical_answer":r["answer"],"explanation":r["explanation"]})
    df=pd.DataFrame(records); report=root/"reports"
    df.to_csv(report/"52nd_special_ranked_question_patterns.csv",index=False,encoding="utf-8-sig")
    (report/"backtest_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    with open(report/"52nd_special_practice_set.txt","w",encoding="utf-8") as f:
        f.write("52nd SPECIAL BCS — RANKED HISTORICAL QUESTION EXAMPLES\n")
        f.write("Pattern probability is NOT probability of verbatim question repetition.\n")
        for sid,(name,count) in SUBJECTS.items():
            f.write(f"\n\n{name.upper()} ({count})\n"+"-"*65+"\n")
            for _,r in df[df.subject==name].iterrows():
                f.write(f"\n{int(r['rank'])}. {r['historical_question_example']}\n")
                for x in "ABCD":
                    if r[f"option_{x}"]: f.write(f"   {x}. {r[f'option_{x}']}\n")
                f.write(f"   Answer: {r['historical_answer']} | Source: {r['source_exam']} Q{r['source_question_number']}\n")
                f.write(f"   Pattern probability: {r['pattern_reappearance_probability']:.1%}\n")
    return df

def search(model,query,sid=None,k=10):
    from sklearn.metrics.pairwise import cosine_similarity
    q=model["vectorizer"].transform([clean(query)])
    rows=model["rows"]; ids=[i for i,r in enumerate(rows) if sid is None or r["sid"]==sid]
    X=model["vectorizer"].transform([rows[i]["question"] for i in ids])
    sims=cosine_similarity(q,X).ravel()
    return [(rows[ids[j]],float(sims[j])) for j in sorted(range(len(ids)),key=lambda z:sims[z],reverse=True)[:k]]

def show(r,n=None):
    log(f"\n{str(n)+'. ' if n else ''}{r['question']}")
    for x,key in zip("ABCD",("a","b","c","d")):
        if r.get(key): log(f"  {x}. {r[key]}")
    log(f"  Source: {r['exam_slug']} Q{r['qnum']} | answer: {r['answer']}")

def menu(model,root,metrics):
    while True:
        log("\n1 Generate ranked 150-question study set\n2 Forecast one subject\n3 Search historical questions\n4 Show backtest metrics\n0 Exit")
        c=input("Choose: ").strip()
        if c=="1":
            df=write_forecast(model,root,metrics); log(f"Saved {len(df)} examples under {root/'reports'}")
        elif c=="2":
            for sid,(name,_) in SUBJECTS.items(): log(f"{sid}: {name}")
            try: sid=int(input("Subject ID: "))
            except: continue
            if sid not in SUBJECTS: continue
            for i,r in enumerate(forecast(model,sid,30),1):
                show(r,i); log(f"  Pattern probability: {r['probability']:.1%}; seen in {r['pattern_exams']} exams; last seen {r['last_seen']}th BCS")
        elif c=="3":
            q=input("Topic/keyword: "); raw=input("Subject ID (blank for all): ").strip()
            sid=int(raw) if raw in {"1","2","3","4","8"} else None
            for i,(r,s) in enumerate(search(model,q,sid),1): show(r,i); log(f"  Similarity: {s:.3f}")
        elif c=="4": log(json.dumps(metrics,ensure_ascii=False,indent=2))
        elif c=="0": break

def main():
    import joblib, numpy, pandas, sklearn, scipy, requests
    root=setup(); model_path=root/MODEL_FILE; metrics_path=root/"reports"/"backtest_metrics.json"
    if model_path.exists() and metrics_path.exists():
        log("Loading saved model from Drive — no training.")
        model=joblib.load(model_path); metrics=json.loads(metrics_path.read_text(encoding="utf-8"))
        menu(model,root,metrics); return
    bank=get_bank(root); rows=load_rows(bank)
    log(f"Loaded {len(rows):,} usable questions from target subjects.")
    for sid,(name,n) in SUBJECTS.items(): log(f"{name}: {sum(r['sid']==sid for r in rows):,} historical questions; target {n}")
    X,y,folds=chronological_oof(rows)
    log(f"Out-of-fold pattern cases: {len(y):,}; positive rate: {y.mean():.3f}")
    scaler,base,platt,metrics=backtest_and_calibrate(X,y,folds)
    log("\nChronological holdout evaluation (not training accuracy):")
    log(json.dumps(metrics,ensure_ascii=False,indent=2))
    model=build_final_model(rows,scaler,base,platt)
    tmp=model_path.with_suffix(".tmp"); joblib.dump(model,tmp,compress=3); tmp.replace(model_path)
    metrics_path.write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    log(f"\nSaved reusable model: {model_path}")
    log(f"Saved metrics: {metrics_path}")
    menu(model,root,metrics)

if __name__=="__main__":
    main()
