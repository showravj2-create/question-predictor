# BCS 52nd Special — Knowledge-Enhanced Forecasting System
# Free Colab/Python pipeline. No paid API. Requires transformers >=4.51 and sentence-transformers. Uses multilingual sentence embeddings,
# Wikimedia knowledge retrieval, historical BCS questions, chronological evaluation,
# and source-grounded topic forecasts.
#
# Important: this ranks likely TOPICS/PATTERNS, not confidential future questions.
# It does not claim state-of-the-art performance without independent benchmarks.

import os, re, json, time, math, hashlib, warnings
from pathlib import Path
from collections import Counter, defaultdict
warnings.filterwarnings("ignore")

SEED = 2026
BANK_NAME = "bcs_preliminary_question_bank.json"
REPO_API = "https://api.github.com/repos/SangbitDas/bcs-dataset/git/trees/main?recursive=1"
RAW_BASE = "https://raw.githubusercontent.com/SangbitDas/bcs-dataset/main/"
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QUERY_INSTRUCTION = (
    "Instruct: Identify the subject concepts, facts, entities, and examination themes "
    "relevant to the question. Retrieve reference passages that explain these concepts.\n"
    "Query: "
)
MODEL_NAME = "bcs52_knowledge_forecaster.joblib"

SUBJECTS = {
    1: ("Bangla Language & Literature", 30),
    2: ("English Language & Literature", 30),
    3: ("Bangladesh Affairs", 30),
    4: ("International Affairs", 30),
    8: ("Mathematical Reasoning", 30),
}

# Search seeds are deliberately broad; the syllabus and past questions provide
# the final relevance filter. Searches are run in English and Bangla where useful.
SEEDS = {
  1: ["Bangla literature", "Bengali grammar", "Bangla Academy", "Bengali poetry",
      "Rabindranath Tagore", "Kazi Nazrul Islam", "Bengali novel", "Bengali language history",
      "বাংলা সাহিত্য", "বাংলা ব্যাকরণ", "রবীন্দ্রনাথ ঠাকুর", "কাজী নজরুল ইসলাম"
       "Usage and misusage",• "Charyapada, Srikrishnakirtan", "Mangalkavya", "Vaishnava Padavali", 
       "translation literature", "romantic narratives", "Nath literature", "folk literature", 
       " Marsiya literature", "spellingsentence correction", "terminology", "synonyms and antonyms",
       "Fort William College", "periodicals", "evolution of Bengali prose", "major authors specified by BPSC"],
  2: ["English grammar", "English literature", "Parts of Speech", "Idioms & Phrases", "Clauses",
       "Tense", "Subject-Verb Agreement", "Sentences & Transformations", "Voice", "Degree",
       " Simple","Complex","Compound", "Vocabulary","Synonyms", "Antonyms", "Spelling", 
       "Punctuation", "Figures of Speech", "Literary Devices", "Poetry", "Prose", "Drama", 
       "Novel", "Short Story", "Essay", "Biography", "Autobiography", "Literary Criticism", 
       "History of English Literature", "Major Authors and their Works", "Shakespeare",
       "Names of different parts of letters", "applications", "paragraphs"]
  3: ["Bangladesh history", "Constitution of Bangladesh", "Liberation War of Bangladesh",
      "Bangladesh economy", "Geography of Bangladesh", "Government of Bangladesh",
      "Bangladesh national parliament", "Bangladesh culture", "বাংলাদেশের সংবিধান",
      "বাংলাদেশের মুক্তিযুদ্ধ", "বাংলাদেশের অর্থনীতি", "বাংলাদেশের ইতিহাস",
      "Agricultural and natural resources", "population and ethnic groups",
        "industry and commerce", "Constitution of Bangladesh", "political system", 
        "government structure", "national achievements and sports", 
        "Bangladesh foreign policy", "Bangladesh international relations",
        "Geographical location and boundaries of Bangladesh and the region",
          "natural resources", "environmental elements", "climate change."
          "Types and causes of natural disasters", "pre-disaster and post-disaster management strategies"],
  4: ["United Nations", "international relations", "international organizations",
      "international treaties", "world geography", "international economics",
      "South Asian Association for Regional Cooperation", "World Trade Organization",
      "climate diplomacy", "international law","general science and technology", "global health issues", "human rights",
      "States of matter", "atomic structure", "acids-bases-salts", "heat", "light", "sound", "magnetism",
        "electricity and electronics","sources of energy","History and types of computers", "hardware",
          "software", "operating systems", "database management systems"],
  8: ["arithmetic", "algebra", "geometry", "trigonometry", "probability",
      "statistics", "number theory", "ratio and proportion", "mathematical reasoning",
      "permutation and combination", "linear equations", "mensuration",
      "Algebraic formulas", "exponents and logarithms", "arithmetic and geometric progressions", 
      "sets", "permutations and combinations", "probability","theorems on lines", "angles", "triangles", "circles",
      "Definition and types of values", "morality and sense of duty", "elements and obstacles of good governance", 
      "ways to establish good governance in state and society"],
}

def say(s=""): print(s, flush=True)
def norm(s): return re.sub(r"\s+", " ", str(s or "")).strip()
def exam_no(s):
    m = re.search(r"\d+", str(s))
    return int(m.group()) if m else -1

def setup():
    try:
        import google.colab
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        root = Path("/content/drive/MyDrive/BCS52_Question_Forecaster")
    except Exception:
        root = Path.cwd() / "BCS52_Question_Forecaster"
    for d in ("data", "knowledge", "models", "reports"):
        (root / d).mkdir(parents=True, exist_ok=True)
    return root

def get_bank(root):
    import requests
    path = root / "data" / BANK_NAME
    if path.exists() and path.stat().st_size > 100_000:
        return path
    r = requests.get(REPO_API, timeout=60); r.raise_for_status()
    paths = [x["path"] for x in r.json().get("tree", [])
             if x.get("type") == "blob" and x["path"].endswith(BANK_NAME)]
    if not paths:
        raise FileNotFoundError("Could not locate consolidated BCS question bank.")
    paths.sort(key=lambda p: ("processed" not in p.lower(), len(p)))
    r = requests.get(RAW_BASE + paths[0], timeout=120); r.raise_for_status()
    if len(r.content) < 100_000:
        raise RuntimeError("Downloaded question bank is unexpectedly small.")
    path.write_bytes(r.content)
    return path

def load_questions(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    out, seen = [], set()
    for q in data.get("questions", []):
        try: sid = int(q.get("subject_id"))
        except Exception: continue
        if sid not in SUBJECTS: continue
        question = norm(q.get("question"))
        slug = norm(q.get("exam_slug"))
        en = exam_no(slug)
        qn = norm(q.get("question_number"))
        key = (slug, qn)
        if not question or en < 0 or key in seen: continue
        seen.add(key)
        out.append({
          "exam": en, "exam_slug": slug, "qnum": qn, "sid": sid,
          "subject": SUBJECTS[sid][0], "question": question,
          "a": norm(q.get("option_a")), "b": norm(q.get("option_b")),
          "c": norm(q.get("option_c")), "d": norm(q.get("option_d")),
          "answer": norm(q.get("correct_answer")).upper(),
          "explanation": norm(q.get("solve_note"))
        })
    out.sort(key=lambda x: (x["exam"], int(x["qnum"]) if x["qnum"].isdigit() else 0))
    if len(out) < 500: raise RuntimeError(f"Only {len(out)} usable target-subject questions: {len(out)}")
    return out

def wiki_search(api, query, limit=5):
    import requests
    params = {"action":"query", "list":"search", "srsearch":query,
              "srlimit":limit, "format":"json"}
    r = requests.get(api, params=params, timeout=35,
                     headers={"User-Agent":"BCS52EducationalResearch/1.0 (https://github.com/showravj2-create)"})
    r.raise_for_status()
    return r.json().get("query",{}).get("search",[])

def wiki_extract(api, pageids):
    import requests
    if not pageids: return []
    params = {"action":"query", "pageids":"|".join(map(str,pageids)),
              "prop":"extracts|info", "explaintext":1, "inprop":"url",
              "exchars":12000, "format":"json"}
    r = requests.get(api, params=params, timeout=60,
                     headers={"User-Agent":"BCS52EducationalResearch/1.0 (https://github.com/showravj2-create)"})
    r.raise_for_status()
    pages = r.json().get("query",{}).get("pages",{})
    result=[]
    for p in pages.values():
        title=norm(p.get("title")); body=norm(p.get("extract"))
        if len(body) < 250: continue
        result.append({"title":title, "text":body[:12000],
                       "url":p.get("fullurl",""), "pageid":p.get("pageid"),
                       "source":("Wikibooks" if "wikibooks" in api else "Wikipedia"), "language":api.split("//")[1].split(".")[0]})
    return result

def collect_knowledge(root):
    import requests
    cache = root/"knowledge"/"wikimedia_knowledge.json"
    if cache.exists():
        try:
            data=json.loads(cache.read_text(encoding="utf-8"))
            if len(data) >= 80:
                say(f"Loaded cached knowledge pages: {len(data)}")
                return data
        except Exception: pass
    apis = ["https://en.wikipedia.org/w/api.php", "https://bn.wikipedia.org/w/api.php",
            "https://en.wikibooks.org/w/api.php"]
    records, seen = [], set()
    say("Collecting subject-specific reference material from Wikimedia...")
    for sid, seeds in SEEDS.items():
        langs = apis if sid in (1,3) else [apis[0], apis[2]]
        for api in langs:
            queries = ([x for x in seeds if re.search(r"[\u0980-\u09FF]",x)]
                       if api == apis[1] else seeds)
            # Combine related seed terms into OR searches to limit API traffic.
            query_groups = [" OR ".join(f'"{x}"' for x in queries[i:i+3])
                            for i in range(0,len(queries),3)]
            ids=[]
            for query in query_groups:
                try:
                    hits=wiki_search(api,query,limit=10)
                    ids.extend([h["pageid"] for h in hits])
                except Exception as e:
                    say(f"  search skipped: {type(e).__name__}")
                time.sleep(0.45)
            ids=list(dict.fromkeys(ids))[:70]
            try: pages=wiki_extract(api,ids)
            except Exception as e:
                say(f"  extract batch skipped: {type(e).__name__}"); pages=[]
            for p in pages:
                key=(sid,p["language"],p["pageid"])
                if key in seen: continue
                seen.add(key); p["sid"]=sid; p["subject"]=SUBJECTS[sid][0]
                records.append(p)
            say(f"  {SUBJECTS[sid][0]} / {api.split('//')[1].split('.')[0]}: {len(pages)} pages")
    if len(records)<40:
        raise RuntimeError(f"Knowledge collection returned only {len(records)} pages.")
    cache.write_text(json.dumps(records,ensure_ascii=False),encoding="utf-8")
    say(f"Cached {len(records)} reference pages.")
    return records

def make_chunks(pages, max_chars=700):
    chunks=[]
    for p in pages:
        # paragraph-sized chunks preserve source title and provenance
        paras=[norm(x) for x in re.split(r"(?<=[.!?।])\s+|\n+",p["text"]) if len(norm(x))>80]
        buf=""
        for para in paras:
            if len(buf)+len(para)>max_chars and buf:
                chunks.append({"sid":p["sid"],"subject":p["subject"],"title":p["title"],
                               "url":p["url"],"source":p["source"],"text":buf})
                buf=para
            else: buf=(buf+" "+para).strip()
        if len(buf)>80:
            chunks.append({"sid":p["sid"],"subject":p["subject"],"title":p["title"],
                           "url":p["url"],"source":p["source"],"text":buf})
    return chunks

def get_encoder(root):
    # Set cache before importing Hugging Face libraries so model weights persist on Drive.
    os.environ["HF_HOME"] = str(root/"models"/"hf_cache")
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, cache_folder=str(root/"models"/"hf_cache"))

def encode_texts(encoder, texts, batch=32, query=False):
    import numpy as np
    # Qwen3 Embedding recommends an instruction on the query side, not documents.
    inputs = [QUERY_INSTRUCTION + str(t) for t in texts] if query else texts
    return encoder.encode(inputs,batch_size=batch,show_progress_bar=True,
                          normalize_embeddings=True,convert_to_numpy=True).astype("float32")

def cosine_matrix(a,b):
    return a @ b.T

def topic_features(past_q, q_emb, docs, d_emb, sid, latest_exam):
    import numpy as np
    qidx=[i for i,q in enumerate(past_q) if q["sid"]==sid]
    didx=[i for i,d in enumerate(docs) if d["sid"]==sid]
    if not didx: return []
    if not qidx:
        return [(di,[0.0]*10) for di in didx]
    sims=cosine_matrix(d_emb[didx],q_emb[qidx])
    qexam=np.array([past_q[i]["exam"] for i in qidx])
    features=[]
    for local,di in enumerate(didx):
        vals=sims[local]
        # Thresholds are fixed before evaluation; features use past only.
        matched=vals>=0.38
        matched_exams=set(qexam[matched].tolist())
        top=np.sort(vals)[-min(5,len(vals)):]
        recent_mask=qexam>=latest_exam-3
        prior_mask=(qexam>=latest_exam-7)&(qexam<latest_exam-3)
        recent=float((vals[recent_mask]>=0.38).sum())
        prior=float((vals[prior_mask]>=0.38).sum())
        age=latest_exam-int(qexam[matched].max()) if matched.any() else 99
        f=[
          float(vals.max()), float(vals.mean()), float(top.mean()),
          math.log1p(int(matched.sum())), math.log1p(len(matched_exams)),
          math.exp(-max(0,age)/8) if matched.any() else 0.0,
          math.log1p(recent), math.log1p(prior),
          (recent-prior)/(1+recent+prior),
          float(len(matched_exams))/max(1,len(set(qexam.tolist())))
        ]
        features.append((di,f))
    return features

def build_fold_dataset(questions, docs, q_emb, d_emb):
    import numpy as np
    exams=sorted({q["exam"] for q in questions})
    start=max(8,int(len(exams)*0.35))
    folds=exams[start:]
    X,y,foldids=[],[],[]
    say(f"Knowledge-grounded rolling-origin evaluation: {len(folds)} held-out exams.")
    for n,target in enumerate(folds,1):
        past=[q for q in questions if q["exam"]<target]
        actual=[q for q in questions if q["exam"]==target]
        if len(past)<200 or not actual: continue
        # Map embeddings to matching row order without leaking future questions.
        past_idx=[i for i,q in enumerate(questions) if q["exam"]<target]
        actual_idx=[i for i,q in enumerate(questions) if q["exam"]==target]
        for sid in SUBJECTS:
            feats=topic_features(past,q_emb[past_idx],docs,d_emb,sid,max(q["exam"] for q in past))
            if not feats: continue
            # Label a knowledge topic positive if a held-out question is semantically
            # close to the topic page/chunk. Labels are not used as model features.
            target_docs=[di for di,_ in feats]
            qtest=q_emb[actual_idx]
            subject_test=[j for j,i in enumerate(actual_idx) if questions[i]["sid"]==sid]
            if not subject_test: continue
            sims=cosine_matrix(d_emb[target_docs],qtest[subject_test])
            labels=(sims.max(axis=1)>=0.42).astype(int)
            for (di,f),lab in zip(feats,labels):
                X.append(f); y.append(int(lab)); foldids.append(target)
        if n%5==0 or n==len(folds): say(f"  completed {n}/{len(folds)}")
    return np.asarray(X,dtype="float32"),np.asarray(y,dtype=int),np.asarray(foldids,dtype=int)

def calibration_metrics(y,p):
    import numpy as np
    from sklearn.metrics import (brier_score_loss,log_loss,accuracy_score,
                                 roc_auc_score,average_precision_score)
    edges=np.linspace(0,1,11); ece=0.0
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(p>=lo)&((p<hi) if hi<1 else (p<=hi))
        if mask.any(): ece+=mask.mean()*abs(y[mask].mean()-p[mask].mean())
    out={"cases":int(len(y)),"positive_rate":float(y.mean()),
         "brier_score":float(brier_score_loss(y,p)),
         "log_loss":float(log_loss(y,p)),
         "accuracy_at_0.5":float(accuracy_score(y,p>=.5)),
         "expected_calibration_error_10_bins":float(ece)}
    if len(set(y))==2:
        out["roc_auc"]=float(roc_auc_score(y,p))
        out["average_precision"]=float(average_precision_score(y,p))
    return out

def train_forecaster(X,y,folds):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss,log_loss
    unique=sorted(set(folds.tolist()))
    scores=[]; ys=[]; fs=[]
    for f in unique:
        earlier=[x for x in unique if x<f]
        if len(earlier)<3: continue
        tr=np.isin(folds,earlier); te=folds==f
        if len(set(y[tr]))<2 or not te.any(): continue
        scaler=StandardScaler().fit(X[tr])
        clf=LogisticRegression(C=.35,max_iter=3000,class_weight="balanced",random_state=SEED)
        clf.fit(scaler.transform(X[tr]),y[tr])
        scores.extend(clf.decision_function(scaler.transform(X[te])).tolist())
        ys.extend(y[te].tolist()); fs.extend([f]*int(te.sum()))
    scores=np.asarray(scores); ys=np.asarray(ys); fs=np.asarray(fs)
    usable=sorted(set(fs.tolist()))
    if len(usable)<6 or len(set(ys))<2:
        raise RuntimeError("Insufficient chronological training cases for calibrated evaluation.")
    cut=max(3,int(.70*len(usable)))
    cal=np.isin(fs,usable[:cut]); test=np.isin(fs,usable[cut:])
    if len(set(ys[cal]))<2 or len(set(ys[test]))<2:
        raise RuntimeError("Chronological calibration or test segment has only one class.")
    cal_model=LogisticRegression(C=1.0,max_iter=2000,random_state=SEED)
    cal_model.fit(scores[cal].reshape(-1,1),ys[cal])
    p=np.clip(cal_model.predict_proba(scores[test].reshape(-1,1))[:,1],1e-6,1-1e-6)
    metrics=calibration_metrics(ys[test],p)
    baseline=np.full(len(p),np.clip(ys[cal].mean(),1e-6,1-1e-6))
    metrics["baseline_brier_score"]=float(brier_score_loss(ys[test],baseline))
    metrics["baseline_log_loss"]=float(log_loss(ys[test],baseline))
    metrics["calibration_folds"]=usable[:cut]
    metrics["test_folds"]=usable[cut:]
    metrics["evaluation"]="chronological knowledge-topic matching; labels use held-out exam question/topic similarity"
    # final base model trained on all OOF topic rows; calibrator trained on OOF scores
    scaler=StandardScaler().fit(X)
    base=LogisticRegression(C=.35,max_iter=3000,class_weight="balanced",random_state=SEED)
    base.fit(scaler.transform(X),y)
    calibrator=LogisticRegression(C=1.0,max_iter=2000,random_state=SEED)
    calibrator.fit(scores.reshape(-1,1),ys)
    return scaler,base,calibrator,metrics

def final_topic_forecast(questions,docs,q_emb,d_emb,scaler,base,calibrator):
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    latest=max(q["exam"] for q in questions)
    output=[]
    for sid,(subject,quota) in SUBJECTS.items():
        feats=topic_features(questions,q_emb,docs,d_emb,sid,latest)
        if not feats: continue
        di=[x[0] for x in feats]; X=np.asarray([x[1] for x in feats])
        z=base.decision_function(scaler.transform(X)).reshape(-1,1)
        probs=calibrator.predict_proba(z)[:,1]
        subject_docs=[]
        qidx=[i for i,q in enumerate(questions) if q["sid"]==sid]
        sims=cosine_matrix(d_emb[di],q_emb[qidx])
        for j,(docidx,f) in enumerate(feats):
            doc=docs[docidx]
            nearest=np.argsort(-sims[j])[:3]
            examples=[questions[qidx[k]] for k in nearest if sims[j,k]>=0.32]
            if not examples: continue
            subject_docs.append({
              "sid":sid,"subject":subject,"topic":doc["title"],
              "source":doc["source"],"source_url":doc["url"],
              "topic_probability":float(probs[j]),
              "historical_similarity":float(sims[j].max()),
              "evidence_question_count":int((sims[j]>=0.38).sum()),
              "historical_examples":examples[:3],"knowledge_excerpt":doc["text"][:900]
            })
        # Deduplicate titles and avoid near-identical chunks dominating.
        subject_docs.sort(key=lambda x:(x["topic_probability"],x["historical_similarity"]),reverse=True)
        chosen=[]; seen=set()
        for item in subject_docs:
            key=re.sub(r"\W+","",item["topic"].lower())
            if key in seen: continue
            seen.add(key); chosen.append(item)
            if len(chosen)>=quota: break
        output.extend(chosen)
    return output

def save_outputs(root,metrics,forecast):
    import pandas as pd
    (root/"reports"/"backtest_metrics_knowledge.json").write_text(
        json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    rows=[]
    for rank,x in enumerate(forecast,1):
        examples=x["historical_examples"]
        rows.append({
          "subject":x["subject"],"rank_within_subject":sum(1 for z in rows if z["subject"]==x["subject"])+1,
          "topic":x["topic"],"estimated_topic_probability":round(x["topic_probability"],4),
          "historical_similarity":round(x["historical_similarity"],4),
          "historical_question_matches":x["evidence_question_count"],
          "knowledge_source":x["source"],"source_url":x["source_url"],
          "historical_examples":" || ".join(e["question"] for e in examples),
          "knowledge_excerpt":x["knowledge_excerpt"]
        })
    df=pd.DataFrame(rows)
    df.to_csv(root/"reports"/"52nd_special_knowledge_topic_forecast.csv",
              index=False,encoding="utf-8-sig")
    with open(root/"reports"/"52nd_special_knowledge_topic_forecast.txt","w",encoding="utf-8") as f:
        f.write("52ND SPECIAL BCS — KNOWLEDGE-ENHANCED TOPIC FORECAST\n")
        f.write("Scores are model estimates for topic/question-pattern relevance, not guarantees.\n")
        for sid,(name,_) in SUBJECTS.items():
            f.write("\n\n"+name.upper()+"\n"+"="*70+"\n")
            subset=[x for x in forecast if x["sid"]==sid]
            for i,x in enumerate(subset,1):
                f.write(f"\n{i}. {x['topic']} | estimated score {x['topic_probability']:.3f}\n")
                f.write(f"   Source: {x['source_url']}\n")
                f.write(f"   Why surfaced: similarity={x['historical_similarity']:.3f}; matched historical questions={x['evidence_question_count']}\n")
                f.write(f"   Knowledge: {x['knowledge_excerpt'][:650]}\n")
                for e in x["historical_examples"]:
                    f.write(f"   Historical example ({e['exam_slug']} Q{e['qnum']}): {e['question']}\n")
    return df

def main():
    import numpy as np, joblib
    root=setup()
    bank=get_bank(root)
    questions=load_questions(bank)
    say(f"Loaded {len(questions):,} historical questions across five target subjects.")
    pages=collect_knowledge(root)
    docs=make_chunks(pages)
    say(f"Prepared {len(docs):,} knowledge chunks from {len(pages):,} Wikimedia pages.")
    say("Loading multilingual semantic encoder (first run downloads model; cached on Drive)...")
    encoder=get_encoder(root)
    qcache=root/"models"/"question_embeddings.npz"
    dcache=root/"models"/"knowledge_embeddings.npz"
    qhash=hashlib.sha256((EMBED_MODEL+"|"+"|".join(q["question"] for q in questions)).encode()).hexdigest()
    dhash=hashlib.sha256((EMBED_MODEL+"|"+"|".join(d["title"]+d["text"][:200] for d in docs)).encode()).hexdigest()
    if qcache.exists():
        z=np.load(qcache)
        q_emb=z["embeddings"] if str(z["hash"])==qhash else None
    else: q_emb=None
    if q_emb is None:
        say("Encoding historical questions...")
        q_emb=encode_texts(encoder,[q["question"] for q in questions],query=True)
        np.savez_compressed(qcache,embeddings=q_emb,hash=qhash)
    if dcache.exists():
        z=np.load(dcache)
        d_emb=z["embeddings"] if str(z["hash"])==dhash else None
    else: d_emb=None
    if d_emb is None:
        say("Encoding knowledge material...")
        d_emb=encode_texts(encoder,[d["title"]+". "+d["text"] for d in docs],query=False)
        np.savez_compressed(dcache,embeddings=d_emb,hash=dhash)
    X,y,folds=build_fold_dataset(questions,docs,q_emb,d_emb)
    say(f"Chronological training rows: {len(y):,}; positive rate: {y.mean():.3f}")
    scaler,base,calibrator,metrics=train_forecaster(X,y,folds)
    say("\nChronological holdout metrics:")
    say(json.dumps(metrics,ensure_ascii=False,indent=2))
    forecast=final_topic_forecast(questions,docs,q_emb,d_emb,scaler,base,calibrator)
    model={"version":1,"embedding_model":EMBED_MODEL,"subjects":SUBJECTS,
           "questions":questions,"knowledge_pages":pages,"knowledge_chunks":docs,
           "question_embeddings":q_emb,"knowledge_embeddings":d_emb,
           "scaler":scaler,"classifier":base,"calibrator":calibrator,
           "trained_at":time.strftime("%Y-%m-%d %H:%M:%S")}
    modelpath=root/"models"/MODEL_NAME
    tmp=modelpath.with_suffix(".tmp"); joblib.dump(model,tmp,compress=3); tmp.replace(modelpath)
    df=save_outputs(root,metrics,forecast)
    say(f"\nSaved model: {modelpath}")
    say(f"Saved report: {root/'reports'/'52nd_special_knowledge_topic_forecast.csv'}")
    say(f"Forecast topics: {len(df)}")
    say("\nTop forecast topics by subject:")
    for sid,(name,_) in SUBJECTS.items():
        say("\n"+name)
        for x in [z for z in forecast if z["sid"]==sid][:8]:
            say(f"  {x['topic']} | score={x['topic_probability']:.3f} | source={x['source_url']}")
    say("\nThe model is trained and saved. Scores are topic-pattern estimates, not exact-question probabilities.")

if __name__=="__main__":
    main()
