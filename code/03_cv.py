"""Step 3: 5-fold stratified CV of the leading candidates (TF-IDF features, fitted inside each fold)."""
import json, os, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

SEED = 42
OUT = "results_cv.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}

def cands():
    return {
        "SVM": LinearSVC(random_state=SEED, max_iter=5000),
        "SVM (balanced)": LinearSVC(random_state=SEED, max_iter=5000, class_weight="balanced"),
        "DNN": MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, n_iter_no_change=3, max_iter=50, random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
    }

for ds, path in {"twitter": "data/twitter_clean.pkl", "wikipedia": "data/wiki_clean.pkl"}.items():
    df = pd.read_pickle(path); X = df["clean"].values; y = df["label"].values
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res.setdefault(ds, {})
    for name in cands():
        if name in res[ds]: continue
        t0 = time.time(); m = {"accuracy": [], "precision": [], "recall": [], "f1": []}
        for tr, te in skf.split(X, y):
            v = TfidfVectorizer(max_features=5000); Xtr = v.fit_transform(X[tr]); Xte = v.transform(X[te])
            clf = cands()[name]; clf.fit(Xtr, y[tr]); yp = clf.predict(Xte)
            p, r, f, _ = precision_recall_fscore_support(y[te], yp, average="binary", zero_division=0)
            m["accuracy"].append(accuracy_score(y[te], yp)); m["precision"].append(p); m["recall"].append(r); m["f1"].append(f)
        res[ds][name] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in m.items()}
        json.dump(res, open(OUT, "w"), indent=1)
        print(ds, name, {k: f"{a*100:.2f}±{b*100:.2f}" for k, (a, b) in res[ds][name].items()}, f"{time.time()-t0:.0f}s", flush=True)
print("DONE", flush=True)
