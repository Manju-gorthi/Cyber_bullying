"""Step 2: 3 feature extractors x 5 classifiers x 2 datasets. Resumable; results saved after every run."""
import json, os, pickle, time, sys
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from gensim.models import Word2Vec
from sklearn.preprocessing import StandardScaler

SEED = 42
MAXF = 5000
OUT = "results_main.json"
PRED = "predictions_main.pkl"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
preds = pickle.load(open(PRED, "rb")) if os.path.exists(PRED) else {}

DATA = {"twitter": "data/twitter_clean.pkl", "wikipedia": "data/wiki_clean.pkl"}

def w2v_features(train_txt, test_txt):
    sents = [t.split() for t in train_txt]
    m = Word2Vec(sents, vector_size=100, window=5, min_count=2, workers=1, epochs=5, seed=SEED)
    def avg(txts):
        X = np.zeros((len(txts), 100), dtype=np.float32)
        for i, t in enumerate(txts):
            v = [m.wv[w] for w in t.split() if w in m.wv]
            if v: X[i] = np.mean(v, axis=0)
        return X
    sc = StandardScaler()
    return sc.fit_transform(avg(train_txt)), sc.transform(avg(test_txt))

def models(feat):
    nb = GaussianNB() if feat == "Word2Vec" else MultinomialNB()
    return {
        "DNN": MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, n_iter_no_change=3,
                             max_iter=50, random_state=SEED),
        "SVM": LinearSVC(random_state=SEED, max_iter=5000),
        "RF": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
        "DT": DecisionTreeClassifier(random_state=SEED),
        "NB": nb,
    }

for ds, path in DATA.items():
    df = pd.read_pickle(path)
    X_tr_t, X_te_t, y_tr, y_te = train_test_split(df["clean"].values, df["label"].values, test_size=0.3,
                                                  stratify=df["label"].values, random_state=SEED)
    res.setdefault(ds, {})["split"] = {"train": int(len(y_tr)), "test": int(len(y_te)),
                                       "test_pos": int(y_te.sum()), "test_neg": int((y_te == 0).sum())}
    print(ds, res[ds]["split"], flush=True)
    for feat in ["BoW", "TF-IDF", "Word2Vec"]:
        t0 = time.time()
        if feat == "BoW":
            v = CountVectorizer(max_features=MAXF); Xtr = v.fit_transform(X_tr_t); Xte = v.transform(X_te_t)
        elif feat == "TF-IDF":
            v = TfidfVectorizer(max_features=MAXF); Xtr = v.fit_transform(X_tr_t); Xte = v.transform(X_te_t)
        else:
            Xtr, Xte = w2v_features(X_tr_t, X_te_t)
        print(f"  [{ds}] {feat} features ready {Xtr.shape} in {time.time()-t0:.0f}s", flush=True)
        for name, clf in models(feat).items():
            key = f"{feat}|{name}"
            if key in res[ds]: continue
            t1 = time.time()
            clf.fit(Xtr, y_tr)
            yp = clf.predict(Xte)
            p, r, f, _ = precision_recall_fscore_support(y_te, yp, average="binary", pos_label=1, zero_division=0)
            res[ds][key] = {"accuracy": accuracy_score(y_te, yp), "precision": p, "recall": r, "f1": f,
                            "cm": confusion_matrix(y_te, yp).tolist(), "seconds": round(time.time() - t1, 1)}
            preds[(ds, key)] = yp
            json.dump(res, open(OUT, "w"), indent=1); pickle.dump(preds, open(PRED, "wb"))
            print(f"  [{ds}] {key:16s} acc={res[ds][key]['accuracy']:.4f} P={p:.3f} R={r:.3f} F1={f:.3f} ({time.time()-t1:.0f}s)", flush=True)
    preds[(ds, "y_te")] = y_te
    preds[(ds, "X_te_text")] = X_te_t
    preds[(ds, "X_tr_text")] = X_tr_t
    pickle.dump(preds, open(PRED, "wb"))
print("DONE", flush=True)
