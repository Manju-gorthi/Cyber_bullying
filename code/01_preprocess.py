"""Step 1: load both datasets, build labels, clean text, save to disk."""
import re, json
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer

STOP = set(stopwords.words("english"))
STEM = PorterStemmer()
TOK = RegexpTokenizer(r"[a-z]+")
_cache = {}

def stem(w):
    s = _cache.get(w)
    if s is None:
        s = _cache[w] = STEM.stem(w)
    return s

def clean(text):
    t = str(text).lower()
    t = t.replace("newline_token", " ").replace("tab_token", " ")      # Wikipedia markers
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)                       # URLs
    t = re.sub(r"@user|@\w+", " ", t)                                  # mentions
    t = re.sub(r"[^a-z\s]", " ", t)                                    # punctuation, digits, symbols
    toks = TOK.tokenize(t)                                             # tokenization
    toks = [w for w in toks if len(w) > 1 and w not in STOP]           # stop words
    return " ".join(stem(w) for w in toks)                             # stemming

def dedup(df):
    """Remove empty texts, keep one copy of identical cleaned texts, drop texts that carry conflicting labels.
    Without this, the same text can sit in both train and test and inflate scores."""
    n0 = len(df)
    df = df[df["clean"].str.strip() != ""]
    n_empty = n0 - len(df)
    g = df.groupby("clean")["label"].nunique()
    conflicted = set(g[g > 1].index)
    df = df[~df["clean"].isin(conflicted)]
    n_conf = n0 - n_empty - len(df)
    df = df.drop_duplicates("clean", keep="first")
    return df, {"empty": int(n_empty), "conflicting_rows": int(n_conf), "duplicates": int(n0 - n_empty - n_conf - len(df)),
                "final": int(len(df)), "final_pos": int(df["label"].sum())}

stats = {}

# ---------------- Twitter ----------------
tw = pd.read_csv("data/twitter_train.csv")
stats["twitter_raw_rows"] = len(tw)
stats["twitter_columns"] = tw.columns.tolist()
stats["twitter_missing"] = int(tw.isna().sum().sum())
stats["twitter_dup_tweets"] = int(tw.duplicated("tweet").sum())
stats["twitter_pos"] = int((tw.label == 1).sum())
tw = tw[["label", "tweet"]].dropna()
tw["clean"] = tw["tweet"].map(clean)
tw, stats["twitter_dedup"] = dedup(tw)
tw.to_pickle("data/twitter_clean.pkl")

# ---------------- Wikipedia ----------------
c = pd.read_csv("data/attack_annotated_comments.tsv", sep="\t", index_col=0)
a = pd.read_csv("data/attack_annotations.tsv", sep="\t")
stats["wiki_comments"] = len(c)
stats["wiki_annotations"] = len(a)
stats["wiki_columns_comments"] = ["rev_id"] + c.columns.tolist()
stats["wiki_missing"] = int(c.isna().sum().sum())
lab = (a.groupby("rev_id")["attack"].mean() > 0.5).astype(int).rename("label")   # majority vote
wk = c.join(lab)[["comment", "year", "label"]].dropna()
stats["wiki_pos"] = int(wk.label.sum())
stats["wiki_dup_comments"] = int(wk.duplicated("comment").sum())
wk["clean"] = wk["comment"].map(clean)
wk, stats["wiki_dedup"] = dedup(wk)
wk.to_pickle("data/wiki_clean.pkl")

json.dump(stats, open("results_dataset_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
print(tw.head(3).to_string()); print(wk[["label", "clean"]].head(3).to_string())
