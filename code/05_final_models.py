import json, joblib, pandas as pd, sys
sys.path.insert(0,'.')
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
import importlib.util
spec=importlib.util.spec_from_file_location("pp","01_preprocess.py")
# reuse clean() without re-running the script: copy of its definition
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
STOP=set(stopwords.words("english")); ST=PorterStemmer(); TK=RegexpTokenizer(r"[a-z]+")
def clean(text):
    t=str(text).lower().replace("newline_token"," ").replace("tab_token"," ")
    t=re.sub(r"https?://\S+|www\.\S+"," ",t); t=re.sub(r"@user|@\w+"," ",t); t=re.sub(r"[^a-z\s]"," ",t)
    return " ".join(ST.stem(w) for w in TK.tokenize(t) if len(w)>1 and w not in STOP)
ex={"twitter":["women are too stupid to drive and should just stay at home","had a lovely weekend with my family at the beach",
               "those people are inferior and do not belong in our country","so excited for the new season of my favourite show"],
    "wikipedia":["You are a complete idiot and nobody wants your edits here.","Thanks for fixing the citation, the article reads much better now.",
                 "Stop editing this page, you pathetic loser.","I think the second paragraph needs a better source."]}
out={}
for ds,p in [("twitter","data/twitter_clean.pkl"),("wikipedia","data/wiki_clean.pkl")]:
    d=pd.read_pickle(p)
    Xtr,Xte,ytr,yte=train_test_split(d.clean.values,d.label.values,test_size=0.3,stratify=d.label.values,random_state=42)
    m=make_pipeline(TfidfVectorizer(max_features=5000),LinearSVC(random_state=42,max_iter=5000)).fit(Xtr,ytr)
    yp=m.predict(Xte); out[ds]={"acc":accuracy_score(yte,yp),"f1":f1_score(yte,yp)}
    joblib.dump(m,f"models/{ds}_tfidf_svm.pkl")
    out[ds]["examples"]=[(t,int(m.predict([clean(t)])[0])) for t in ex[ds]]
print(json.dumps(out,indent=1)); json.dump(out,open("results_examples.json","w"),indent=1)
