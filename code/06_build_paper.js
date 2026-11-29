const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle,
  AlignmentType, SectionType, Footer, PageNumber, VerticalAlign, LineRuleType,
} = require("docx");

const R = JSON.parse(fs.readFileSync("results_main.json"));
const CV = JSON.parse(fs.readFileSync("results_cv.json"));
const S = JSON.parse(fs.readFileSync("results_dataset_stats.json"));
const L = JSON.parse(fs.readFileSync("old_run/results_leakage.json"));
const EX = JSON.parse(fs.readFileSync("results_examples.json"));

// ---------- numbers ----------
const pc = (x, d = 1) => (x * 100).toFixed(d);
const get = (ds, f, m) => R[ds][`${f}|${m}`];
const T = { tot: S.twitter_raw_rows, fin: S.twitter_dedup.final, pos: S.twitter_dedup.final_pos, ...R.twitter.split };
const W = { tot: S.wiki_comments, fin: S.wiki_dedup.final, pos: S.wiki_dedup.final_pos, ...R.wikipedia.split };
const baseT = pc(T.test_neg / T.test), baseW = pc(W.test_neg / W.test);
const sT = get("twitter", "TF-IDF", "SVM"), sW = get("wikipedia", "TF-IDF", "SVM");
const nbT = get("twitter", "BoW", "NB");
const rfT = get("twitter", "TF-IDF", "RF"), rfW = get("wikipedia", "TF-IDF", "RF");
const mlT = get("twitter", "TF-IDF", "DNN"), mlW = get("wikipedia", "TF-IDF", "DNN");
const cvS = (ds, m) => CV[ds][m];
const pm = (a) => `${(a[0] * 100).toFixed(1)}±${(a[1] * 100).toFixed(1)}`;

// ---------- text helpers ----------
const FONT = "Times New Roman", SANS = "Calibri";
function runs(text, o = {}) {
  // **bold**, __italic__
  const out = []; const re = /(\*\*[^*]+\*\*|__[^_]+__)/g; let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: o.size || 20, ...o.run }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: o.size || 20, ...o.run }));
    else out.push(new TextRun({ text: t.slice(2, -2), italics: true, font: FONT, size: o.size || 20, ...o.run }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: o.size || 20, ...o.run }));
  return out;
}
const P = (text, o = {}) => new Paragraph({
  children: runs(text, o), alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: { before: o.before ?? 0, after: o.after ?? 100, line: o.line || 252 }, keepNext: o.keepNext, indent: o.indent,
});
const H = (text) => new Paragraph({ children: runs(text), spacing: { before: 140, after: 80 }, keepNext: true });
const HI = (text) => new Paragraph({ children: [new TextRun({ text, italics: true, font: FONT, size: 20 })], alignment: AlignmentType.CENTER, spacing: { before: 140, after: 80 }, keepNext: true });
const SH = (text) => new Paragraph({ children: [new TextRun({ text, bold: true, font: FONT, size: 20 })], spacing: { before: 100, after: 60 }, keepNext: true });
const BUL = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 50, line: 252 } });
const CAP = (text) => new Paragraph({ children: runs(text, { size: 18 }), alignment: AlignmentType.CENTER, spacing: { before: 40, after: 140 } });
const TCAP = (text) => new Paragraph({ children: runs(text, { size: 18 }), alignment: AlignmentType.CENTER, spacing: { before: 100, after: 60 }, keepNext: true });

function pngSize(p) { const b = fs.readFileSync(p); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
function IMG(file, widthIn) {
  const [w, h] = pngSize(file); const px = Math.round(widthIn * 96);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 0 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: px, height: Math.round(px * h / w) },
      altText: { title: file, description: file, name: file } })] });
}

const COLW = 4860; // one text column in DXA
const bd = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: bd, bottom: bd, left: bd, right: bd };
function table(widths, rows, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({ cantSplit: true, tableHeader: ri === 0, children: r.map((c, ci) => {
      const bold = ri === 0 || (typeof c === "object" && c.b);
      const txt = typeof c === "object" ? c.t : c;
      return new TableCell({ borders, width: { size: widths[ci], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "E7E6E6", color: "auto" } : undefined,
        margins: { top: 20, bottom: 20, left: 50, right: 50 },
        children: [new Paragraph({ alignment: ci === 0 && !o.centerFirst ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: [new TextRun({ text: String(txt), bold, font: FONT, size: o.size || 16 })] })] });
    }) })),
  });
}

// ---------- tables ----------
const FEATS = ["BoW", "TF-IDF", "Word2Vec"], MODS = [["SVM", "SVM"], ["RF", "RF"], ["DNN", "MLP"], ["DT", "DT"], ["NB", "NB"]];
function cmpTable(ds) {
  let best = -1; for (const f of FEATS) for (const [k] of MODS) best = Math.max(best, get(ds, f, k).accuracy);
  const rows = [["Classifier", "BoW", "TF-IDF", "Word2Vec"]];
  for (const [k, n] of MODS) rows.push([n, ...FEATS.map((f) => { const r = get(ds, f, k); const t = `${pc(r.accuracy)} / ${pc(r.f1)}`; return r.accuracy === best ? { t, b: true } : t; })]);
  return table([1000, 1287, 1287, 1286], rows);
}
const dsTable = table([1500, 1680, 1680], [
  ["", "Twitter", "Wikipedia"],
  ["Source", "Hate speech tweets", "Talk page comments"],
  ["Original size", `${T.tot.toLocaleString()} tweets`, `${W.tot.toLocaleString()} comments`],
  ["After cleaning and de-duplication", `${T.fin.toLocaleString()}`, `${W.fin.toLocaleString()}`],
  ["Attack class", `${T.pos.toLocaleString()} (${pc(T.pos / T.fin)}%)`, `${W.pos.toLocaleString()} (${pc(W.pos / W.fin)}%)`],
  ["Training set (70%)", `${T.train.toLocaleString()}`, `${W.train.toLocaleString()}`],
  ["Test set (30%)", `${T.test.toLocaleString()} (${T.test_pos} attacks)`, `${W.test.toLocaleString()} (${W.test_pos.toLocaleString()} attacks)`],
]);
const cvRows = [["Dataset / model", "Acc.", "Prec.", "Rec.", "F1"]];
for (const [ds, nm] of [["twitter", "Twitter"], ["wikipedia", "Wikipedia"]])
  for (const m of ["SVM", "SVM (balanced)", "RF", "DNN"]) {
    const c = cvS(ds, m); cvRows.push([`${nm}: ${m === "DNN" ? "MLP" : m}`, pm(c.accuracy), pm(c.precision), pm(c.recall), pm(c.f1)]);
  }
const cvTable = table([1500, 840, 840, 840, 840], cvRows);

// ---------- content ----------
const body = [];
const add = (...x) => body.push(...x);

add(P(`**ABSTRACT-** Cyberbullying is a serious online problem that affects people of all ages and can lead to distress and, in the worst cases, loss of life. Social media platforms therefore need automatic tools to help moderate harmful content. This study uses two public datasets: hate speech tweets from Twitter (${T.fin.toLocaleString()} unique tweets after cleaning) and personal attacks in Wikipedia talk page comments (${W.fin.toLocaleString()} unique comments after cleaning). Three feature extraction methods (Bag-of-Words, TF-IDF and Word2Vec) and five classifiers (linear SVM, Random Forest, multilayer perceptron, Decision Tree and Naive Bayes) were compared. TF-IDF features with a linear SVM gave the best overall results: ${pc(sT.accuracy)}% accuracy (F1 ${pc(sT.f1)}%) on Twitter and ${pc(sW.accuracy)}% accuracy (F1 ${pc(sW.f1)}%) on Wikipedia. A model that always predicts "no attack" already reaches ${baseT}% and ${baseW}%, so precision, recall and F1 are reported along with accuracy.`, { run: {} }));
add(P(`Keywords: cyberbullying, machine learning, text classification, feature extraction, TF-IDF, support vector machine, random forest.`, { after: 140, run: { bold: true, italics: true } }));

add(H("1. INTRODUCTION"));
add(P(`Social media is now one of the main ways in which people communicate, and its use has grown quickly over the years. Along with its benefits, it has also made it easy to behave unethically towards others [1]. Cyberbullying is the use of technology to harass, threaten or attack another person. It is common among teenagers and young adults, and in an online setting it is often hard to tell whether someone is joking or really intends harm. Victims are frequently told to ignore it or "not take it too seriously" [2]. Cyberbullying can have serious consequences for a person's mental health and, in extreme cases, can put life at risk [3]. Such behaviour should therefore be detected and stopped as early as possible, which is difficult to do by hand on platforms with millions of posts.`));

add(H("2. OBJECTIVE"));
add(P(`The objective of this work is to detect cyberbullying in social network text using machine learning. Two types of harmful content are studied: hate speech in tweets on Twitter and personal attacks in comments on Wikipedia talk pages. Each is treated as a binary classification problem (attack or no attack). The study compares three feature extraction methods and five classifiers on both datasets under the same conditions, and reports precision, recall and F1-score in addition to accuracy.`));

add(H("3. LITERATURE SURVEY"));
add(P(`Ting et al. [4] proposed a social network mining approach to cyberbullying detection built on three techniques: keyword matching, concept mining and social network analysis. Galán-García et al. [5] addressed the problem of anonymity on social networks. They used supervised machine learning on the content of tweets to link fake (troll) profiles with real profiles in the same network, and applied the method to a real case of cyberbullying in a school. Mangaonkar et al. [6] argued that cyberbullying should be detected in real time rather than offline, and proposed collaborative detection in which several detection nodes, each using a different or similar algorithm, share and combine their results.`));
add(P(`Zhao et al. [7] noted that many earlier methods treat the task as plain text classification and ignore bullying-specific characteristics. They expanded a list of predefined offensive words using word embeddings, gave these words extra weight in the feature representation and used a linear SVM, which gave better results than several baseline text representations on a Twitter dataset. Banerjee et al. [8] used a convolutional neural network for cyberbullying detection on social media text. Other studies have used classical machine learning [9], pre-trained BERT models [10], deep learning models [11], [12] and cyberbullying identification tools [13]. Hate speech on Twitter has been studied in [14] and [15], and the Wikipedia personal attack data used here was introduced in [16]. Reviews of text mining and deep learning approaches are given in [17], [19] and [20].`));

add(SH("3.1 EXISTING SYSTEM"));
add(P(`Existing approaches fall mainly into three groups. The first uses keyword or rule-based matching, which is simple but misses attacks that use no listed word and flags harmless text that contains one [4]. The second uses supervised machine learning on hand-chosen features, for example linguistic features, user profile features or embedding-based features [5], [7]. The third uses neural networks such as CNNs and pre-trained language models, which can learn features automatically but need more data and computing power [8], [10], [12]. Real-time and collaborative designs have also been proposed [6].`));
add(SH("3.2 Disadvantages of Existing Systems"));
add(BUL(`Keyword and rule-based methods depend on word lists that must be updated by hand, and they cannot handle context.`));
add(BUL(`Accuracy alone can be misleading on imbalanced data. A model that predicts "no attack" for every post already scores ${baseT}% (Twitter) and ${baseW}% (Wikipedia) in this study, while finding no attacks at all.`));
add(BUL(`Identical or near-identical posts (for example retweets) can appear in both the training and test sets, which inflates the reported scores. This study measured this effect and removed it (Section 5).`));
add(BUL(`A method tested on a single dataset may not work for other kinds of abusive text, so this study uses two different datasets.`));

add(H("4. PROPOSED SYSTEM"));
add(P(`This work treats cyberbullying detection as a binary classification problem on two types of abusive text: hate speech on Twitter and personal attacks on Wikipedia. The text is cleaned and converted into numerical features (Bag-of-Words, TF-IDF or averaged Word2Vec vectors), and five classifiers are trained and compared on identical data splits. The proposed system uses TF-IDF features with a linear Support Vector Machine (SVM) for both datasets, because it gave the best or equal-best accuracy on both (Section 5), and it trains in about a second on a single CPU core.`));
add(P(`A linear SVM finds the hyperplane that separates the two classes with the largest margin in the feature space [26]. A Random Forest is a collection of decision trees, each trained on a random sample of the data and features, whose votes are combined to give the final class [27]. A decision tree makes predictions using a sequence of rules learned from the feature values. Both were compared with the SVM, together with a multilayer perceptron (MLP, one hidden layer of 64 units) and Naive Bayes.`));
add(SH("4.1 Advantages of Proposed System"));
add(BUL(`One pipeline is applied to two very different text sources, and every combination of feature method and classifier is tested under the same conditions.`));
add(BUL(`The evaluation reports precision, recall and F1-score, compares against the always-"no attack" baseline, removes duplicate texts so that no text appears in both training and test data, and confirms the main results with 5-fold cross-validation.`));
add(BUL(`The SVM with TF-IDF is fast to train and easy to save and reuse, and a class-weighted version can be used when higher recall is more important than precision (Table 4).`));
add(SH("4.2 GOALS"));
add(P(`The main goals of this work are:`, { after: 40 }));
add(BUL(`To build a binary classifier that labels a Twitter or Wikipedia text as attack or no attack.`));
add(BUL(`To compare three feature extraction methods and five classifiers on both datasets under identical conditions.`));
add(BUL(`To evaluate the results honestly, using precision, recall, F1-score, a majority-class baseline, duplicate removal and cross-validation.`));
add(BUL(`To save the trained models so that they can be reused for prediction on new text.`));

add(SH("4.3 MODULES"));
add(P(`The system is implemented as the following modules: Data Collection, Dataset, Data Preparation, Model Selection, Analysis and Prediction, Accuracy on the test set, and Saving the Trained Model.`, { after: 60 }));
add(SH("Data Collection:"));
add(P(`Collecting data is the first step in building a machine learning model, and the quality and amount of data strongly affect the result. Both datasets are publicly available and were downloaded from GitHub: the Twitter hate speech data [21] and the Wikipedia personal attacks data from the Wikipedia Detox project [16], [22].`));
add(SH("Dataset:"));
add(P(`**Twitter.** The file contains ${T.tot.toLocaleString()} tweets in three columns: id (unique identifier), label (1 = racist or sexist hate speech, 0 = not hate speech) and tweet (the text). There are no missing values. ${S.twitter_pos.toLocaleString()} tweets (${pc(S.twitter_pos / T.tot)}%) are labelled as attacks.`));
add(P(`**Wikipedia.** The data has two files. The comments file has ${W.tot.toLocaleString()} comments with six columns besides the revision id (comment text, year, logged_in, ns, sample and split). The annotations file has ${S.wiki_annotations.toLocaleString()} labels given by crowd workers, with about ten workers per comment. A comment is labelled as an attack when more than half of its annotators marked it as an attack, which gives ${S.wiki_pos.toLocaleString()} attack comments (${pc(S.wiki_pos / W.tot)}%).`));
add(SH("Data Preparation:"));
add(P(`The following steps were applied to both datasets, in this order:`, { after: 40 }));
add(BUL(`Convert the text to lower case and remove special markers (Wikipedia NEWLINE and TAB tokens), web links, user mentions, numbers and extra characters.`));
add(BUL(`Remove punctuation and tokenize the text into words.`));
add(BUL(`Remove stop words (very common words such as "the" and "is").`));
add(BUL(`Stem the words with the Porter stemmer [25].`));
add(BUL(`Remove texts that are empty after cleaning, texts that appear with conflicting labels, and repeated copies of the same cleaned text.`));
add(BUL(`Convert the text to features using Bag-of-Words (word counts), TF-IDF, or the average of Word2Vec word vectors [18]. Count and TF-IDF features use the 5,000 most frequent words; Word2Vec vectors have 100 dimensions.`));
add(P(`Removing empty, conflicting and duplicate texts reduced the Twitter data from ${T.tot.toLocaleString()} to ${T.fin.toLocaleString()} tweets and the Wikipedia data from ${W.tot.toLocaleString()} to ${W.fin.toLocaleString()} comments. Table 1 summarises both datasets.`));
add(TCAP("Table 1. Summary of the datasets"), dsTable, new Paragraph({ spacing: { after: 80 }, children: [] }));
add(SH("Model Selection:"));
add(P(`Five classifiers from scikit-learn [23] were used with default settings unless stated: linear SVM, Random Forest (100 trees), multilayer perceptron (one hidden layer of 64 units, early stopping), Decision Tree, and Naive Bayes (multinomial for count and TF-IDF features, Gaussian for Word2Vec). Word2Vec vectors were trained with Gensim [24] on the training texts only and standardised before use. Each dataset was split into 70% training and 30% test data with the same stratified random split (random seed 42) for all models.`));
add(SH("Analysis and Prediction:"));
add(P(`Each model learns from the cleaned text of the training set and predicts a binary label: 1 (attack) or 0 (no attack). Results are measured on the unseen test set with accuracy, precision, recall and F1-score of the attack class.`));
add(SH("Accuracy on Test Set:"));
add(P(`The proposed SVM with TF-IDF features reached ${pc(sT.accuracy, 2)}% accuracy on the Twitter test set and ${pc(sW.accuracy, 2)}% on the Wikipedia test set. Detailed results are given in Section 5.`));
add(SH("Saving the Trained Model:"));
add(P(`The trained TF-IDF and SVM pipeline of each dataset was saved as a pickle (.pkl) file using the joblib library, so that it can be loaded and used for prediction without retraining. Pickle files should only be loaded from trusted sources.`));

add(HI("SYSTEM IMPLEMENTATION"));
add(SH("System Architecture"));
add(P(`Fig. 4.1 shows the architecture. The Twitter and Wikipedia datasets are cleaned and pre-processed, features are extracted, the classifiers are trained on the training set, and each text in the test set is predicted as attack or no attack. The predictions are then used to compute the performance measures and graphs.`));
add(IMG("fig/fig41_architecture.png", 3.3));
add(CAP("Fig 4.1 System architecture"));

add(H("5. RESULT AND DISCUSSION"));
add(P(`**Experimental setup.** Three feature extraction methods and five classifiers were tested on each dataset (30 experiments). The experiments used Python with scikit-learn [23] and Gensim [24] on a single CPU core. Accuracy is the share of correct predictions. For the attack class, precision is the share of predicted attacks that are real attacks, recall is the share of real attacks that are found, and F1 is the harmonic mean of the two. Because attacks are a small minority (${pc(T.pos / T.fin)}% of tweets and ${pc(W.pos / W.fin)}% of comments), a model that always predicts "no attack" would score ${baseT}% accuracy on the Twitter test set and ${baseW}% on the Wikipedia test set, but would find no attacks at all. Accuracy should therefore be read together with F1.`));
add(TCAP("Table 2. Twitter test set: accuracy / F1 (%). Best accuracy in bold."), cmpTable("twitter"), new Paragraph({ spacing: { after: 60 }, children: [] }));
add(TCAP("Table 3. Wikipedia test set: accuracy / F1 (%). Best accuracy in bold."), cmpTable("wikipedia"), new Paragraph({ spacing: { after: 80 }, children: [] }));

add(P(`**Twitter hate speech.** TF-IDF with the linear SVM gave the highest accuracy (${pc(sT.accuracy, 2)}%, precision ${pc(sT.precision)}%, recall ${pc(sT.recall)}%, F1 ${pc(sT.f1)}%). Random Forest and the MLP with TF-IDF were close in accuracy (${pc(rfT.accuracy)}% and ${pc(mlT.accuracy)}%) but lower in F1. Naive Bayes with Bag-of-Words had the highest F1 (${pc(nbT.f1)}%) but lower accuracy (${pc(nbT.accuracy)}%), so it is no better than the SVM overall. Fig. 5.1 shows that the SVM finds ${sT.cm[1][1]} of the ${T.test_pos} attacks in the test set, misses ${sT.cm[1][0]} and wrongly flags ${sT.cm[0][1]} harmless tweets. Its accuracy is only ${(parseFloat(pc(sT.accuracy)) - parseFloat(baseT)).toFixed(1)} points above the always-"no attack" baseline of ${baseT}%.`));
add(IMG("fig/fig51_cm_twitter.png", 2.6));
add(CAP("Fig 5.1 Confusion matrix of hate speech on Twitter (TF-IDF + SVM)"));
add(P(`**Wikipedia personal attacks.** TF-IDF with SVM and TF-IDF with the MLP gave almost the same accuracy (${pc(sW.accuracy)}% and ${pc(mlW.accuracy)}%), and their F1 values (${pc(sW.f1)}% and ${pc(mlW.f1)}%) differ by less than one point. Random Forest was slightly lower (accuracy ${pc(rfW.accuracy)}%, F1 ${pc(rfW.f1)}%). The SVM (Fig. 5.2) finds ${sW.cm[1][1].toLocaleString()} of ${W.test_pos.toLocaleString()} attacks, misses ${sW.cm[1][0].toLocaleString()} and wrongly flags ${sW.cm[0][1]} comments, with precision ${pc(sW.precision)}% and recall ${pc(sW.recall)}%. This is ${(parseFloat(pc(sW.accuracy)) - parseFloat(baseW)).toFixed(1)} points above the baseline of ${baseW}%.`));
add(IMG("fig/fig52_cm_wikipedia.png", 2.6));
add(CAP("Fig 5.2 Confusion matrix of Wikipedia personal attacks (TF-IDF + SVM)"));
add(P(`**Class distribution.** Figs. 5.3 and 5.4 show that attacks are a minority in both datasets, which is why accuracy alone can mislead.`));
add(IMG("fig/fig53_pie_wikipedia.png", 2.4));
add(CAP("Fig 5.3 Wikipedia personal attacks"));
add(IMG("fig/fig54_pie_twitter.png", 2.4));
add(CAP("Fig 5.4 Hate speech on Twitter"));
add(P(`**Feature methods.** Bag-of-Words and TF-IDF gave clearly better F1 than averaged Word2Vec for almost every classifier (Fig. 5.5). With Word2Vec on Twitter, the SVM, Random Forest and MLP found few attacks (F1 of ${pc(get("twitter", "Word2Vec", "SVM").f1)}%, ${pc(get("twitter", "Word2Vec", "RF").f1)}% and ${pc(get("twitter", "Word2Vec", "DNN").f1)}%), and the MLP predicted "no attack" for every tweet. A likely reason is that averaging the vectors of all words in a text blurs the few words that signal an attack, and Word2Vec vectors trained on a small corpus are less informative than word counts.`));
add(IMG("fig/fig55_f1_comparison.png", 3.0));
add(CAP("Fig 5.5 F1-score of all feature and classifier combinations"));
add(P(`**Cross-validation.** To check that the choice of model does not depend on one lucky split, the leading candidates with TF-IDF features were also evaluated with 5-fold cross-validation on the full cleaned data (Table 4). The SVM is best or within one standard deviation of the best on both datasets, Random Forest is slightly lower, and the MLP is similar to the SVM on Wikipedia but lower on Twitter. A class-weighted SVM finds more attacks (recall ${pm(cvS("twitter", "SVM (balanced)").recall)}% on Twitter and ${pm(cvS("wikipedia", "SVM (balanced)").recall)}% on Wikipedia) but flags many more harmless texts, so its precision and F1 are lower. It is useful when missing an attack is more costly than a false alarm.`));
add(TCAP("Table 4. 5-fold cross-validation, TF-IDF features (mean±std, %)"), cvTable, new Paragraph({ spacing: { after: 80 }, children: [] }));
add(P(`**Effect of duplicate texts.** Before duplicates were removed, ${pc(L.twitter.overlap / L.twitter.test, 1)}% of the Twitter test tweets and ${pc(L.wikipedia.overlap / L.wikipedia.test, 1)}% of the Wikipedia test comments had an identical cleaned copy in the training set. For the SVM on Twitter, this raised the F1-score from ${L.twitter["TF-IDF|SVM"].f1_nonoverlap.toFixed(1)}% on the unseen tweets to 67.2% on the full test set. Removing duplicates before splitting avoids this inflated estimate, and all results above are on the de-duplicated data.`));
add(P(`**Limitations.** (1) Recall on Twitter is below 50%, so more than half of the hate tweets in the test set were missed. In a small manual check with two hand-written hateful sentences, the Twitter model labelled both as "no attack". The Wikipedia model labelled two hand-written insulting comments as attacks and two polite comments as no attack. (2) The Twitter labels cover only racist and sexist hate speech, and the Wikipedia labels come from crowd-worker majority votes, so both contain some label noise. (3) Only English text was used. (4) No hyperparameter tuning was done, and the best model was chosen from test-set results and then checked with cross-validation. (5) Results on these datasets may not carry over to other platforms.`));

add(H("6. CONCLUSION"));
add(P(`Cyberbullying is harmful and can lead to serious distress, so automatic detection tools are needed on social media. This study compared three feature extraction methods and five classifiers on two public datasets, Twitter hate speech and Wikipedia personal attacks. TF-IDF features with a linear SVM gave the best or equal-best accuracy on both: ${pc(sT.accuracy)}% on Twitter (F1 ${pc(sT.f1)}%) and ${pc(sW.accuracy)}% on Wikipedia (F1 ${pc(sW.f1)}%). Bag-of-Words and TF-IDF worked better than averaged Word2Vec, and Random Forest was close to, but not better than, the SVM. Because attacks are rare, accuracy is only a few points above the always-"no attack" baseline, and recall is the weak point (${pc(sT.recall)}% on Twitter and ${pc(sW.recall)}% on Wikipedia). Reporting precision, recall and F1, and removing duplicate texts, are therefore essential for honest evaluation of such systems.`));
add(HI("FUTURE SCOPE"));
add(P(`Future work will (1) improve recall with class weighting, threshold tuning and more labelled data, (2) test transformer models such as BERT [10], (3) evaluate how well a model trained on one platform works on another, (4) extend the method to other languages, since social networks are not limited to one language, and (5) study patterns of user behaviour over several posts instead of single posts. More research in schools and other communities is also needed to find the best ways of preventing cyberbullying.`));

const refs = [
  `Vydia, V., Irliana, N. and Savitri, A.D., 2014. Pengaruh sosial media terhadap komunikasi interpersonal dan cyberbullying pada remaja. Jurnal Transformatika, 12(1), pp.14-18.`,
  `Lowry, P.B., Zhang, J., Wang, C. and Siponen, M., 2016. Why do adults engage in cyberbullying on social media? An integration of online disinhibition and deindividuation effects with the social structure and social learning model. Information Systems Research, 27(4), pp.962-986.`,
  `Walrave, M., Van Ouytsel, J. and Ponnet, K., 2020. Aggression through mobile communication: unraveling its motives and consequences.`,
  `I. H. Ting, W. S. Liou, D. Liberona, S. L. Wang, and G. M. T. Bermudez, "Towards the detection of cyberbullying based on social network mining techniques," in Proc. 4th Int. Conf. on Behavioral, Economic, and Socio-Cultural Computing (BESC), 2017, doi: 10.1109/BESC.2017.8256403.`,
  `P. Galán-García, J. G. de la Puerta, C. L. Gómez, I. Santos, and P. G. Bringas, "Supervised machine learning for the detection of troll profiles in twitter social network: Application to a real case of cyberbullying," 2014, doi: 10.1007/978-3-319-01854-6_43.`,
  `A. Mangaonkar, A. Hayrapetian, and R. Raje, "Collaborative detection of cyberbullying behavior in Twitter data," 2015, doi: 10.1109/EIT.2015.7293405.`,
  `R. Zhao, A. Zhou, and K. Mao, "Automatic detection of cyberbullying on social networks based on bullying features," 2016, doi: 10.1145/2833312.2849567.`,
  `V. Banerjee, J. Telavane, P. Gaikwad, and P. Vartak, "Detection of Cyberbullying Using Deep Neural Network," 2019, doi: 10.1109/ICACCS.2019.8728378.`,
  `K. Reynolds, A. Kontostathis, and L. Edwards, "Using machine learning to detect cyberbullying," 2011, doi: 10.1109/ICMLA.2011.152.`,
  `J. Yadav, D. Kumar, and D. Chauhan, "Cyberbullying Detection using Pre-Trained BERT Model," 2020, doi: 10.1109/ICESC48915.2020.9155700.`,
  `M. Dadvar and K. Eckert, "Cyberbullying Detection in Social Networks Using Deep Learning Based Models; A Reproducibility Study," arXiv, 2018.`,
  `S. Agrawal and A. Awekar, "Deep learning for detecting cyberbullying across multiple social media platforms," arXiv, 2018.`,
  `Y. N. Silva, C. Rich, and D. Hall, "BullyBlocker: Towards the identification of cyberbullying in social networking sites," 2016, doi: 10.1109/ASONAM.2016.7752420.`,
  `Z. Waseem and D. Hovy, "Hateful Symbols or Hateful People? Predictive Features for Hate Speech Detection on Twitter," 2016, doi: 10.18653/v1/n16-2013.`,
  `T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated hate speech detection and the problem of offensive language," 2017.`,
  `E. Wulczyn, N. Thain, and L. Dixon, "Ex machina: Personal attacks seen at scale," 2017, doi: 10.1145/3038912.3052591.`,
  `A. Yadav and D. K. Vishwakarma, "Sentiment analysis using deep learning architectures: a review," Artif. Intell. Rev., vol. 53, no. 6, 2020, doi: 10.1007/s10462-019-09794-5.`,
  `T. Mikolov, K. Chen, G. Corrado, and J. Dean, "Efficient estimation of word representations in vector space," 2013.`,
  `Chandrasekaran, S., Singh Pundir, A.K. and Lingaiah, T.B., 2022. Deep learning approaches for cyberbullying detection and classification on social media. Computational Intelligence and Neuroscience, 2022.`,
  `Bayari, R. and Bensefia, A., 2021. Text mining techniques for cyberbullying detection: state of the art. Adv. Sci. Technol. Eng. Syst. J, 6, pp.783-790.`,
  `R. Sharma, "Twitter-Sentiment-Analysis" (train_tweet.csv), GitHub repository, github.com/sharmaroshan/Twitter-Sentiment-Analysis. Accessed Nov. 2026.`,
  `Wikipedia Detox "attack" files (attack_annotated_comments.tsv, attack_annotations.tsv) from [16], copy used: J. Lozensky, "Personal_Attack_NLP_Classifier," GitHub repository, github.com/JLozensky/Personal_Attack_NLP_Classifier. Accessed Nov. 2026.`,
  `F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825-2830, 2011.`,
  `R. Řehůřek and P. Sojka, "Software framework for topic modelling with large corpora," in Proc. LREC 2010 Workshop on New Challenges for NLP Frameworks, 2010, pp. 45-50.`,
  `M. F. Porter, "An algorithm for suffix stripping," Program, vol. 14, no. 3, pp. 130-137, 1980.`,
  `C. Cortes and V. Vapnik, "Support-vector networks," Machine Learning, vol. 20, no. 3, pp. 273-297, 1995.`,
  `L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.`,
];
add(HI("REFERENCES"));
refs.forEach((r, i) => add(new Paragraph({ children: [new TextRun({ text: `[${i + 1}] ${r}`, font: FONT, size: 17 })], alignment: AlignmentType.JUSTIFIED, spacing: { after: 40, line: 240 }, indent: { left: 360, hanging: 360 } })));

// ---------- title block ----------
const titleBlock = [
  new Paragraph({ children: [new TextRun({ text: "DETECTION OF CYBERBULLYING ON SOCIAL MEDIA USING MACHINE LEARNING", font: SANS, size: 44 })], spacing: { after: 160, line: 300, lineRule: LineRuleType.AUTO } }),
  new Paragraph({ children: [
    new TextRun({ text: "*", bold: true, font: SANS, size: 20 }), new TextRun({ text: "1", bold: true, font: SANS, size: 20, superScript: true }), new TextRun({ text: "Dr. R. Sundar, ", bold: true, font: SANS, size: 20 }),
    ...[["2", "G M Pujitha"], ["3", "D Nethravathi"], ["4", "M Nikhila"], ["5", "M Sreedhar Reddy"]].flatMap(([n, nm], i) => [
      new TextRun({ text: n, bold: true, font: SANS, size: 20, superScript: true }), new TextRun({ text: nm + (i < 3 ? ", " : ""), bold: true, font: SANS, size: 20 })]),
  ], spacing: { after: 140 }, indent: { left: 360 } }),
];
const aff = (sup, text) => new Paragraph({ children: [new TextRun({ text: sup, font: FONT, size: 19, superScript: true }), new TextRun({ text, font: FONT, size: 19 })], spacing: { after: 90 } });
titleBlock.push(
  aff("1", "Assistant Professor, Department of Computer Science & Engineering, Madanapalle Institute of Technology & Science, Madanapalle, Andhra Pradesh. apcesundar@gmail.com"),
  aff("2", "U.G. Student, Department of Computer Science & Engineering, Madanapalle Institute of Technology & Science, Madanapalle, 20691A05C4@mits.ac.in"),
  aff("3", "U.G. Student, Department of Computer Science & Engineering, Madanapalle Institute of Technology & Science, Madanapalle, 20691A05C8@mits.ac.in"),
  aff("4", "U.G. Student, Department of Computer Science & Engineering, Madanapalle Institute of Technology & Science, Madanapalle, 20691A05C9@mits.ac.in"),
  aff("5", "U.G. Student, Department of Computer Science & Engineering, Madanapalle Institute of Technology & Science, Madanapalle, 21695A05G7@mits.ac.in"),
  new Paragraph({ children: [new TextRun({ text: "*Corresponding Author: apcesundar@gmail.com", font: FONT, size: 19 })], spacing: { after: 140 } }),
);

const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } };
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] });
const doc = new Document({
  creator: "", title: "Detection of Cyberbullying on Social Media Using Machine Learning",
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: "bullet", text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] },
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  sections: [
    { properties: { page }, footers: { default: footer }, children: titleBlock },
    { properties: { type: SectionType.CONTINUOUS, page, column: { count: 2, space: 360 } }, footers: { default: footer }, children: body },
  ],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync("paper_updated.docx", b); console.log("written", b.length); });
