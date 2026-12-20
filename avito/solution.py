import argparse, json, math, re
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

NUM = r"\d+(?:[ \u00a0.,']\d{3}(?!\d))*(?:[.,]\d+)?"
WORD = (r"(?:пол ?миллиона|пол ?ляма|полтора|полторы|полтинник\w*|двести ?писят|один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|десятк\w|"
        r"\w+надцать|двадцать|тридцать|сорок|п[яи]т[ьи]?десят|пятьсят|писят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|сотк\w|сотни|сотен|двести|триста|тр[её]хсот|четыреста|"
        r"\w+сот|пятерк\w|пят[её]рк\w|единичк\w|пару|миллион\w*|мильон\w*|милион\w*|лям\w*|лямон\w*|лимон\w*|тысяч\w*|тыщ\w*)(?![а-яё])")
UNIT = (r"(?:(?:миллион\w*|мильон\w*|милион\w*|млн\.?|лям\w*|лимон\w*|тысяч\w*|тыщ\w*|тыс\.?|т\.\s?р\.?|тр\.?|к|k|т\.?|м)(?![а-яёa-z]))")
CUR = r"(?:(?:рубл\w*|руб\.?|рэ|р\.?)(?![а-яёa-z])|₽)"
RX_NUM = re.compile(rf"(?<![\d])({NUM})([ \u00a0]?{UNIT})?([ \u00a0]?{CUR})?", re.I)
RX_WORD = re.compile(rf"(?<![а-яё]){WORD}(?:[ ]{WORD})*(?:[ ]?{CUR})?", re.I)

def candidates(text):
    spans = set()
    for m in RX_NUM.finditer(text):
        s = m.start()
        for e in {m.end(1), m.end(2), m.end(3), m.end()}:
            if e > s:
                spans.add((s, e))
                if text[e-1] == ".": spans.add((s, e-1))
    for m in re.finditer(rf"(?<![а-яё])(?:тысяч|тыс\.?) ?{NUM}", text, re.I):
        spans.add((m.start(), m.end()))
    for m in RX_WORD.finditer(text):
        spans.add((m.start(), m.end()))
    return sorted(spans)

def value(s):
    s = s.lower().replace("\u00a0", " ")
    m = re.search(NUM, s)
    if m:
        x = re.sub(r"[ '](?=\d{3})|[.,](?=\d{3}(?!\d))", "", m.group()).replace(",", ".")
        try: x = float(x)
        except ValueError: x = 0.0
        rest = s[m.end():].strip()
    else:
        x, rest = 1.0, s
    if re.match(r"(м|млн|милл?и?|мильон|лям|лимон)", rest): x *= 1e6
    elif re.match(r"(т|к|k|тыс|тыщ)", rest): x *= 1e3
    return x

def build(df):
    rows, left, right, reply = [], [], [], []
    for i, (vert, payload) in enumerate(zip(df.vertical, df.payload)):
        msgs = json.loads(payload)
        seller = [value(m.group()) for x in msgs if x["side"] for m in RX_NUM.finditer(x["text"])]
        found = [(j, s, e, x["text"][s:e]) for j, x in enumerate(msgs) if not x["side"] for s, e in candidates(x["text"])]
        vals = [value(c[3]) for c in found]
        big = [v for v in vals if v >= 100]
        for (j, s, e, span), v in zip(found, vals):
            t = msgs[j]["text"]
            prev = next((x["text"] for x in msgs[:j][::-1] if x["side"]), "")
            nxt = next((x["text"] for x in msgs[j+1:] if x["side"]), "")
            left.append((prev[-60:] + " | " + t[max(0, s-50):s]).lower())
            right.append(t[e:e+30].lower() or "$")
            reply.append(nxt[:60].lower() or "$")
            lv = math.log1p(v)
            rows.append(dict(
                chat=i, span=span, vertical=["Goods","Transport","Realty","Services"].index(vert),
                logv=lv, length=len(span), has_digit=int(any(c.isdigit() for c in span)),
                has_unit=int(bool(re.search(r"[а-яa-z₽]", span, re.I))),
                msg_pos=j, msg_rel=j/len(msgs), n_msgs=len(msgs), msg_len=len(t), start=s, tail=len(t)-e,
                only_number=int(t.strip(" .!?)") == span), question=int("?" in t[e:]),
                n_cands=len(found), rank_val=sum(o > v for o in vals), rank_big=sum(o > v for o in big),
                later=sum(c[0] > j for c in found),
                seller_n=len(seller),
                to_seller_max=lv - math.log1p(max(seller)) if seller else np.nan,
                to_seller_min=lv - math.log1p(min(seller)) if seller else np.nan,
                in_seller=int(v in seller),
                longest=int(not any(c[0]==j and c[1]<=s and c[2]>=e and (c[1],c[2])!=(s,e) for c in found)),
            ))
    return pd.DataFrame(rows), (left, right, reply)

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def metric(gold, pred, vert):
    res = {}
    for v in ["Goods", "Transport", "Realty", "Services"]:
        m = vert == v
        g, p = gold[m], pred[m]
        res[v] = 2*((g == p) & (p != "NONE")).sum() / max(1, (p != "NONE").sum() + (g != "NONE").sum())
    res["macro"] = np.mean(list(res.values()))
    return {k: round(float(x), 4) for k, x in res.items()}

def predict(n, cands, score, thr, vert):
    out = np.array(["NONE"]*n, dtype=object)
    best = cands.assign(p=score).sort_values("p", ascending=False).drop_duplicates("chat")
    for c, span, p in zip(best.chat, best.span, best.p):
        if p >= thr[vert[c]]: out[c] = span
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="answer.csv")
    a = ap.parse_args()
    train, val, test = (read(f"{a.data}/{n}.csv") for n in ("train", "val", "test"))
    sets = {n: build(d) for n, d in (("train", train), ("val", val), ("test", test))}
    Ctr, Ttr = sets["train"]
    y = (Ctr.span.values == train.target.values[Ctr.chat]).astype(int)
    has = train.target != "NONE"
    print("Полнота кандидатов на train:", round(len(set(Ctr.chat[y == 1])) / has.sum(), 4))

    vecs = [TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=5, max_features=40000, sublinear_tf=True).fit(t) for t in Ttr]
    words = [TfidfVectorizer(ngram_range=(1, 2), min_df=3, token_pattern=r"\w+|[?₽$|]", sublinear_tf=True).fit(t) for t in Ttr]
    X = {n: hstack([v.transform(t) for v, t in zip(vecs, s[1])] + [v.transform(t) for v, t in zip(words, s[1])]).tocsr() for n, s in sets.items()}
    folds = list(GroupKFold(5).split(Ctr, y, Ctr.chat))
    oof_text = np.zeros(len(y))
    for tr, te in folds:
        oof_text[te] = LogisticRegression(C=2, max_iter=300).fit(X["train"][tr], y[tr]).predict_proba(X["train"][te])[:, 1]
    lr = LogisticRegression(C=2, max_iter=300).fit(X["train"], y)

    def rivals(f, C):
        g = f.text_score.groupby(C.chat)
        best = g.transform("max")
        return f.assign(score_gap=f.text_score - best, score_rank=g.rank(ascending=False), score_sum=g.transform("sum"))
    feats = [c for c in Ctr.columns if c not in ("chat", "span")]
    F = {n: s[0][feats].assign(text_score=oof_text if n == "train" else lr.predict_proba(X[n])[:, 1]) for n, s in sets.items()}
    F = {n: rivals(f, sets[n][0]) for n, f in F.items()}
    params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=30,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2, verbose=-1, seed=42)
    oof = np.zeros(len(y)); pv = np.zeros(len(sets["val"][0])); pt = np.zeros(len(sets["test"][0]))
    for tr, te in folds:
        m = lgb.train(params, lgb.Dataset(F["train"].iloc[tr], y[tr]), 1200)
        oof[te] = m.predict(F["train"].iloc[te]); pv += m.predict(F["val"])/5; pt += m.predict(F["test"])/5

    np.savez("gbm_scores.npz", val=pv, test=pt)
    gold, vert = train.target.values, train.vertical.values
    thr = {v: 0.5 for v in np.unique(vert)}
    for v in thr:
        m = vert == v
        def f1(t):
            p = predict(len(train), Ctr, oof, {**thr, v: t}, vert)
            return metric(gold, p, vert)[v]
        thr[v] = max(np.arange(0.2, 0.71, 0.025), key=f1)
    print("Пороги:", {k: round(float(x), 3) for k, x in thr.items()})
    print("OOF train:", metric(gold, predict(len(train), Ctr, oof, thr, vert), vert))
    pred_val = predict(len(val), sets["val"][0], pv, thr, val.vertical.values)
    print("val:", metric(val.target.values, pred_val, val.vertical.values))
    val.assign(pred=pred_val)[val.target.values != pred_val].to_csv("val_errors.csv", index=False)
    pred = predict(len(test), sets["test"][0], pt, thr, test.vertical.values)
    pd.DataFrame({"chat_id": test.chat_id, "target_price": pred}).to_csv(a.out, index=False, encoding="utf-8")

if __name__ == "__main__":
    main()
