import argparse, json
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from solution import build, read, metric, predict

NAME, LEN, BATCH, EPOCHS = "DeepPavlov/rubert-base-cased", 192, 32, 2

def texts(df, cands):
    chats = [json.loads(p) for p in df.payload]
    pos = cands[["chat", "msg_pos", "start", "length", "vertical"]].values.astype(int)
    a, b = [], []
    for i, j, s, n, v in pos:
        msgs = chats[i]
        line = lambda m: ("П: " if m["side"] else "К: ") + m["text"]
        t = msgs[j]["text"]
        before = " ".join(line(m) for m in msgs[max(0, j-4):j])[-200:]
        a.append(f"{['товары','транспорт','недвижимость','услуги'][v]}. {before} К: {t[max(0, s-150):s]}<< {t[s:s+n]} >>{t[s+n:s+n+80]}")
        b.append(" ".join(line(m) for m in msgs[j+1:j+4])[:150])
    return a, b

def batches(tok, a, b, idx):
    for k in range(0, len(idx), BATCH):
        part = idx[k:k+BATCH]
        enc = tok([a[i] for i in part], [b[i] for i in part], truncation="longest_first",
                  max_length=LEN, padding=True, return_tensors="pt")
        yield part, enc.to("cuda")

@torch.no_grad()
def score(model, tok, a, b):
    model.eval()
    out = np.zeros(len(a))
    order = np.argsort([len(x) + len(y) for x, y in zip(a, b)])
    for part, enc in batches(tok, a, b, order):
        with torch.autocast("cuda"):
            out[part] = torch.sigmoid(model(**enc).logits[:, 0].float()).cpu().numpy()
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--predict", action="store_true")
    only_predict = ap.parse_args().predict
    assert torch.cuda.is_available(), "Включите GPU: Среда выполнения -> Сменить среду выполнения -> T4 GPU"
    torch.manual_seed(42); rng = np.random.default_rng(42)
    train, val, test = (read(f"{n}.csv") for n in ("train", "val", "test"))
    Cv, Ct = build(val)[0], build(test)[0]
    source = "bert_model" if only_predict else NAME
    tok = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=1).cuda()

    if not only_predict:
        Ctr = build(train)[0]
        y = (Ctr.span.values == train.target.values[Ctr.chat]).astype(np.float32)
        a, b = texts(train, Ctr)
        steps = EPOCHS * int(np.ceil(len(y) / BATCH))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        sch = get_linear_schedule_with_warmup(opt, steps // 10, steps)
        scaler = torch.amp.GradScaler("cuda")
        step = 0
        for epoch in range(EPOCHS):
            model.train()
            for part, enc in batches(tok, a, b, rng.permutation(len(y))):
                with torch.autocast("cuda"):
                    logits = model(**enc).logits[:, 0]
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(y[part]).cuda())
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                step += 1
                if step % 200 == 0: print(f"шаг {step}/{steps}, loss {loss.item():.4f}", flush=True)
            model.save_pretrained("bert_model"); tok.save_pretrained("bert_model")

    gbm = np.load("gbm_scores.npz")
    assert len(gbm["val"]) == len(Cv) and len(gbm["test"]) == len(Ct), "Заново запустите solution.py на этих же файлах"
    bv, bt = score(model, tok, *texts(val, Cv)), score(model, tok, *texts(test, Ct))

    gold, vert = val.target.values, val.vertical.values
    best = None
    for w in np.linspace(0, 1, 11):
        p = w*bv + (1-w)*gbm["val"]
        thr = {v: 0.5 for v in np.unique(vert)}
        for v in thr:
            thr[v] = max(np.arange(0.15, 0.86, 0.025),
                         key=lambda t: metric(gold, predict(len(val), Cv, p, {**thr, v: t}, vert), vert)[v])
        res = metric(gold, predict(len(val), Cv, p, thr, vert), vert)
        print(f"вес RuBERT {w:.1f}: {res}")
        if best is None or res["macro"] > best[0]: best = (res["macro"], w, thr)
    _, w, thr = best
    print("Выбран вес", round(float(w), 1))
    pred = predict(len(test), Ct, w*bt + (1-w)*gbm["test"], thr, test.vertical.values)
    pd.DataFrame({"chat_id": test.chat_id, "target_price": pred}).to_csv("answer.csv", index=False, encoding="utf-8")

if __name__ == "__main__":
    main()
