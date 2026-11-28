#!/usr/bin/env python3
"""NEPSE daily pipeline: check data freshness -> train / fine-tune -> forecast -> publish JSON for the web page.

Runs on GitHub Actions (CPU). State (checkpoint, prediction log, last published files) lives in ./state and is
persisted between runs by actions/cache. Everything the web page needs is written to ./state/site.

Modes
  auto         full retrain if no checkpoint / features changed / last full retrain >= FULL_EVERY days ago,
               otherwise a quick incremental fine-tune on the newest data
  full         train from scratch
  incremental  fine-tune the saved models (new symbols get new embedding rows)
"""
import os, sys, glob, json, copy, math, shutil, subprocess, argparse, warnings
from datetime import datetime, timezone
from types import SimpleNamespace
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ENV = os.environ.get
ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = ENV("STATE_DIR", os.path.join(ROOT, "state"))
SITE = os.path.join(STATE, "site")
REPO_DIR = ENV("NEPSE_DIR", os.path.join(ROOT, "nepse-data"))
DATA_DIR = os.path.join(REPO_DIR, "data", "company-wise")
REPO_URL = "https://github.com/Aabishkar2/nepse-data.git"
SECTOR_URL = "https://shubhamnpk.github.io/yonepse/data/nepse_sector_wise_codes.json"

ARCH = 4                                   # bump when the network / feature set changes (forces a full retrain)
WINDOW, NH = 60, 5
START_DATE = ENV("NEPSE_START", "2012-01-01")
MIN_ROWS_SCORE = 30                        # a stock needs this many trading days to be scored at all (short ones are padded)
MIN_WIN_TRAIN = 30                         # training samples need at least this much real history
MAX_STALE_DAYS = 400                       # keep (and flag) stocks whose last trade is older than the market date, up to this
QS = (0.1, 0.5, 0.9)
BIG_MOVE, VOL_MULT = 0.03, 1.5
MIN_AVG_TURNOVER, MIN_TRADE_DAYS = 2_000_000, 15
SEEDS = [int(s) for s in ENV("NEPSE_SEEDS", "1,2,3").split(",")]
EPOCHS, SAMPLES = int(ENV("NEPSE_EPOCHS", "10")), int(ENV("NEPSE_SAMPLES", "250000"))
INC_EPOCHS, INC_SAMPLES = int(ENV("NEPSE_INC_EPOCHS", "2")), int(ENV("NEPSE_INC_SAMPLES", "120000"))
BATCH, LR, LR_INC, PATIENCE = 1024, 1.5e-3, 3e-4, 4
FULL_EVERY_DAYS = int(ENV("NEPSE_FULL_EVERY", "7"))
REG_NAMES = [f"close_day{h}" for h in range(1, NH + 1)] + ["high_day1", "low_day1", "volume_day1"]
CLS_NAMES = ["up", "big_up", "big_down", "volume_surge"]
NR, NC = len(REG_NAMES), len(CLS_NAMES)
NUM = ["open", "high", "low", "close", "traded_quantity", "traded_amount", "per_change"]
FEATS = ["ret", "hl", "oc", "vol_chg", "turn", "vol10", "vol20", "rsi", "sma5", "sma10", "sma20", "sma50", "macd",
         "mom5", "mom20", "dist_hi", "dist_lo", "gap", "dow", "age",
         "mkt", "mkt5", "mkt20", "mktvol", "breadth", "rel", "sec_ret", "sec5", "sec_rel"]
REG_COLS = [f"y{h}" for h in range(1, NH + 1)] + ["hi1", "lo1", "vs1"]
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count() or 2)


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- data
def get_repo():
    if not os.path.exists(DATA_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    elif ENV("NO_PULL") != "1":
        subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)
    r = subprocess.run(["git", "-C", REPO_DIR, "log", "-1", "--format=%cI"], capture_output=True, text=True)
    return r.stdout.strip() or None


def latest_date(files):
    best = None
    for f in files:
        try:
            d = pd.to_datetime(pd.read_csv(f, usecols=["published_date"])["published_date"], errors="coerce").max()
        except Exception:
            continue
        if pd.notna(d) and (best is None or d > best):
            best = d
    return best


def load_stock(path):
    df = pd.read_csv(path)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    df["date"] = pd.to_datetime(df["published_date"], errors="coerce")
    df = df.dropna(subset=["date", "close"]); df = df[df["close"] > 0]
    df = df.sort_values("date").drop_duplicates("date")
    df[["traded_quantity", "traded_amount"]] = df[["traded_quantity", "traded_amount"]].fillna(0)
    return df.reset_index(drop=True)


def stock_features(df):
    d = pd.DataFrame({"date": df["date"]})
    pc = df["per_change"]; nz = pc[pc.abs() > 0]
    scale = 100.0 if (len(nz) and nz.abs().median() > 0.3) else 1.0      # percent vs fraction, judged per stock robustly
    r = (pc / scale).fillna(df["close"].pct_change()).fillna(0).clip(-0.15, 0.15)
    adj = (1 + r).cumprod(); lg = np.log(adj); cl = df["close"]
    d["px"], d["o"], d["h"], d["l"] = cl, df["open"], df["high"], df["low"]
    d["qty"], d["amt"], d["ret"] = df["traded_quantity"], df["traded_amount"], r
    d["hl"] = ((df["high"] - df["low"]) / cl).clip(0, 0.3)
    d["oc"] = pd.Series(np.where(df["open"] > 0, cl / df["open"] - 1, 0), index=df.index).clip(-0.15, 0.15)
    lq, la = np.log1p(df["traded_quantity"]), np.log1p(df["traded_amount"])
    m20 = lq.rolling(20, min_periods=5).mean()
    d["vol_chg"], d["turn"] = lq - m20, la - la.rolling(20, min_periods=5).mean()
    d["vol10"], d["vol20"] = r.rolling(10, min_periods=3).std(), r.rolling(20, min_periods=5).std()
    delta = adj.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=5).mean(); loss = (-delta.clip(upper=0)).rolling(14, min_periods=5).mean()
    d["rsi"] = (100 - 100 / (1 + gain / (loss + 1e-9))) / 100 - 0.5
    for k in (5, 10, 20, 50):
        d[f"sma{k}"] = adj / adj.rolling(k, min_periods=min(k, 5)).mean() - 1
    d["macd"] = (adj.ewm(span=12).mean() - adj.ewm(span=26).mean()) / adj
    d["mom5"], d["mom20"] = adj / adj.shift(5) - 1, adj / adj.shift(20) - 1
    d["dist_hi"] = adj / adj.rolling(50, min_periods=5).max() - 1
    d["dist_lo"] = adj / adj.rolling(50, min_periods=5).min() - 1
    d["gap"] = np.log1p(df["date"].diff().dt.days.fillna(1).clip(1, 90))   # calendar days since previous trade: thin-trading signal
    d["dow"] = ((df["date"].dt.dayofweek + 1) % 7).clip(0, 4) / 4 - 0.5      # Sun=0 ... Thu=4 (NEPSE week)
    d["age"] = np.minimum(np.arange(len(df)), 250) / 250 - 0.5
    for h in range(1, NH + 1):
        d[f"y{h}"] = (lg.shift(-h) - lg).clip(-0.5, 0.5)
    o = df["open"].where(df["open"] > 0, cl); hh = df["high"].where(df["high"] > 0, cl); ll = df["low"].where(df["low"] > 0, cl)
    hi = pd.concat([hh, cl, o], axis=1).max(axis=1); lo = pd.concat([ll, cl, o], axis=1).min(axis=1)
    d["hi1"] = (np.log(hi / cl) + np.log1p(r)).shift(-1).clip(-0.3, 0.3)
    d["lo1"] = (np.log(lo / cl) + np.log1p(r)).shift(-1).clip(-0.3, 0.3)
    d["vs1"] = (lq.shift(-1) - m20).clip(-6, 6)
    return d


def load_sectors():
    m = {}
    try:
        import requests
        js = requests.get(SECTOR_URL, timeout=30).json()
        if isinstance(js, dict) and isinstance(js.get("data"), (dict, list)):
            js = js["data"]

        def add(sec, items):
            for it in items or []:
                s = it.get("symbol") if isinstance(it, dict) else it
                if isinstance(s, str):
                    m[s.strip().upper()] = str(sec)
        if isinstance(js, dict):
            for sec, items in js.items():
                if isinstance(items, list):
                    add(sec, items)
        elif isinstance(js, list):
            for row in js:
                if isinstance(row, dict):
                    add(row.get("sector") or row.get("sectorName") or row.get("name"),
                        row.get("symbols") or row.get("scrips") or row.get("securities"))
    except Exception as e:
        log("sector map not available (continuing without it):", e)
    return m


def prepare(files, ck):
    """Build the feature table. Nothing is dropped silently: every skipped file gets a reason in `cover`."""
    frames, cover, seen = [], {}, []
    for f in files:
        sym = os.path.basename(f)[:-4].upper(); seen.append(sym)
        try:
            df = load_stock(f)
        except Exception as e:
            cover[sym] = f"file could not be read ({type(e).__name__})"; continue
        if len(df) < MIN_ROWS_SCORE:
            cover[sym] = f"only {len(df)} trading days in the data (need {MIN_ROWS_SCORE})"; continue
        d = stock_features(df); d["sym"] = sym; frames.append(d)
    big = pd.concat(frames, ignore_index=True)
    mkt = big.groupby("date")["ret"].mean().sort_index()
    breadth = (big["ret"] > 0).groupby(big["date"]).mean().sort_index()
    big["mkt"] = big["date"].map(mkt); big["mkt5"] = big["date"].map(mkt.rolling(5, min_periods=1).mean())
    big["mkt20"] = big["date"].map(mkt.rolling(20, min_periods=1).mean()); big["mktvol"] = big["date"].map(mkt.rolling(10, min_periods=3).std())
    big["breadth"] = big["date"].map(breadth); big["rel"] = big["ret"] - big["mkt"]
    smap = load_sectors()
    big["sector"] = big["sym"].map(smap).fillna("UNK")
    sp = big.pivot_table(index="date", columns="sector", values="ret", aggfunc="mean").sort_index()
    sec = pd.concat([sp.stack().rename("sec_ret"), sp.rolling(5, min_periods=1).mean().stack().rename("sec5")], axis=1).reset_index()
    big = big.merge(sec, on=["date", "sector"], how="left")
    big["sec_rel"] = big["ret"] - big["sec_ret"]
    big = big[big["date"] >= START_DATE]
    for s in set(frames_syms(frames)) - set(big["sym"].unique()):
        cover[s] = f"no trades since {START_DATE}"
    big[FEATS] = big[FEATS].fillna(0)                      # early-history NaNs become neutral instead of dropping the row
    if ck:
        syms = list(ck["syms"]) + [s for s in sorted(big["sym"].unique()) if s not in set(ck["syms"])]
        secs = list(ck["secs"]) + [s for s in sorted(set(big["sector"]) | {"UNK"}) if s not in set(ck["secs"])]
    else:
        syms, secs = sorted(big["sym"].unique()), sorted(set(big["sector"]) | {"UNK"})
    big = big.sort_values(["sym", "date"]).reset_index(drop=True)
    return big, syms, secs, cover, seen, mkt, breadth


def frames_syms(frames):
    return [f["sym"].iloc[0] for f in frames if len(f)]


# ----------------------------------------------------------------------------- model
class StockNet(nn.Module):
    def __init__(s, n_feat, n_stocks, n_sec, W=WINDOW, d=80, heads=4, layers=2, emb=8, drop=0.15):
        super().__init__()
        s.emb, s.semb = nn.Embedding(n_stocks, emb), nn.Embedding(n_sec, 4)
        s.inp = nn.Linear(n_feat, d)
        s.conv = nn.Conv1d(d, d, 5, padding=2)                       # short local patterns
        s.pos = nn.Parameter(torch.randn(1, W, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        s.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)   # which days matter
        s.gru = nn.GRU(d, d, batch_first=True)                       # sequential memory
        s.pool = nn.Linear(d, 1); s.norm = nn.LayerNorm(d)
        s.mlp = nn.Sequential(nn.Linear(2 * d + emb + 4, 160), nn.GELU(), nn.Dropout(drop))
        s.cls = nn.Linear(160, NC)
        s.med, s.dlo, s.dhi = nn.Linear(160, NR), nn.Linear(160, NR), nn.Linear(160, NR)

    def forward(s, x, sid, sec):
        h = s.inp(x)
        h = h + s.conv(h.transpose(1, 2)).transpose(1, 2) + s.pos
        h = s.norm(s.tf(h))
        g, _ = s.gru(h)
        w = torch.softmax(s.pool(h), 1)
        z = s.mlp(torch.cat([g[:, -1], (w * h).sum(1), s.emb(sid), s.semb(sec)], 1))
        med = s.med(z)
        lo, hi = med - Fn.softplus(s.dlo(z)), med + Fn.softplus(s.dhi(z))
        return s.cls(z), torch.stack([lo, med, hi], -1)


def new_model(D):
    return StockNet(len(FEATS), len(D.syms), len(D.secs)).to(device)


def load_flex(model, state):
    """Load a saved state even if new symbols/sectors were appended (their embedding rows start at the old average)."""
    own = model.state_dict()
    for k, v in state.items():
        if k not in own:
            continue
        if own[k].shape == v.shape:
            own[k] = v
        elif k in ("emb.weight", "semb.weight") and own[k].shape[1:] == v.shape[1:] and own[k].shape[0] >= v.shape[0]:
            t = own[k].clone(); t[:v.shape[0]] = v; t[v.shape[0]:] = v.mean(0, keepdim=True); own[k] = t
    model.load_state_dict(own)


def get_x(D, idx):
    return D.Ft[D.nidx_t[idx][:, None] + D.offs]


@torch.no_grad()
def predict(model, idx_np, D, bs=4096):
    model.eval(); lo, qq = [], []
    it = torch.tensor(idx_np, device=device)
    for i in range(0, len(it), bs):
        b = it[i:i + bs]; a, q = model(get_x(D, b), D.sid_t[b], D.sec_t[b]); lo.append(a); qq.append(q)
    return torch.cat(lo).cpu().numpy(), torch.cat(qq).cpu().numpy()


def val_score(lo, D):
    aucs = []
    for j in range(NC):
        mk = D.CM[D.va_sub, j] > 0; y = D.C[D.va_sub, j][mk]
        aucs.append(roc_auc_score(y, lo[mk, j]) if 0 < y.sum() < len(y) else 0.5)
    return float(np.mean(aucs)), aucs


def pinball(q, y, qs_t):
    e = y.unsqueeze(-1) - q
    return torch.maximum(qs_t * e, (qs_t - 1) * e).mean()


def sample_epoch(D, n, recent_frac, rng):
    n = min(n, len(D.tr_idx))
    if recent_frac > 0 and len(D.recent_idx):
        a = rng.choice(D.recent_idx, min(int(n * recent_frac), len(D.recent_idx)), replace=False)
        return np.concatenate([a, rng.choice(D.tr_idx, n - len(a), replace=False)])
    return rng.choice(D.tr_idx, n, replace=False)


def train_one(D, seed, epochs, lr, n_samples, init=None, recent_frac=0.0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    qs_t = torch.tensor(QS, device=device)
    model = new_model(D)
    best, state, bad = -1.0, None, 0
    if init is not None:
        load_flex(model, init)
        best, _ = val_score(predict(model, D.va_sub, D)[0], D); state = copy.deepcopy(model.state_dict())
        log(f"  seed {seed} baseline val AUC {best:.4f}")
    n_eff = min(n_samples, len(D.tr_idx)); steps = (n_eff + BATCH - 1) // BATCH
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    for ep in range(epochs):
        model.train()
        ids = torch.tensor(sample_epoch(D, n_samples, recent_frac, rng), device=device)
        ids = ids[torch.randperm(len(ids), device=device)]; tot = 0.0
        for i in range(0, len(ids), BATCH):
            b = ids[i:i + BATCH]
            lc, q = model(get_x(D, b), D.sid_t[b], D.sec_t[b])
            l_cls = (Fn.binary_cross_entropy_with_logits(lc, D.Ct[b], reduction="none") * D.CMt[b]).sum() / D.CMt[b].sum().clamp(min=1)
            loss = l_cls + pinball(q, D.Yt[b], qs_t)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(b)
        score, _ = val_score(predict(model, D.va_sub, D)[0], D)
        log(f"  seed {seed} epoch {ep + 1:02d}  loss {tot / len(ids):.4f}  val AUC {score:.4f}")
        if score > best:
            best, state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model


def ens_predict(models, idx_np, D):
    outs = [predict(m, idx_np, D) for m in models]
    return np.mean([1 / (1 + np.exp(-o[0])) for o in outs], 0), np.mean([o[1] for o in outs], 0)


def fit_post(models, D):
    """Calibrate on the validation period: Platt scaling for the yes/no heads, width scaling so 10-90% ranges really hold ~80%."""
    p, Q = ens_predict(models, D.va_sub, D)
    platt = []
    for j in range(NC):
        m = D.CM[D.va_sub, j] > 0; y = D.C[D.va_sub, j][m]; pj = np.clip(p[m, j], 1e-5, 1 - 1e-5); z = np.log(pj / (1 - pj))
        a, b = 1.0, 0.0
        if 0 < y.sum() < len(y):
            lr = LogisticRegression(C=100).fit(z[:, None], y); a, b = float(np.clip(lr.coef_[0, 0], 0.05, 2.0)), float(lr.intercept_[0])
        platt.append([a, b])
    Ys = np.nan_to_num(D.Y[D.va_sub] / D.ysd); med = Q[:, :, 1]; ks = []
    for t in range(NR):
        k = 3.0
        for kk in np.arange(0.6, 3.01, 0.05):
            lo_, hi_ = med[:, t] - (med[:, t] - Q[:, t, 0]) * kk, med[:, t] + (Q[:, t, 2] - med[:, t]) * kk
            if ((Ys[:, t] >= lo_) & (Ys[:, t] <= hi_)).mean() >= 0.8:
                k = float(kk); break
        ks.append(k)
    return {"platt": platt, "k": ks}


def apply_post(p, Q, post):
    p = p.copy(); Q = Q.copy()
    for j, (a, b) in enumerate(post["platt"]):
        pj = np.clip(p[:, j], 1e-5, 1 - 1e-5); p[:, j] = 1 / (1 + np.exp(-(a * np.log(pj / (1 - pj)) + b)))
    k = np.array(post["k"])[None, :]
    med = Q[:, :, 1]
    Q[:, :, 0] = med - (med - Q[:, :, 0]) * k; Q[:, :, 2] = med + (Q[:, :, 2] - med) * k
    return p, np.sort(Q, axis=2)


def backtest(models, D, post, big):
    p, Q = apply_post(*ens_predict(models, D.te_idx, D), post)
    te = D.te_idx; mk = D.CM[te, 0] > 0; yu = D.C[te, 0]
    maj = float(D.C[D.tr_idx, 0][D.CM[D.tr_idx, 0] > 0].mean() > .5)
    t_ = D.CM[D.tr_idx, 0] > 0
    plr = LogisticRegression(max_iter=300).fit(D.Fnorm[D.tr_idx][t_], D.C[D.tr_idx, 0][t_]).predict_proba(D.Fnorm[te])[:, 1]
    out = {"test_from": str(D.date_row[te].min())[:10], "test_to": str(D.date_row[te].max())[:10], "n_test": int(len(te))}
    out["auc"] = {nm: (float(roc_auc_score(D.C[te, j][D.CM[te, j] > 0], p[D.CM[te, j] > 0, j]))
                       if 0 < D.C[te, j][D.CM[te, j] > 0].sum() < (D.CM[te, j] > 0).sum() else 0.5) for j, nm in enumerate(CLS_NAMES)}
    out["dir_acc"] = {"model": float(((p[:, 0] > .5)[mk] == yu[mk]).mean()), "majority": float((yu[mk] == maj).mean()),
                      "yesterday": float(((D.Fraw[te, 0] > 0)[mk] == yu[mk]).mean()), "logistic_auc": float(roc_auc_score(yu[mk], plr[mk]))}
    out["dir_acc"]["model_vs_p50"] = out["dir_acc"].pop("model")
    for col, key in ((0, "ics1"), (4, "ics5")):
        df = pd.DataFrame({"d": D.date_row[te], "p": Q[:, col, 1], "a": D.Y[te, col]})
        s = df.groupby("d")[["p", "a"]].apply(lambda g: spearmanr(g.p, g.a)[0] if len(g) >= 20 else np.nan).dropna()
        out[key] = {"mean": float(s.mean()) if len(s) else 0.0, "pos_share": float((s > 0).mean()) if len(s) else 0.0, "days": int(len(s))}
    for col, key in ((0, "q1"), (4, "q5")):
        try:
            g = pd.qcut(Q[:, col, 1] if key == "q5" else p[:, 0], 5, labels=False, duplicates="drop")
            out[key] = [float(v) for v in (np.expm1(pd.Series(D.Y[te, col]).groupby(g).mean()) * 100).values]
        except Exception:
            out[key] = []
    Ys = np.nan_to_num(D.Y[te] / D.ysd)
    out["coverage"] = [float(v) for v in ((Ys >= Q[:, :, 0]) & (Ys <= Q[:, :, 2])).mean(0)]
    out["base_rate"] = [float(v) for v in D.base_rate]
    return out


# ----------------------------------------------------------------------------- forecast
def make_forecast(models, D, post, big, files_syms, cover, mkt, breadth, base_rate, meta):
    asof = big["date"].max()
    pos = big.groupby("sym").cumcount().to_numpy()
    last_idx = big.groupby("sym").tail(1).index.to_numpy()
    last_dates = big["date"].to_numpy()[last_idx]
    stale = (asof - pd.to_datetime(last_dates)).days.to_numpy()
    n_hist = pos[last_idx] + 1
    ok = (n_hist >= MIN_ROWS_SCORE) & (stale <= MAX_STALE_DAYS)
    for i in np.where(~ok)[0]:
        s = big["sym"].iloc[last_idx[i]]
        cover[s] = f"last trade {int(stale[i])} days before the market date (limit {MAX_STALE_DAYS})" if stale[i] > MAX_STALE_DAYS else f"only {int(n_hist[i])} trading days"
    last_idx, stale, n_hist, last_dates = last_idx[ok], stale[ok], n_hist[ok], last_dates[ok]
    p, Q = apply_post(*ens_predict(models, last_idx, D), post)
    p_up, p_bu, p_bd, p_vol = p.T
    Qr = Q * D.ysd[None, :, None]
    close = big["px"].to_numpy(np.float64)[last_idx]
    price = close[:, None, None] * np.exp(Qr)
    for k in (0, 5, 6):
        price[:, k, :] = np.clip(price[:, k, :], close[:, None] * 0.85, close[:, None] * 1.15)
    vol_mult = np.exp(Qr[:, 7, 1]); exp_close = price[:, 0, 1]
    exp_high, exp_low = np.maximum(price[:, 5, 1], exp_close), np.minimum(price[:, 6, 1], exp_close)
    rng_pct = (exp_high - exp_low) / close * 100
    mid5 = price[:, 4, 1] / close - 1
    d20 = np.sort(big["date"].unique())[-20:]
    sub = big[big["date"].isin(d20)]
    days_traded = sub.groupby("sym").size(); avg_amt = sub.groupby("sym")["amt"].sum() / 20
    syms_last = big["sym"].to_numpy()[last_idx]
    td = np.array([int(days_traded.get(s, 0)) for s in syms_last]); aa = np.array([float(avg_amt.get(s, 0)) for s in syms_last])
    liq = (td >= MIN_TRADE_DAYS) & (aa >= MIN_AVG_TURNOVER) & (stale <= 7)
    b0 = base_rate[0]
    rk = pd.Series(p_up).rank(pct=True).to_numpy()
    fi = {f: FEATS.index(f) for f in FEATS}; R = D.Fraw[last_idx]
    stocks = []
    for i in range(len(last_idx)):
        lean = "UP lean" if (p_up[i] >= b0 + .07 and mid5[i] > 0) else "DOWN lean" if (p_up[i] <= b0 - .07 and mid5[i] < 0) else "no clear lean"
        fl = []
        if p_bu[i] >= max(2 * base_rate[1], 0.08): fl.append("big-up chance high")
        if p_bd[i] >= max(2 * base_rate[2], 0.08): fl.append("big-drop chance high")
        if rng_pct[i] >= 5: fl.append("wide day range")
        if p_vol[i] >= 1.5 * base_rate[3]: fl.append("volume pick-up likely")
        if not liq[i]: fl.append("THIN trading")
        if stale[i] > 7: fl.append(f"no trade for {int(stale[i])} days")
        if n_hist[i] < WINDOW: fl.append(f"short history ({int(n_hist[i])} days)")
        r4 = lambda v: round(float(v), 4)
        stocks.append({
            "s": syms_last[i], "sec": D.secs[D.sec_row[last_idx[i]]], "c": round(float(close[i]), 2), "d": str(pd.Timestamp(last_dates[i]).date()),
            "chg": round(float(R[i, fi["ret"]]) * 100, 2), "liq": bool(liq[i]), "amt": round(aa[i] / 1e6, 1), "td": int(td[i]),
            "stale": int(stale[i]), "n": int(n_hist[i]),
            "pu": r4(p_up[i]), "pu3": r4(p_bu[i]), "pd3": r4(p_bd[i]), "pv": r4(p_vol[i]),
            "lo": round(float(exp_low[i]), 2), "ex": round(float(exp_close[i]), 2), "hi": round(float(exp_high[i]), 2),
            "cl": [round(float(price[i, 0, 0]), 2), round(float(price[i, 0, 2]), 2)], "vx": round(float(vol_mult[i]), 2),
            "path": [[round(float(v), 2) for v in price[i, d, :]] for d in range(NH)], "rp": round(float(rng_pct[i]), 1),
            "lean": lean, "flags": fl, "rk": round(float(rk[i]), 3),
            "ctx": {"rsi": round((float(R[i, fi["rsi"]]) + .5) * 100, 0), "m5": round(float(R[i, fi["mom5"]]) * 100, 1),
                    "m20": round(float(R[i, fi["mom20"]]) * 100, 1), "v20": round(float(R[i, fi["vol20"]]) * 100, 2),
                    "dh": round(float(R[i, fi["dist_hi"]]) * 100, 1), "vc": round(float(np.exp(R[i, fi["vol_chg"]])), 2)}})
    # history for charts (last 90 sessions per stock)
    hist = {}
    cols = ["date", "o", "h", "l", "px", "qty"]
    base_day = pd.Timestamp("2000-01-01")
    for s, g in big[big["sym"].isin(set(syms_last))].groupby("sym"):
        g = g.tail(90)
        c = g["px"].to_numpy(); o = np.where(g["o"] > 0, g["o"], c); h = np.where(g["h"] > 0, g["h"], c); l = np.where(g["l"] > 0, g["l"], c)
        hist[s] = {"t": [int((d - base_day).days) for d in g["date"]], "o": np.round(o, 1).tolist(), "h": np.round(np.maximum(h, c), 1).tolist(),
                   "l": np.round(np.minimum(l, c), 1).tolist(), "c": np.round(c, 1).tolist(), "v": [int(v) for v in g["qty"]]}
    # sectors + market
    sdf = pd.DataFrame({"sec": [x["sec"] for x in stocks], "pu": p_up, "m5": mid5, "liq": liq, "lean": [x["lean"] for x in stocks]})
    sectors = []
    for sec, g in sdf[sdf.liq].groupby("sec"):
        sectors.append({"name": sec, "n": int(len(g)), "pu": round(float(g.pu.mean()), 4), "m5": round(float(g.m5.mean() * 100), 2),
                        "up": int((g.lean == "UP lean").sum()), "dn": int((g.lean == "DOWN lean").sum())})
    sectors.sort(key=lambda x: -x["pu"])
    mk = mkt.tail(120); idx = (np.exp(mk.cumsum()) * 100); idx = idx / idx.iloc[0] * 100
    market = {"dates": [str(d.date()) for d in mk.index], "index": [round(float(v), 2) for v in idx.values],
              "breadth": [round(float(v), 3) for v in breadth.tail(120).values],
              "avg_pu": round(float(p_up[liq].mean()), 4) if liq.any() else None, "n_liquid": int(liq.sum()),
              "up_lean": int(((np.array([x["lean"] for x in stocks]) == "UP lean") & liq).sum()),
              "dn_lean": int(((np.array([x["lean"] for x in stocks]) == "DOWN lean") & liq).sum()),
              "ret5": round(float(mkt.tail(5).sum() * 100), 2), "ret20": round(float(mkt.tail(20).sum() * 100), 2)}
    # coverage: every file in the repo gets a status, so a missing symbol is always explained
    scored = {x["s"]: x for x in stocks}
    coverage = {"total_files": len(files_syms), "scored": len(stocks),
                "symbols": {s: ({"status": "scored", "flags": scored[s]["flags"]} if s in scored else {"status": "skipped", "why": cover.get(s, "not enough usable rows")})
                            for s in files_syms}}
    ns = pd.Timestamp(asof) + pd.Timedelta(days=1)
    while ns.weekday() in (4, 5):
        ns += pd.Timedelta(days=1)
    meta = dict(meta, data_asof=str(pd.Timestamp(asof).date()), next_session=str(ns.date()), n_stocks=len(stocks), n_liquid=int(liq.sum()),
                base_rate=[float(v) for v in base_rate], ysd=[float(v) for v in D.ysd],
                thresholds={"min_turnover_m": MIN_AVG_TURNOVER / 1e6, "min_trade_days": MIN_TRADE_DAYS, "big_move": BIG_MOVE, "vol_mult": VOL_MULT})
    fc = {"meta": meta, "stocks": stocks, "sectors": sectors, "market": market}
    table = pd.DataFrame({"sym": syms_last, "ld": last_dates, "close": close, "p_up": p_up, "lean": [x["lean"] for x in stocks],
                          "cl_lo": price[:, 0, 0], "cl_hi": price[:, 0, 2], "liq": liq, "stale": stale})
    return fc, hist, coverage, table, asof


def update_track(table, big, asof):
    """Log today's liquid forecasts, then score every older forecast whose next session has since been traded."""
    path = os.path.join(STATE, "pred_log.csv.gz")
    log_ = pd.read_csv(path, parse_dates=["asof", "ld"]) if os.path.exists(path) else pd.DataFrame()
    new = table[table.liq & (table.stale == 0)].drop(columns=["liq", "stale"]).assign(asof=pd.Timestamp(asof))
    log_ = pd.concat([log_, new], ignore_index=True).drop_duplicates(["asof", "sym"], keep="last")
    log_ = log_[log_["asof"] >= pd.Timestamp(asof) - pd.Timedelta(days=600)]
    log_.to_csv(path, index=False)
    res = big[["sym", "date", "y1"]].rename(columns={"date": "ld"})
    m = log_.merge(res, on=["sym", "ld"], how="left"); m = m[m["y1"].notna() & (m["asof"] < pd.Timestamp(asof))]
    if len(m) < 30:
        return {"n_sessions": int(m["asof"].nunique()) if len(m) else 0, "rows": []}
    m["up"] = m["y1"] > 0
    rows = []
    for d, g in m.groupby("asof"):
        if len(g) < 20:
            continue
        r = np.expm1(g["y1"].to_numpy()); rank = g["p_up"].rank(method="first"); q = pd.qcut(rank, 5, labels=False)
        auc = roc_auc_score(g["up"], g["p_up"]) if 0 < g["up"].sum() < len(g) else np.nan
        rows.append({"d": str(pd.Timestamp(d).date()), "n": int(len(g)), "auc": None if np.isnan(auc) else round(float(auc), 4),
                     "top": round(float(r[q == 4].mean() * 100), 3), "bot": round(float(r[q == 0].mean() * 100), 3), "all": round(float(r.mean() * 100), 3)})
    leaned = m[(m["lean"] != "no clear lean") & (m["y1"].abs() > 1e-9)]
    real_close = m["close"] * np.exp(m["y1"])
    out = {"n_sessions": len(rows), "since": rows[0]["d"] if rows else None,
           "auc": round(float(roc_auc_score(m["up"], m["p_up"])), 4) if 0 < m["up"].sum() < len(m) else None,
           "lean_n": int(len(leaned)), "lean_acc": round(float(((leaned["lean"] == "UP lean") == (leaned["y1"] > 0)).mean()), 4) if len(leaned) else None,
           "band_hit": round(float(((real_close >= m["cl_lo"]) & (real_close <= m["cl_hi"])).mean()), 4),
           "spread": round(float(np.mean([r["top"] - r["bot"] for r in rows])), 3) if rows else None, "rows": rows[-60:]}
    return out


# ----------------------------------------------------------------------------- main
def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False, default=lambda o: None if (isinstance(o, float) and not math.isfinite(o)) else float(o))


def gh_out(**kw):
    log("outputs:", kw)
    p = ENV("GITHUB_OUTPUT")
    if p:
        with open(p, "a") as f:
            f.write("".join(f"{k}={v}\n" for k, v in kw.items()))


def summary(md):
    p = ENV("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a") as f:
            f.write(md + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true"); ap.add_argument("--mode", default="auto", choices=["auto", "full", "incremental"])
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)
    repo_time = get_repo()
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not files:
        sys.exit("no CSV files found in " + DATA_DIR)
    asof_all = latest_date(files); asof_s = str(asof_all.date())
    log(f"data repo last commit: {repo_time} | newest trading date in data: {asof_s} | files: {len(files)}")
    mp, cp = os.path.join(STATE, "meta.json"), os.path.join(STATE, "model.pt")
    prev = json.load(open(mp)) if os.path.exists(mp) else {}
    if not a.force and a.mode == "auto" and os.path.exists(cp) and prev.get("data_asof") == asof_s:
        log("No new trading day since the last build - nothing to do.")
        summary(f"### NEPSE: no new data\nNewest trading date is still **{asof_s}** (data repo updated {repo_time}). Model and site unchanged.")
        gh_out(changed="false", data_asof=asof_s); return

    ck = torch.load(cp, map_location="cpu", weights_only=False) if os.path.exists(cp) else None
    compatible = bool(ck and ck.get("arch") == ARCH and ck.get("feats") == FEATS)
    mode = a.mode
    if mode == "auto":
        age = (asof_all - pd.Timestamp(prev["last_full"])).days if prev.get("last_full") else 10 ** 6
        mode = "incremental" if (compatible and age < FULL_EVERY_DAYS) else "full"
    if mode == "incremental" and not compatible:
        log("checkpoint missing/incompatible -> full retrain"); mode = "full"
    log("mode:", mode)

    big, syms, secs, cover, seen, mkt, breadth = prepare(files, ck if mode == "incremental" else None)
    log(len(syms), "stocks,", len(big), "rows,", big["date"].min().date(), "to", big["date"].max().date())

    # ---- arrays; windows are gathered on the fly, short histories are zero-padded at the front
    pos = big.groupby("sym").cumcount().to_numpy()
    Fraw = big[FEATS].to_numpy(np.float32); Y = big[REG_COLS].to_numpy(np.float32)
    sym2id, sec2id = {s: i for i, s in enumerate(syms)}, {s: i for i, s in enumerate(secs)}
    sid_row = big["sym"].map(sym2id).to_numpy(np.int64); sec_row = big["sector"].map(sec2id).fillna(sec2id["UNK"]).to_numpy(np.int64)
    date_row = big["date"].to_numpy()
    C = np.stack([Y[:, 0] > 0, Y[:, 0] > BIG_MOVE, Y[:, 0] < -BIG_MOVE, Y[:, 7] > np.log(VOL_MULT)], 1).astype(np.float32)
    CM = np.ones_like(C); CM[:, 0] = (np.abs(np.nan_to_num(Y[:, 0])) > 1e-9)
    idx_all = np.where((pos >= MIN_WIN_TRAIN - 1) & np.isfinite(Y).all(1))[0]
    dt = date_row[idx_all]; ud = np.sort(np.unique(dt)); n = len(ud); GAP = NH + 1
    t_tr_end = ud[int(.70 * n)]; v_start, v_end = ud[int(.70 * n) + GAP], ud[int(.85 * n)]; te_start = ud[min(int(.85 * n) + GAP, n - 1)]
    tr_idx = idx_all[dt <= t_tr_end]; va_idx = idx_all[(dt >= v_start) & (dt <= v_end)]; te_idx = idx_all[dt >= te_start]
    log(f"samples train {len(tr_idx)} val {len(va_idx)} test {len(te_idx)} | train ends {str(t_tr_end)[:10]}")
    if mode == "incremental":
        mu, sd, ysd = (np.array(ck[k], np.float32) for k in ("mu", "sd", "ysd")); base_rate = np.array(ck["base_rate"], np.float32)
    else:
        trm = date_row <= t_tr_end
        mu, sd = Fraw[trm].mean(0), Fraw[trm].std(0) + 1e-8
        ysd = Y[tr_idx].std(0).astype(np.float32); base_rate = C[tr_idx].mean(0)
    Fnorm = np.clip((Fraw - mu) / sd, -5, 5).astype(np.float32)
    grp = big.groupby("sym", sort=False).ngroup().to_numpy()
    nidx = np.arange(len(big)) + (grp + 1) * (WINDOW - 1)
    Fpad = np.zeros((len(big) + (grp.max() + 1) * (WINDOW - 1), len(FEATS)), np.float32); Fpad[nidx] = Fnorm
    rng0 = np.random.default_rng(0)
    va_sub = np.sort(rng0.choice(va_idx, min(len(va_idx), 60000), replace=False))
    recent_cut = np.datetime64(pd.Timestamp(t_tr_end) - pd.Timedelta(days=730))
    D = SimpleNamespace(
        syms=syms, secs=secs, sec_row=sec_row, Fraw=Fraw, Fnorm=Fnorm, Y=Y, C=C, CM=CM, ysd=ysd, base_rate=base_rate, date_row=date_row,
        tr_idx=tr_idx, va_idx=va_idx, va_sub=va_sub, te_idx=te_idx, recent_idx=tr_idx[date_row[tr_idx] >= recent_cut],
        Ft=torch.tensor(Fpad, device=device), nidx_t=torch.tensor(nidx, device=device), offs=torch.arange(-WINDOW + 1, 1, device=device),
        Yt=torch.tensor(np.nan_to_num(Y / ysd), device=device, dtype=torch.float32), Ct=torch.tensor(C, device=device), CMt=torch.tensor(CM, device=device),
        sid_t=torch.tensor(sid_row, device=device), sec_t=torch.tensor(sec_row, device=device))

    # ---- train
    if mode == "full":
        models = [train_one(D, s, EPOCHS, LR, SAMPLES) for s in SEEDS]
        post = fit_post(models, D)
        metrics = backtest(models, D, post, big)
        last_full = asof_s
    else:
        models = [train_one(D, 100 + i, INC_EPOCHS, LR_INC, INC_SAMPLES, init=st, recent_frac=0.5) for i, st in enumerate(ck["states"])]
        post, metrics, last_full = ck["post"], ck["metrics"], prev.get("last_full", asof_s)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    n_params = int(sum(p.numel() for p in models[0].parameters() if p.requires_grad))
    torch.save({"states": [m.state_dict() for m in models], "mu": mu.tolist(), "sd": sd.tolist(), "ysd": ysd.tolist(), "syms": syms, "secs": secs,
                "feats": FEATS, "arch": ARCH, "base_rate": base_rate.tolist(), "post": post, "metrics": metrics, "trained_at": now}, cp)

    # ---- forecast + publish
    run_url = f"{ENV('GITHUB_SERVER_URL', '')}/{ENV('GITHUB_REPOSITORY', '')}/actions/runs/{ENV('GITHUB_RUN_ID', '')}" if ENV("GITHUB_RUN_ID") else None
    meta = {"generated_at": now, "data_repo_updated": repo_time, "mode": mode, "last_full": last_full, "n_models": len(models), "n_params": n_params,
            "window": WINDOW, "n_feat": len(FEATS), "arch": ARCH, "run_url": run_url, "commit": ENV("GITHUB_SHA", "")[:7]}
    files_syms = sorted(set(seen))
    fc, hist, coverage, table, asof = make_forecast(models, D, post, big, files_syms, cover, mkt, breadth, base_rate, meta)
    track = update_track(table, big, asof)
    card = {"metrics": metrics, "post": post, "mode": mode, "trained_at": now, "last_full": last_full, "n_params": n_params, "n_models": len(models),
            "features": FEATS, "targets": REG_NAMES, "heads": CLS_NAMES, "arch_text": "Conv1d + 2-layer Transformer + GRU, quantile + yes/no heads, seed ensemble"}
    shutil.rmtree(SITE, ignore_errors=True)
    write_json(os.path.join(SITE, "data", "forecast.json"), fc)
    write_json(os.path.join(SITE, "data", "history.json"), hist)
    write_json(os.path.join(SITE, "data", "coverage.json"), coverage)
    write_json(os.path.join(SITE, "data", "model_card.json"), card)
    write_json(os.path.join(SITE, "data", "track.json"), track)
    os.makedirs(os.path.join(SITE, "model"), exist_ok=True)
    shutil.copy(cp, os.path.join(SITE, "model", "nepse_model.pt"))
    write_json(mp, {"data_asof": fc["meta"]["data_asof"], "last_full": last_full, "built": now})
    miss = [s for s, v in coverage["symbols"].items() if v["status"] != "scored"]
    summary(f"### NEPSE build ({mode})\n- data up to **{fc['meta']['data_asof']}**, data repo updated {repo_time}\n- {len(fc['stocks'])} of {len(files_syms)} symbols scored, {fc['meta']['n_liquid']} liquid\n"
            f"- skipped: {', '.join(miss[:30]) or 'none'}{' ...' if len(miss) > 30 else ''}\n- SOHL: {coverage['symbols'].get('SOHL', 'not in repo')}")
    gh_out(changed="true", data_asof=fc["meta"]["data_asof"], mode=mode)


if __name__ == "__main__":
    main()
