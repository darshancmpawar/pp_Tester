"""
Finish-up search for one client (owner, 2026-11-26: "is Clario and Odessia fully ready, tuned and checked for every
feature engineering like month, day and all? ... else finish these 2 first"). The search used for every client since.
Usage, from the project root:  python scripts/site_search.py <client> [full|losses|pdf]
Log to the screen; cache and result in reports/<client>/. The cache file name carries a fingerprint of the dataset, the
client logic and the test workbook, so changed data never reuses old predictions. It tunes the NETWORK (model "neural");
a rule client's live rule is reported as "live settings" and the no-model rules are always checked at the end.

RULE (fixed before running), PP ONLY (within 5 g / within +-10% of ideal_pp on the 5 g grid, median % error), seeds
42 / 7 / 123, BASE = the client's LIVE settings:
  PHASE A (structure and features, each alone) and PHASE B (settings on top of A's winner; skipped for Odessia when A
  keeps the base: its settings were searched on 26 Nov):
    STAGE 1: 1 model on the choosing tests. Goes on if within 5 g >= base + 2 and +-10% >= base - 1 (top 6 / 4).
    STAGE 2: 5 models. KEPT if within 5 g >= +4, +-10% not lower, internal RMSE <= 1.05x (not checked when re-basing
             changes) AND the walk-forward within 5 g and +-10% not lower.
    STAGE 3: kept changes added one at a time, biggest gain first, each kept only if the combination passes again.
  G1 (averaged models): 3 and 7 against the winner's 5, same rule.
  FINAL: base vs winner on the choosing tests, the walk-forward, the sealed / shadow set, by kind of day; no-model
  baselines; monthly backtest (1 model) for base and winner beside the rules.
CLARIO: choose Test 1+2 (171); sealed Test 3 (84); walk-forward = October 2026 test days trained with the data + the
September test days (as on 24 Nov). Backtest Mar - Aug 2026.
ODESSIA: choose Test 1-3 (240); walk-forward = Test 3 trained with Test 1+2; shadow = Oct 2026. Backtest Jan 2025 -
Jul 2026. Phase A here = the calendar inputs only (everything else was searched on 26 Nov).
MODES: "losses" = MAE / Huber only; "pdf" = the tuning PDF options (shortage weight, L2, second dropout, 1 / 3 layers,
batch norm, LR plateau, bias tilt, leaky_relu / elu). KEEP RULE + the PDF's one rule: |bias| not more than 1 g worse and
no kind of day more than 2 dishes lower within 5 g.
TESSOLVE (30 Nov, owner's new file, all veg, Healthy Rice its own category): as Rippling; shadow = Jun 2026.
RIPPLING (30 Nov, owner's new file): as Tekion; BASE = Clario's setup + eaten (no settings before), old defaults
reported. TEKION (26 Nov, owner's new file, veg dishes for the whole headcount): as Odessia's test design (Test 1-3 = 258, walk-forward
Test 3, shadow = Aug 2026); BASE = live settings with rebase "eaten" (owner's rule); full Phase A + B.
"""
import os, sys, json, time, tempfile, shutil, hashlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
import ml_core, test_model
import scripts.search as s
from client_logic import get_logic
from client_database import CLIENT_DB

ck = sys.argv[1]
SP = os.path.join(ROOT, "reports", ck); os.makedirs(SP, exist_ok=True)
T0 = time.time()
log = lambda *a: print(f"[{ck} {(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
DATA_PATH, SHEET = CLIENT_DB[ck]["dataset"], CLIENT_DB[ck].get("sheet", 0)
FP = hashlib.sha256("".join(ml_core.file_sha(p) for p in (DATA_PATH, os.path.join(ROOT, "client_logic.py"),
                                                           ml_core.test_workbook_path(ck))).encode()).hexdigest()[:10]
cache_path = os.path.join(SP, f"site_search_cache_{FP}.json")
cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
LIVE_L = get_logic(ck)
LIVE_COLS = list(LIVE_L.encoder_columns)

def make_logic(opts):
    cols = [c for c in LIVE_COLS if not ("nokind" in opts and c == "meal_day")
            and not ("nodayhol" in opts and c in ("day_type", "holiday_type"))]
    if "dayhol" in opts:
        cols += [c for c in ("day_type", "holiday_type") if c not in cols]
    if ("kind" in opts or "mealday" in opts) and "meal_day" not in cols:
        cols.append("meal_day")
    attrs = {"encoder_columns": property(lambda self, c=tuple(cols): list(c)),
             "meal_day_from_menu": ("kind" in opts or bool(getattr(LIVE_L, "meal_day_from_menu", False)))
                                   and not ({"nokind", "mealday"} & set(opts))}
    if "bands2" in opts:
        attrs["mg_bands"] = {"rippling": (200, 400, 600), "tessolve": (450, 600, 660)}.get(ck, (700, 850, 1000))
    return type(f"{type(LIVE_L).__name__}Variant", (type(LIVE_L),), attrs)()

def train_predict(params, opts, seed, ens, hold, cases, tag, data_path=DATA_PATH):
    key = json.dumps([params, sorted(opts), seed, ens, tag], sort_keys=True)
    if key in cache:
        return cache[key]
    real_dir, real_hold = ml_core.ARTIFACT_DIR, ml_core.holdout_dates
    tmp = tempfile.mkdtemp(prefix=f"{ck}_ss_")
    L = make_logic(opts)
    try:
        ml_core.ARTIFACT_DIR = tmp; ml_core._model_cache.clear()
        ml_core.holdout_dates = lambda _ck: hold
        _, rmse = ml_core.train_model(ck, data_path, L, params={**params, "seed": seed, "ensemble": ens})
        pred = [r.get("pred") for r in test_model.run_cases(ck, L, cases)]
    finally:
        ml_core.ARTIFACT_DIR, ml_core.holdout_dates = real_dir, real_hold
        ml_core._model_cache.clear(); shutil.rmtree(tmp, ignore_errors=True)
    cache[key] = {"pred": [None if p is None else float(p) for p in pred], "rmse": float(rmse)}
    json.dump(cache, open(cache_path, "w"))
    return cache[key]

CASES = test_model.read_frame(ml_core.test_workbook_path(ck), "cases").assign(date=lambda d: pd.to_datetime(d["date"]))
DATA = test_model.read_frame(DATA_PATH, SHEET).assign(date=lambda d: pd.to_datetime(d["date"]))
LABELS = CASES["test"].astype(str)
TEST_DATES = set(CASES["date"].dt.normalize())
KIND = CASES["date"].map(CASES.groupby("date")["category"].apply(ml_core.day_kind)).to_numpy()
if ck == "clario":
    CHOOSE = LABELS.isin(["Test 1", "Test 2"]).to_numpy(); FINAL_SET, FINAL_NAME = (LABELS == "Test 3").to_numpy(), "sealed Test 3"
    WF = (CASES["date"] >= "2026-10-01").to_numpy()
    tmpd = tempfile.mkdtemp(prefix="clario_wf_")
    raw = pd.read_excel(DATA_PATH, sheet_name=SHEET); raw["date"] = pd.to_datetime(raw["date"])
    craw = pd.read_excel(ml_core.test_workbook_path(ck), "cases"); craw["date"] = pd.to_datetime(craw["date"])
    WF_DATA = os.path.join(tmpd, "to_30sep.xlsx")
    pd.concat([raw, craw[craw["date"] < "2026-10-01"][raw.columns]], ignore_index=True).to_excel(WF_DATA, index=False, sheet_name=SHEET or "Sheet1")
    WF_HOLD = set(CASES.loc[WF, "date"].dt.normalize())
    BT_MONTHS = list(pd.period_range("2026-03", "2026-08", freq="M"))
else:
    CHOOSE = LABELS.str.startswith("Test").to_numpy(); FINAL_SET, FINAL_NAME = ~CHOOSE, {"tekion": "Aug 2026", "tessolve": "Jun 2026"}.get(ck, "Oct 2026")
    WF = (LABELS == "Test 3").to_numpy(); WF_DATA = DATA_PATH
    WF_HOLD = set(CASES.loc[~LABELS.isin(["Test 1", "Test 2"]), "date"].dt.normalize())
    BT_MONTHS = list(pd.period_range("2025-01", "2026-07", freq="M"))

def measure(cases, pred):
    a = cases["ideal_pp"].to_numpy(float)
    a5 = np.array([ml_core.round005(v) for v in a])
    p = np.array([np.nan if v is None else v for v in pred], dtype=float)
    ok = ~np.isnan(p)
    w5 = ok & (np.round(np.abs(np.nan_to_num(p) - a5) * 1000, 6) <= test_model.WITHIN_G)
    w10 = ok & (a5 > 0) & (np.round(np.abs(np.nan_to_num(p) - a5) / np.where(a5 > 0, a5, 1) * 100, 6) <= test_model.WITHIN_PCT)
    pct = np.where(ok, np.abs(np.nan_to_num(p) - a) / np.where(a > 0, a, np.nan) * 100, np.nan)
    return {"n": len(a), "w5": int(w5.sum()), "w10": int(w10.sum()), "med": float(np.nanmedian(pct)), "w5_rows": w5, "w10_rows": w10,
            "bias": float(np.nanmean(np.where(ok, np.nan_to_num(p) - a, np.nan)) * 1000)}

def score(params, opts, ens, rows=None):
    rows = CHOOSE if rows is None else rows
    xs, rm = [], []
    for sd in s.SEEDS:
        r = train_predict(params, opts, sd, ens, TEST_DATES, CASES, "tests")
        xs.append(measure(CASES[rows].reset_index(drop=True), list(np.array(r["pred"], dtype=object)[rows]))); rm.append(r["rmse"])
    out = {k: float(np.mean([x[k] for x in xs])) for k in ("n", "w5", "w10", "med", "bias")}
    out.update(rmse=float(np.mean(rm)), seeds="/".join(str(x["w5"]) for x in xs),
               w5_rows=np.mean([x["w5_rows"] for x in xs], 0), w10_rows=np.mean([x["w10_rows"] for x in xs], 0))
    out["seg"] = {k: float(out["w5_rows"][KIND[rows] == k].sum()) for k in sorted(set(KIND[rows]))}
    return out

def walk_forward(params, opts, ens=5):
    cw = CASES[WF].reset_index(drop=True)
    xs = [measure(cw, train_predict(params, opts, sd, ens, WF_HOLD, cw, "wf", WF_DATA)["pred"]) for sd in s.SEEDS]
    return {k: float(np.mean([x[k] for x in xs])) for k in ("w5", "w10", "med")}

def keeps(c, b, target_changes):
    # + the tuning PDF's one rule (owner, 26 Nov): the bias and the segments (kinds of day) may not get worse
    return (c["w5"] >= b["w5"] + s.MIN_GAIN and c["w10"] >= b["w10"]
            and (target_changes or c["rmse"] <= b["rmse"] * s.RMSE_TOL)
            and abs(c["bias"]) <= abs(b["bias"]) + 1.0
            and all(c["seg"].get(k, 0) >= v - 2 for k, v in b["seg"].items()))

def line(name, r, w=None):
    return (f"{name:38} within 5 g {r['w5']:6.1f}/{r['n']:.0f} ({r['seeds']}) ±10% {r['w10']:6.1f} median {r['med']:4.1f}% bias {r['bias']:+.1f} g"
            f" RMSE {r['rmse']:.5f}" + (f" | walk-fwd {w['w5']:.1f}/{int(WF.sum())} ±10% {w['w10']:.1f}" if w else ""))

changes_target = lambda over, opts: "rebase" in over

def phase(name, base_p, base_o, cands, top_n):
    b1 = score(base_p, base_o, 1)
    log(f"{name} STAGE 1 (1 model)", line("BASE", b1))
    s1 = []
    for cname, over, opts in cands:
        r = score({**base_p, **over}, base_o | opts, 1)
        ok = r["w5"] >= b1["w5"] + 2 and r["w10"] >= b1["w10"] - 1
        log(f"{name} STAGE 1", line(cname, r), "| goes on" if ok else "")
        if ok:
            s1.append((r["w5"], cname, over, opts))
    top = sorted(s1, key=lambda x: -x[0])[:top_n]
    log(f"{name} STAGE 1 decision:", [n for _, n, _, _ in top] or "none")
    b5, bw = score(base_p, base_o, 5), walk_forward(base_p, base_o)
    log(f"{name} STAGE 2 (5 models)", line("BASE", b5, bw))
    winners = []
    for _, cname, over, opts in top:
        p, o = {**base_p, **over}, base_o | opts
        r, w = score(p, o, 5), walk_forward(p, o)
        ok = keeps(r, b5, changes_target(over, opts)) and w["w5"] >= bw["w5"] and w["w10"] >= bw["w10"]
        log(f"{name} STAGE 2", line(cname, r, w), "| KEPT" if ok else "| not kept")
        if ok:
            winners.append((r["w5"] - b5["w5"], cname, over, opts, r, w))
    best = ("BASE", {}, set(), b5, bw)
    for _, cname, over, opts, r, w in sorted(winners, key=lambda x: -x[0]):
        if best[0] == "BASE":
            best = (cname, over, set(opts), r, w)
            continue
        o2, opts2 = {**best[1], **over}, best[2] | opts
        r2, w2 = score({**base_p, **o2}, base_o | opts2, 5), walk_forward({**base_p, **o2}, base_o | opts2)
        ok = keeps(r2, best[3], changes_target(o2, opts2)) and w2["w5"] >= best[4]["w5"] and w2["w10"] >= best[4]["w10"]
        log(f"{name} STAGE 3", line(f"{best[0]} + {cname}", r2, w2), "| KEPT" if ok else "| not kept")
        if ok:
            best = (f"{best[0]} + {cname}", o2, opts2, r2, w2)
    log(f"{name} WINNER:", best[0], json.dumps(best[1]), sorted(best[2]))
    return {**base_p, **best[1]}, base_o | best[2], best[0]

BASE = {k: v for k, v in ml_core.get_params(ck).items() if not k.startswith("_")}
if ck == "tekion":
    BASE["rebase"] = "eaten"   # owner, 26 Nov: every model trains on eaten; cooked ("auto") is a candidate
OLD = dict(BASE)
BASE["model"] = "neural"   # the search tunes the network; a rule client's live rule stays in OLD
if ck in ("rippling", "tessolve"):   # 30 Nov: no settings yet (old defaults); start from Clario's proven setup + eaten (owner's rule)
    BASE.update({"target_mode": "category_offset", "loss": "pseudo_huber", "loss_delta": 0.005, "learning_rate": 0.003,
                 "dropout": 0.1, "mask_padding": True, "rebase": "eaten", "mg_band": True, "co_menu": False,
                 "ensemble": 5, "test_size": 0.05})
log("BASE (live):", json.dumps(BASE), "| features:", LIVE_COLS)
LOSSES = [("loss mae", {"loss": "mae"}, set()), ("loss huber (switch 5 g)", {"loss": "huber"}, set())]
MODE = sys.argv[2] if len(sys.argv) > 2 else "full"
PDF = [("shortage weight 1.5", {"shortage_weight": 1.5}, set()), ("shortage weight 2", {"shortage_weight": 2.0}, set()),
       ("L2 1e-4", {"l2": 1e-4}, set()), ("L2 1e-3", {"l2": 1e-3}, set()), ("second dropout 0.1", {"dropout2": 0.1}, set()),
       ("second dropout 0.2", {"dropout2": 0.2}, set()), ("1 hidden layer (64)", {"dense_units": [64]}, set()),
       ("3 hidden layers (64/32/16)", {"dense_units": [64, 32, 16]}, set()), ("batch normalisation", {"batch_norm": True}, set()),
       ("lr halved on plateau", {"lr_schedule": "plateau"}, set()), ("bias tilt", {"bias_tilt": True}, set()),
       ("activation leaky_relu", {"activation": "leaky_relu"}, set()), ("activation elu", {"activation": "elu"}, set())]
CAL = [("calendar: month", {"calendar": "month"}, set()), ("calendar: month part (early/mid/late)", {"calendar": "month_part"}, set()),
       ("calendar: both", {"calendar": "both"}, set())]
if ck == "clario":
    A = CAL + [("rebase on eaten", {"rebase": "eaten"}, set()), ("rebase on the kitchen's file", {"rebase": True}, set()),
               ("no re-basing", {"rebase": False}, set()), ("day/holiday type on", {}, {"dayhol"}),
               ("kind of day as logged (veg/nonveg)", {}, {"mealday"}), ("kind of day off", {}, {"nokind"}),
               ("mg_band off", {"mg_band": False}, set()), ("co_menu on", {"co_menu": True}, set()),
               ("mask_padding off", {"mask_padding": False}, set()), ("target raw", {"target_mode": "raw"}, set()),
               ("loss mse", {"loss": "mse"}, set()), ("test_size 0.2", {"test_size": 0.2}, set())]
elif ck in ("tekion", "rippling", "tessolve"):
    A = CAL + [("rebase on cooked (auto)", {"rebase": "auto"}, set()), ("no re-basing", {"rebase": False}, set()),
               ("day/holiday type off", {}, {"nodayhol"}), ("kind of day from the menu", {}, {"kind"}),
               ("kind of day off", {}, {"nokind"}), ("mg_band off", {"mg_band": False}, set()),
               ("mg bands " + {"rippling": "200/400/600", "tessolve": "450/600/660"}.get(ck, "700/850/1000"), {}, {"bands2"}),
               *([("day/holiday type on", {}, {"dayhol"})] if ck == "tessolve" else []),
               ("kind of day as logged (veg/nonveg)", {}, {"mealday"}), ("co_menu on", {"co_menu": True}, set()),
               ("re-basing window 30 days", {"rebase_days": 30}, set()), ("re-basing window 60 days", {"rebase_days": 60}, set()),
               *([("old settings (all of it)", {k: v for k, v in OLD.items() if k != "seed"}, set())] if ck in ("rippling", "tessolve") else []),
               ("mask_padding off", {"mask_padding": False}, set()), ("target raw", {"target_mode": "raw"}, set()),
               ("loss mse", {"loss": "mse"}, set()), ("test_size 0.2", {"test_size": 0.2}, set())] + LOSSES + PDF
else:
    A = CAL
if MODE == "losses":   # owner, 26 Nov: "are we also seeing the error function?" - MAE and Huber against the live loss
    A = LOSSES
if MODE == "pdf":      # owner, 26 Nov: every item of the tuning PDF for every client
    A = PDF
PA, OA, NA = phase("A", BASE, set(), A, 6)
if MODE in ("losses", "pdf") and NA == "BASE":
    log(f"{MODE}: nothing passed; the live setup stays"); sys.exit(0)
if MODE == "full" and (ck in ("clario", "tekion", "rippling", "tessolve") or NA != "BASE"):
    KNOBS = {"dropout": [0.05, 0.2, 0.3], "learning_rate": [0.001, 0.005, 0.01], "item_emb_dim": [4, 16],
             "dense_units": [[32, 16], [128, 64]], "batch": [16, 64], "early_stopping": [3, 8],
             "activation": ["gelu"], "optimizer": ["adamw"], "loss_delta": [0.0025, 0.01]}
    B = [(f"{k}={v}", {k: v}, set()) for k, vals in KNOBS.items() for v in vals if PA.get(k) != v]
    PB, OB, NB = phase("B", PA, OA, B, 4)
else:
    PB, OB, NB = PA, OA, "BASE"
    log("B skipped (Odessia settings searched on 26 Nov, A kept the base)")

# G1: averaged models
best5, bw5 = score(PB, OB, 5), walk_forward(PB, OB, 5)
ENS = 5
for e in (3, 7):
    r, w = score(PB, OB, e), walk_forward(PB, OB, e)
    ok = keeps(r, best5, False) and w["w5"] >= bw5["w5"] and w["w10"] >= bw5["w10"]
    log("G1", line(f"ensemble {e} (vs 5)", r, w), "| KEPT" if ok else "| not kept")
    if ok and ENS == 5:
        ENS = e

# FINAL
TRAIN_ALL = DATA[~DATA["date"].dt.normalize().isin(TEST_DATES)]
def median_rule(cases, train, days=60):
    st = ml_core.auto_standards(train.assign(per_pax=train["ideal_pp"]), days=days)
    g = {(c, k): v / 1000 for c, k, v in zip(st["category"], st["day"], st["grams"])}
    kind = cases["date"].map(cases.groupby("date")["category"].apply(ml_core.day_kind))
    return [ml_core.round005(g[(c, k)]) if (c, k) in g else (ml_core.round005(g[(c, "")]) if (c, "") in g else None)
            for c, k in zip(cases["category"], kind)]
kitchen = lambda cases: [ml_core.round005(p * v / m) for p, v, m in zip(cases["per_pax"], cases["vendor_mg"], cases["client_mg"])]
log(f"FINAL (pp only). {FINAL_NAME} shown now. Averaged models: {ENS}")
fin = {}
for name, p, o, e in ((([("live settings (as served now)", OLD, set(), 1)] if ck in ("rippling", "tessolve") else [])
                       + [("BASE (live)" if ck not in ("rippling", "tessolve") else "BASE (Clario setup + eaten)", BASE, set(), 5),
                          (f"WINNER: {NA} | {NB} | ensemble {ENS}", PB, OB, ENS)])):
    r, w, u = score(p, o, e), walk_forward(p, o, e), score(p, o, e, rows=FINAL_SET)
    fin[name] = (r, u)
    log(line(name, r, w), f"| {FINAL_NAME} {u['w5']:.1f}/{u['n']:.0f} ±10% {u['w10']:.1f} median {u['med']:.1f}%")
for name, pr in (("no model: category average", [ml_core.round005(v) for v in CASES["category"].map(TRAIN_ALL.groupby("category")["ideal_pp"].mean())]),
                 ("the kitchen's own plan (cooked / client MG)", kitchen(CASES)),
                 ("no model: 60-day median eaten", median_rule(CASES, TRAIN_ALL))):
    r = measure(CASES[CHOOSE].reset_index(drop=True), list(np.array(pr, dtype=object)[CHOOSE]))
    u = measure(CASES[FINAL_SET].reset_index(drop=True), list(np.array(pr, dtype=object)[FINAL_SET]))
    fin[name] = (r, u)
    log(f"{name:42} within 5 g {r['w5']:6.1f}/{r['n']} ±10% {r['w10']:6.1f} median {r['med']:4.1f}% | {FINAL_NAME} {u['w5']}/{u['n']} ±10% {u['w10']}")
log("BY KIND OF DAY (within 5 g), choosing tests | final set:")
for name, (r, u) in fin.items():
    parts = []
    for k in sorted(set(KIND)):
        mc, mf = KIND[CHOOSE] == k, KIND[FINAL_SET] == k
        parts.append(f"{k}: {r['w5_rows'][mc].sum():.1f}/{mc.sum()} | {u['w5_rows'][mf].sum():.1f}/{mf.sum()}")
    log(f"  {name:42} " + " ;  ".join(parts))
same = json.dumps([PB, sorted(OB), ENS], sort_keys=True) == json.dumps([BASE, [], 5], sort_keys=True)
tot = {}
for m in BT_MONTHS:
    cm = TRAIN_ALL[TRAIN_ALL["date"].dt.to_period("M") == m].reset_index(drop=True)
    if cm["date"].nunique() < 5:
        continue
    tr = TRAIN_ALL[TRAIN_ALL["date"] < m.start_time]
    if tr["date"].nunique() < 60:   # a month needs history to learn from (Tessolve's data starts Jan 2025)
        continue
    hold = set(DATA.loc[DATA["date"] >= m.start_time, "date"].dt.normalize()) | TEST_DATES
    # 30 Nov: a shorter re-basing window, backtested for the owner's decision only (not chosen on it)
    extra = {"tessolve": {"rebase_days": 60}, "rippling": {"rebase_days": 30}}.get(ck)
    for name, p, o in ([("BASE", BASE, set())] + ([] if same else [("WINNER", PB, OB)])
                       + ([(f"BASE + window {extra['rebase_days']} days", {**BASE, **extra}, set())] if extra else [])):
        xs = [measure(cm, train_predict(p, o, sd, 1, hold, cm, f"bt-{m}")["pred"]) for sd in s.SEEDS]
        t = tot.setdefault(name, [0, 0, 0]); t[0] += xs[0]["n"]; t[1] += np.mean([x["w5"] for x in xs]); t[2] += np.mean([x["w10"] for x in xs])
        mline = (mline + " | " if name != "BASE" else "") + f"BACKTEST {m} {name} {np.mean([x['w5'] for x in xs]):.1f}/{xs[0]['n']}"
    x = measure(cm, median_rule(cm, tr)); t = tot.setdefault("60-day median", [0, 0, 0]); t[0] += x["n"]; t[1] += x["w5"]; t[2] += x["w10"]
    log(f"{mline} | 60-day median {x['w5']:.0f} | history {tr['date'].nunique()} days")
for name, (n, w5, w10) in tot.items():
    log(f"BACKTEST {name:14} within 5 g {w5:7.1f}/{n} ±10% {w10:7.1f}")
json.dump({"A": [NA, PA, sorted(OA)], "B": [NB, PB, sorted(OB)], "ensemble": ENS}, open(os.path.join(SP, f"site_search_{ck}_result.json"), "w"), default=str)
if ck == "clario":
    shutil.rmtree(tmpd, ignore_errors=True)
log("done")
