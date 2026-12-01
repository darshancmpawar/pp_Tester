"""
Monthly backtest: how the client's live settings do month by month, the way the tool runs in real life.

For each of the newest N months that have days outside the test cases: train with the settings in
model_params.json on every day before the month (auto re-basing learns that data's standards), then
predict every dish of the month that is not a test-case day. Scored within 5 g, within ±10% and
kitchen cost (MG^0 / √MG / MG, shortage ×1.5), mean of seeds 42 / 7 / 123. The kitchen's own cooked
amount is shown beside it; on dishes with no leftover it is exact by definition (eaten = cooked).

Trains in temporary folders: artifacts/ and model_params.json are not touched. Slow: months × 3 seeds
× the client's ensemble size trainings (Tekion, 6 months: about 30 minutes).

Usage:
    python scripts/backtest.py --client tekion [--months 6]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from datetime import datetime

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

import ml_core                                       # noqa: E402
import test_model                                    # noqa: E402
from client_logic import get_logic                   # noqa: E402
from scripts.search import MG_POWERS, SEEDS, SHORTAGE_WEIGHT, mg_cost   # noqa: E402


def backtest_months(dates, test_dates, n):
    """The newest n calendar months with at least one day that is not a test-case day."""
    free = pd.DatetimeIndex(dates).normalize().difference(pd.DatetimeIndex(list(test_dates)))
    return sorted(set(free.to_period("M")))[-n:]


def run_month(ck, L, data, month, test_dates, seed):
    """Train on the days before `month` (test-case days excluded), predict the month's other days."""
    days = data["date"].dt.normalize()
    cases = data[(data["date"].dt.to_period("M") == month) & ~days.isin(test_dates)].reset_index(drop=True)
    later = set(days[data["date"] >= month.start_time])
    real_dir, real_hold = ml_core.ARTIFACT_DIR, ml_core.holdout_dates
    tmp = tempfile.mkdtemp(prefix=f"{ck}_backtest_")
    try:
        ml_core.ARTIFACT_DIR = tmp
        ml_core._model_cache.clear()
        ml_core.holdout_dates = lambda _ck: later | set(test_dates)
        ml_core.train_model(ck, test_model.CLIENT_DB[ck]["dataset"], L,
                            params={**ml_core.get_params(ck), "seed": seed})
        r = pd.DataFrame(test_model.run_cases(ck, L, cases))
    finally:
        ml_core.ARTIFACT_DIR, ml_core.holdout_dates = real_dir, real_hold
        ml_core._model_cache.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    pred = (r["pred"] if "pred" in r else pd.Series(np.nan, index=r.index)).fillna(0).to_numpy(float)
    mg = pd.to_numeric(cases["client_mg"], errors="coerce").fillna(1).to_numpy(float)
    return {"dishes": len(r), "within 5 g": int(r["within_5g"].sum()), "within ±10%": int(r["within"].sum()),
            **{f"cost {k}": mg_cost(pred, r["actual"].to_numpy(float), mg, SHORTAGE_WEIGHT, p)
               for k, p in MG_POWERS.items()}}, cases


def kitchen_within_5g(cases):
    """Dishes where the kitchen's own cooked amount per client person was within 5 g of what was eaten."""
    if not {"per_pax", "vendor_mg"} <= set(cases.columns):
        return None
    cooked = (cases["per_pax"] * cases["vendor_mg"] / cases["client_mg"]).map(ml_core.round005)
    return int(((cooked - cases["ideal_pp"].map(ml_core.round005)).abs().round(6) <= 0.005).sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--client", required=True, help="Client key, e.g. tekion.")
    parser.add_argument("--months", type=int, default=6, help="How many of the newest months (default 6).")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ck, L = args.client, get_logic(args.client)
    info = test_model.CLIENT_DB[ck]
    data = test_model.read_frame(info["dataset"], info.get("sheet", 0))
    data["date"] = pd.to_datetime(data["date"])
    test_dates = set(ml_core.holdout_dates(ck))
    months = backtest_months(data["date"], test_dates, args.months)
    params = ml_core.get_params(ck)

    rows = []
    for m in months:
        runs = [run_month(ck, L, data, m, test_dates, sd) for sd in SEEDS]
        mean = {k: float(np.mean([r[k] for r, _ in runs])) for k in runs[0][0]}
        k5 = kitchen_within_5g(runs[0][1])
        rows.append({"month": str(m), **mean, "kitchen within 5 g": k5,
                     "per seed": "/".join(str(r["within 5 g"]) for r, _ in runs)})
        print(f"{m}: within 5 g {mean['within 5 g']:.1f}/{mean['dishes']:.0f} ({rows[-1]['per seed']}), "
              f"±10% {mean['within ±10%']:.1f}, kitchen {k5}", flush=True)
    table = pd.DataFrame(rows)
    total = table.drop(columns=["month", "per seed"]).sum(min_count=1)
    text = (f"# Monthly backtest — {ck} ({datetime.now():%Y-%m-%d %H:%M})\n\n"
            f"Settings: model_params.json (rebase={params['rebase']}, ensemble {params['ensemble']}); "
            f"seeds {SEEDS}; each month trained on the days before it; test-case days left out.\n\n"
            + test_model.md_table(list(table.columns), table.round(1).values.tolist()) + "\n\n"
            + f"**Total:** within 5 g {total['within 5 g']:.1f} of {total['dishes']:.0f} "
              f"({total['within 5 g'] / total['dishes']:.0%}), within ±10% {total['within ±10%']:.1f}"
            + (f", the kitchen's own amount {total['kitchen within 5 g']:.0f}" if pd.notna(total["kitchen within 5 g"]) else "")
            + ".\n")
    path = os.path.join(test_model.REPORT_DIR, ck, f"backtest-{datetime.now():%Y%m%d-%H%M%S}.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
