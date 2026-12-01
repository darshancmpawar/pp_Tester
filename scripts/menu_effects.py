"""
Owner, 30 Nov: "for all clients like clario check presence on one item impacting other items in the menu".
Step 1, measure only, on each client's TRAINING days (prepare_dataset drops every test-case day):
  residual r = eaten per head - the median of its category that month (and kind of day), so drift is out;
  effect(X on Y) = median r of Y on days with X - median r of Y on days without X, in grams.
X = another category on the menu | a frequent dish (>= 15 days) of another category | a short / long menu (2+ dishes
fewer / more than the client's usual) | a second dish of Y's own category that day.
Kept: |effect| >= 5 g, >= 15 days with X and >= 15 without, Benjamini-Hochberg q < 0.05 (Mann-Whitney) over all of the
client's tests.
Usage, from the project root:  python scripts/menu_effects.py [client ...]   (all clients when none; CSV in reports/<client>/)
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import ml_core
from client_logic import get_logic
from client_database import CLIENT_DB

MIN_G, MIN_DAYS, Q = 5.0, 15, 0.05

def effects(df):
    df = df.copy()
    kind = df["date"].map(df.groupby("date")["category"].apply(ml_core.day_kind))
    df["kind"] = kind
    df["r"] = (df["ideal_pp"] - df.groupby(["category", df["date"].dt.to_period("M"), "kind"])["ideal_pp"].transform("median")) * 1000
    days = df.groupby("date").agg(cats=("category", set), items=("menu_items", set), n=("menu_items", "size"))
    usual = days["n"].median()
    flags = {}
    for c in sorted(df["category"].unique()):
        flags[("category", c)] = days["cats"].map(lambda s: c in s)
    top = df.groupby(["category", "menu_items"])["date"].nunique()
    for (c, it), nd in top[top >= MIN_DAYS].items():
        flags[("dish", f"{it} [{c}]")] = days["items"].map(lambda s: it in s)
    flags[("menu", f"short menu (<= {usual - 2:.0f} dishes)")] = days["n"] <= usual - 2
    flags[("menu", f"long menu (>= {usual + 2:.0f} dishes)")] = days["n"] >= usual + 2
    two = df.groupby(["date", "category"]).size()
    out = []
    for y in sorted(df["category"].unique()):
        rows = df[df["category"] == y]
        for (typ, name), f in flags.items():
            if (typ == "category" and name == y) or (typ == "dish" and name.endswith(f"[{y}]")):
                continue
            has = rows["date"].map(f).astype(bool)
            out.append((y, typ, name, has, rows))
        has2 = pd.Series([two.get((d, y), 0) >= 2 for d in rows["date"]], index=rows.index)
        out.append((y, "same category", f"2+ {y} dishes that day", has2, rows))
    res = []
    for y, typ, name, has, rows in out:
        a, b = rows.loc[has, "r"], rows.loc[~has, "r"]
        da, db = rows.loc[has, "date"].nunique(), rows.loc[~has, "date"].nunique()
        if da < MIN_DAYS or db < MIN_DAYS:
            continue
        p = mannwhitneyu(a, b).pvalue
        res.append({"target": y, "type": typ, "present": name, "effect_g": a.median() - b.median(), "days_with": da,
                    "days_without": db, "p": p})
    r = pd.DataFrame(res).sort_values("p").reset_index(drop=True)
    m = len(r)
    r["q"] = (r["p"] * m / (np.arange(m) + 1))[::-1].cummin()[::-1].clip(upper=1)   # Benjamini-Hochberg
    return r, usual

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for ck in sys.argv[1:] or ("clario", "odessia", "tekion", "rippling", "tessolve"):
        L = get_logic(ck)
        df = ml_core.prepare_dataset(ck, CLIENT_DB[ck]["dataset"], L)
        r, usual = effects(df)
        keep = r[(r["effect_g"].abs() >= MIN_G) & (r["q"] < Q)].sort_values("effect_g", key=abs, ascending=False)
        print(f"== {ck}: {df['date'].nunique()} training days, usual menu {usual:.0f} dishes, {len(r)} tests, {len(keep)} kept")
        print(keep.head(40).round({"effect_g": 1, "p": 6, "q": 4}).to_string(index=False))
        r.to_csv(os.path.join(ROOT, "reports", ck, "menu_effects.csv"), index=False)
