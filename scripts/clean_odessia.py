"""
Usage, from the project root:  python scripts/clean_odessia.py <owner's file.xlsx> data/<dataset>.xlsx
Odessia dataset from the OWNER's cleaned file (2026-11-26). Owner's fixes kept (biryani 220 g, 220 g dal/sambar fixes,
names, desserts removed). On top, as the owner approved:
  0. koli sukka + non-veg "dry"/"sukka" dishes -> Non Veg Dry, sundals -> Veg Dry (owner, 26 Nov);
  1. buttermilk rows (Masala Chaas / Majjige) removed;  2. 9 Apr 2025 (two menus) dropped;
  3. days with per-pax plan values on the wrong dishes dropped (same detector as the first file), not guessed;
     days where a non-veg dish carries a dessert / veg dish plan value (< 80 g) dropped;
  4. rows with wastage_recorded = False and no weighed waste: wastage = cooked x that category's waste share in the
     recorded rows (Jun 2024 - Jun 2025), ideal_weight and ideal_pp recomputed (owner: "subtract typical waste").
Every drop goes on the corrections sheet; imputed rows carry wastage_imputed = True; the shares go on waste_shares.
"""
import sys, pandas as pd, numpy as np
src, out = sys.argv[1], sys.argv[2]
d = pd.read_excel(src); d["date"] = pd.to_datetime(d["date"]); d["excelrow"] = d.index + 2
log = []
def drop(mask, fix, before):
    global d
    for _, r in d[mask].iterrows():
        log.append({"date": r["date"].date(), "excelrow": r["excelrow"], "dish": r["menu_items"], "fix": fix,
                    "before": before(r), "after": "(removed)"})
    d = d[~mask]

# owner, 26 Nov: koli sukka and non-veg dishes named dry / sukka are Non Veg Dry; every sundal is Veg Dry;
# Ambur / Malabar biryani stay Flavour Rice (no chicken or mutton in the name)
name = d["menu_items"].astype(str)
nv_dry = (name.str.contains(r"\bdry\b|sukka", case=False, regex=True)
          & (d["category"].str.startswith("Non Veg Curry") | name.str.contains("koli sukka", case=False)))
sundal = name.str.contains("sundal", case=False) & (d["category"] != "Veg Dry")
for mask, cat, mt in ((nv_dry, "Non Veg Dry", "non veg"), (sundal, "Veg Dry", "veg")):
    for _, r in d[mask].iterrows():
        log.append({"date": r["date"].date(), "excelrow": r["excelrow"], "dish": r["menu_items"],
                    "fix": "category (owner, 26 Nov)", "before": r["category"], "after": cat})
    d.loc[mask, "category"], d.loc[mask, "meal_type"] = cat, mt
print("recategorised: non veg dry", int(nv_dry.sum()), "| sundal", int(sundal.sum()))

drop(d["menu_items"].str.contains(r"masala chaa?s|majjige", case=False, regex=True),
     "buttermilk filed as a main dish: removed", lambda r: r["category"])
drop(d["date"] == "2025-04-09", "two menus on one date: day left out", lambda r: r["category"])

d["q"] = d["date"].dt.to_period("Q")
std = d.groupby(["q", "category"])["per pax"].agg(lambda s: s.round(3).mode().iloc[0])
d["std"] = [std[(q, c)] for q, c in zip(d.q, d.category)]
d["off"] = (d["per pax"] / d["std"] - 1).abs() > 0.25
others = {q: set(s.round(3)) for q, s in std.groupby(level=0)}
d["other"] = [o and round(v, 3) in others[q] - {round(s, 3)} for o, v, q, s in zip(d.off, d["per pax"], d.q, d["std"])]
day = d.groupby("date").agg(off=("off", "sum"), other=("other", "sum"))
rot = set(day[(day.off >= 2) & (day.other >= 2)].index)
drop(d["date"].isin(rot), "per-pax plan values on the wrong dishes (rotated) on this day: day dropped, not guessed",
     lambda r: f"{r['category']}: plan {r['per pax'] * 1000:.0f} g (category's {r['std'] * 1000:.0f} g)")
# single swaps the day rule misses: a non-veg dish carrying a dessert / veg dish plan value (30-66 g vs 99-300 g)
swap_days = set(d.loc[d["category"].str.startswith("Non Veg") & (d["per pax"] < 0.08), "date"])
drop(d["date"].isin(swap_days),
     "a non-veg dish carried another dish's plan value (swapped) on this day: day dropped (dropping only the row "
     "would make it look like a veg day)",
     lambda r: f"{r['category']}: plan {r['per pax'] * 1000:.0f} g")
d = d.drop(columns=["q", "std", "off", "other", "excelrow"])

rec = d[d["wastage_recorded"] == True]
share = (rec.groupby("category")["wastage"].sum() / rec.groupby("category")["quantity"].sum())
imp = (d["wastage_recorded"] == False) & (d["wastage"] == 0)
d["wastage_imputed"] = imp
d.loc[imp, "wastage"] = (d.loc[imp, "quantity"] * d.loc[imp, "category"].map(share)).round(3)
d["ideal_weight"] = d["quantity"] - d["wastage"]
d["ideal_pp"] = d["ideal_weight"] / d["client_mg"]

assert np.allclose(d["per pax"] * d["vendor_mg"], d["quantity"], atol=0.05)
assert np.allclose(d["quantity"] - d["wastage"], d["ideal_weight"], atol=1e-9)
assert np.allclose(d["ideal_weight"] / d["client_mg"], d["ideal_pp"], atol=1e-12)
assert d["category"].map(share).notna().all()
with pd.ExcelWriter(out) as w:
    d.assign(date=d["date"].dt.date).to_excel(w, sheet_name="Sheet1", index=False)
    pd.DataFrame(log).to_excel(w, sheet_name="corrections", index=False)
    (share * 100).round(2).rename("waste % of cooked (recorded rows, Jun 2024 - Jun 2025)").reset_index().to_excel(
        w, sheet_name="waste_shares", index=False)
    pd.DataFrame({"note": [
        "2026-11-26: built from the owner's Odessia_Dataset_cleaned.xlsx. Buttermilk rows and 9 Apr 2025 removed; days with "
        "plan values on the wrong dishes dropped (corrections). Rows with wastage_recorded = False and no weighed waste: "
        "wastage = cooked x the category's share on waste_shares (wastage_imputed = True); ideal_weight / ideal_pp recomputed."]}
    ).to_excel(w, sheet_name="note", index=False)
print(f"{len(d)} rows, {d.date.nunique()} days | removed: buttermilk {sum(1 for e in log if 'buttermilk' in e['fix'])}, "
      f"two-menu {sum(1 for e in log if 'two menus' in e['fix'])}, rotated days {len(rot)} "
      f"({sum(1 for e in log if 'rotated' in e['fix'])} rows) | imputed waste on {int(imp.sum())} rows")
print("waste shares %:", (share * 100).round(1).to_dict())
print("rotated days per month:", pd.Series(sorted(rot)).dt.to_period("M").value_counts().sort_index().to_dict())
print("days kept per month 2026:", d[d.date >= "2026-01-01"].groupby(d["date"].dt.to_period("M"))["date"].nunique().to_dict())
