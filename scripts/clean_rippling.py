"""
Usage, from the project root:  python scripts/clean_rippling.py <owner's file.xlsx> data/<dataset>.xlsx
Then: python scripts/rippling_veg_dry.py data/Rippling_Dataset.xlsx test_cases/rippling_test.xlsx
Rippling dataset from the owner's file (2026-11-30, `Rippling_Dataset (1).xlsx`), used as it is except, as the owner approved
for Odessia: dishes under the wrong kind of category are moved (a chicken dish filed as Veg Curry -> Non Veg Curry; vegetable
dishes filed as Non Veg Curry -> Veg Curry if a gravy, else Veg Dry), and meal_day follows the menu after the moves.
Nothing is dropped: the audit found no rotated values, desserts, two-menu days or bad days. Every move is on `corrections`.
"""
import sys, pandas as pd, numpy as np
src, out = sys.argv[1], sys.argv[2]
d = pd.read_excel(src); d["date"] = pd.to_datetime(d["date"]); d["excelrow"] = d.index + 2
NV = r"chicken|chieken|mutton|\begg\b|\banda\b|fish|prawn|murg|keema|kheema|kozhi|gosht|lamb|biryani|biriyani"
name = d["menu_items"].astype(str)
nvcat = d["category"].str.startswith("Non Veg")
to_nv = ~nvcat & name.str.contains(r"kozhi", case=False)
to_veg = nvcat & ~name.str.contains(NV, case=False, regex=True) & name.str.contains(r"vegg", case=False)
log = []
for mask, new in ((to_nv, lambda r: "Non Veg Curry"), (to_veg, lambda r: "Veg Curry" if "gravy" in r["menu_items"].lower() else "Veg Dry")):
    for i, r in d[mask].iterrows():
        cat = new(r)
        log.append({"date": r["date"].date(), "excelrow": r["excelrow"], "dish": r["menu_items"], "fix": "wrong kind of category",
                    "before": r["category"], "after": cat})
        d.loc[i, "category"] = cat
        d.loc[i, "meal_type"] = "non veg" if cat.startswith("Non Veg") else "veg"
has_nv = d["date"].map(d[d["category"].str.startswith("Non Veg")].groupby("date").size()).notna()
d["meal_day"] = np.where(has_nv, "nonveg", "veg")
d = d.drop(columns=["excelrow"])
assert np.allclose(d["per pax"] * d["vendor_mg"], d["quantity"], atol=0.05)
assert np.allclose(d["quantity"] - d["wastage"], d["ideal_weight"], atol=0.05)
assert np.allclose(d["ideal_weight"] / d["client_mg"], d["ideal_pp"], atol=1e-6)
with pd.ExcelWriter(out) as w:
    d.assign(date=d["date"].dt.date).to_excel(w, sheet_name="Sheet1", index=False)
    pd.DataFrame(log).to_excel(w, sheet_name="corrections", index=False)
    pd.DataFrame({"note": ["2026-11-30: the owner's Rippling_Dataset (1).xlsx (2,742 rows, 380 days, Sep 2024 - Oct 2026), used as "
                           "it is except the category moves on `corrections`. Two different veg-dry dishes (North / South counters) "
                           "on 144 days since Aug 2025 are both real and both predicted."]}).to_excel(w, sheet_name="note", index=False)
print(f"{len(d)} rows, {d.date.nunique()} days | moved: {len(log)}")
print(pd.DataFrame(log)[["date", "dish", "before", "after"]].to_string(index=False))
