"""
Usage, from the project root:  python scripts/clean_tessolve.py <owner's file.xlsx> data/<dataset>.xlsx
Tessolve dataset from the owner's file (2026-11-30, `Tessolve_Dataset.xlsx`), used as it is except:
  - the second rice (boiled / red rice, ~25 g eaten vs ~125 g for white rice) gets its own category, Healthy Rice
    (owner: "2 box one white rice and other healthy rice"; the old file had it too);
  - the one dessert (Gulab Jamun, filed as Rasam) removed, as for Clario / Odessia;
  - 29 Jan 2025 dropped: its plan values sit on the wrong dishes (Mix Veg Palya at 230 g, flavour rice's plan, on a day with
    no flavour rice). Every change is on `corrections`.
"""
import sys, pandas as pd, numpy as np
src, out = sys.argv[1], sys.argv[2]
d = pd.read_excel(src); d["date"] = pd.to_datetime(d["date"]); d["excelrow"] = d.index + 2
log = []
name = d["menu_items"].astype(str).str.strip().str.lower()
healthy = (d["category"] == "White Rice") & name.str.contains(r"boiled|red rice|brown rice", regex=True)
for _, r in d[healthy].iterrows():
    log.append({"date": r["date"].date(), "excelrow": r["excelrow"], "dish": r["menu_items"], "fix": "second rice: its own category (owner)",
                "before": "White Rice", "after": "Healthy Rice"})
d.loc[healthy, "category"] = "Healthy Rice"
def drop(mask, fix):
    global d
    for _, r in d[mask].iterrows():
        log.append({"date": r["date"].date(), "excelrow": r["excelrow"], "dish": r["menu_items"], "fix": fix, "before": r["category"], "after": "(removed)"})
    d = d[~mask]
drop(name.str.contains("gulab jamun"), "dessert filed as a main dish: removed")
drop(d["date"] == "2025-01-29", "plan values on the wrong dishes (Mix Veg Palya at flavour rice's 230 g, no flavour rice that day): day dropped, not guessed")
d = d.drop(columns=["excelrow"])
assert np.allclose(d["per pax"] * d["vendor_mg"], d["quantity"], atol=0.05)
assert np.allclose(d["quantity"] - d["wastage"], d["ideal_weight"], atol=0.05)
with pd.ExcelWriter(out) as w:
    d.assign(date=d["date"].dt.date).to_excel(w, sheet_name="Sheet1", index=False)
    pd.DataFrame(log).to_excel(w, sheet_name="corrections", index=False)
    pd.DataFrame({"note": ["2026-11-30: the owner's Tessolve_Dataset.xlsx (2,824 rows, 374 days, Jan 2025 - Jun 2026, all veg), used as it "
                           "is except the changes on `corrections`. Short menus (2-7 dishes) on 50 days in Oct 2025 - Jun 2026 are real: "
                           "white rice eaten nearly doubles on them."]}).to_excel(w, sheet_name="note", index=False)
c = pd.DataFrame(log)
print(f"{len(d)} rows, {d.date.nunique()} days | changes:", c["fix"].str.split(":").str[0].value_counts().to_dict())
print("categories:", d["category"].value_counts().to_dict())
print("healthy rice eaten g median:", round(d.loc[d.category == "Healthy Rice", "ideal_pp"].median() * 1000, 1),
      "| white rice:", round(d.loc[d.category == "White Rice", "ideal_pp"].median() * 1000, 1))
