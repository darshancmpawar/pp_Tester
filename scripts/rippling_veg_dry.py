"""
Owner, 30 Nov (Rippling): North / South veg dry "depends on the item"; in the tool the first box is North, the second
South. Every Veg Dry row → North Veg Dry or South Veg Dry by the dish's name (SOUTH words; everything else North), in the
dataset (logged on `corrections`, the dish list on `veg_dry_sides`) and on the test workbook's cases sheet.
usage (from the project root, on a new Rippling file):
    python scripts/rippling_veg_dry.py data/Rippling_Dataset.xlsx test_cases/rippling_test.xlsx
"""
import sys, openpyxl, pandas as pd
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import client_logic

SOUTH = ("poriyal", "palya", "thoran", "toran", "podimas", "kootu", "usli", "usili", "avial", "mezhukkupuratti", "varuval",
         "vepudu", "foogath", "sundal", "oggarane", "kalu", "keerai", "chow chow", "ennegayi", "kerala", "chettinad", "andhra",
         "mangalore", "karuveppilai", "milagu", "kovakkai", "vazhakkai", "vaazhakkai", "avarakkai", "pavakkai", "vendakkai",
         "urulai", "thokku", "ghee roast", "south", "heeraikai", "heerekayi", "kumbalakayi", "soppu", "coconut", "mustard",
         "kaya", "yam", "raw banana", "rawbanana", "ridge gourd", "ridgegourd", "snake gourd", "ivy gourd", "alasande", "alsandae")
L = client_logic.get_logic("rippling")
side = lambda name: "South Veg Dry" if any(w in L.canonicalize_dish(name) for w in SOUTH) else "North Veg Dry"
assert side("Chow Chow Palya") == "South Veg Dry" and side("Bhindi Do Pyaaza") == "North Veg Dry"
assert side("Beetroot Thoran") == "South Veg Dry" and side("Aloo Jeera") == "North Veg Dry"

data, book = sys.argv[1], sys.argv[2]
sheets = pd.read_excel(data, sheet_name=None)
d = sheets["Sheet1"]
vd = d["category"].astype(str).str.strip().str.lower() == "veg dry"
assert vd.sum() > 0, "already split?"
new = d.loc[vd, "menu_items"].map(side)
log = pd.DataFrame({"date": pd.to_datetime(d.loc[vd, "date"]).dt.date, "excelrow": d.index[vd] + 2, "dish": d.loc[vd, "menu_items"],
                    "fix": "veg dry counter by dish (owner: depends on the item)", "before": d.loc[vd, "category"], "after": new})
d.loc[vd, "category"] = new
sides = (log.assign(dish=log["dish"].map(L.canonicalize_dish)).groupby(["after", "dish"]).size().rename("rows").reset_index()
         .rename(columns={"after": "counter"}).sort_values(["counter", "rows"], ascending=[True, False]))
sheets["corrections"] = pd.concat([sheets["corrections"], log], ignore_index=True)
sheets["veg_dry_sides"] = sides
sheets["note"] = pd.concat([sheets["note"], pd.DataFrame({"note": [
    "2026-11-30 (owner): Veg Dry split into North Veg Dry / South Veg Dry by the dish: South = names with " + ", ".join(SOUTH)
    + "; everything else North. Correct a dish on `veg_dry_sides` and re-run scripts/rippling_veg_dry.py on a new file."]})],
    ignore_index=True)
with pd.ExcelWriter(data) as w:
    for name, frame in sheets.items():
        if name == "Sheet1":
            frame = frame.assign(date=pd.to_datetime(frame["date"]).dt.date)
        frame.to_excel(w, sheet_name=name, index=False)

wb = openpyxl.load_workbook(book); ws = wb["cases"]
head = [c.value for c in ws[1]]
ci, di = head.index("category") + 1, head.index("menu_items") + 1
moved = 0
for r in range(2, ws.max_row + 1):
    if str(ws.cell(r, ci).value).strip().lower() == "veg dry":
        ws.cell(r, ci).value = side(str(ws.cell(r, di).value)); moved += 1
wb.save(book)
print(f"dataset: {vd.sum()} veg dry rows → {new.value_counts().to_dict()} | {len(sides)} dishes | test cases moved: {moved}")
