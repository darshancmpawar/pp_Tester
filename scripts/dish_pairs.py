"""
Candidate same-dish name pairs for one client, to review by hand before adding them to its dish_map in client_logic.py
(the A4 data cleanup). Names are read after the client's current dish_map, so pairs already merged do not come back.
  same after the spelling rules  (biriyani = biryani, daal = dal, ... ) -> almost always one dish
  same words in another order    (owner, 30 Nov: "ghee jeera rice / jeera ghee rice its same")
  >= 86% alike (difflib)         -> often one dish, but check: dal maharani vs makhani, malai vs lauki kofta stay apart
Usage, from the project root:  python scripts/dish_pairs.py <client>      (CSV in reports/<client>/dish_pairs.csv)
"""
import os, re, sys, difflib
import pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import ml_core
from client_logic import get_logic
from client_database import CLIENT_DB

VAR = [(r"biri?a?yani|biryani|birayani|biriyani|biryanii", "biryani"), (r"chapath?i|chappathi|chapati", "chapati"),
       (r"channa|chenna", "chana"), (r"daal|dhal", "dal"), (r"sambhar", "sambar"), (r"parath?a|parota|parotta|parata", "paratha"),
       (r"pulav|pulaav", "pulao"), (r"makhani|makhni|makhanwala", "makhani"), (r"k[h]?ol[h]?apuri", "kolhapuri"), (r"gobhi", "gobi"),
       (r"rasm\b", "rasam"), (r"tomoto|tamato", "tomato"), (r"zeera", "jeera"), (r"alu\b", "aloo"), (r"mung\b|monng", "moong"),
       (r"masale\b", "masala"), (r"korma", "kurma"), (r"bhindi|bindi", "bhindi"), (r"panner", "paneer"),
       (r"lasooni|lassoni|lahsuni", "lasooni"), (r"gujrati|gujarathi|gujarati", "gujarati"), (r"dhaba|dhabha", "dhaba"),
       (r"hyderabad\b|hyd\b", "hyderabadi"), (r"lucknovi|lucknowi|laknovi", "lucknowi")]

def squash(s):
    for a, b in VAR:
        s = re.sub(a, b, s)
    return re.sub(r"[^a-z0-9]", "", s)

def words(s):
    return " ".join(sorted(re.sub(r"[^a-z0-9 ]", " ", s).split()))

def pairs(df):
    """[(category, name a, name b, servings a, servings b, why)] for one dataset (canonical names)."""
    out = []
    for cat, g in df.groupby("category"):
        cnt = g["menu_items"].value_counts()
        names = sorted(cnt.index)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                why = ("spelling" if squash(a) == squash(b) else "word order" if words(a) == words(b)
                       else f"{difflib.SequenceMatcher(None, a, b).ratio():.0%} alike"
                       if difflib.SequenceMatcher(None, a, b).ratio() >= 0.86 else None)
                if why:
                    out.append((cat, a, b, int(cnt[a]), int(cnt[b]), why))
    return out

if __name__ == "__main__":
    assert pairs(pd.DataFrame({"category": ["rice"] * 3, "menu_items": ["ghee jeera rice", "jeera ghee rice", "lemon rice"]})) \
        == [("rice", "ghee jeera rice", "jeera ghee rice", 1, 1, "word order")]
    ck = sys.argv[1]
    df = ml_core.load_dataset(ck, CLIENT_DB[ck]["dataset"], get_logic(ck))
    res = pd.DataFrame(pairs(df), columns=["category", "name a", "name b", "servings a", "servings b", "why"])
    os.makedirs(os.path.join(ROOT, "reports", ck), exist_ok=True)
    res.to_csv(os.path.join(ROOT, "reports", ck, "dish_pairs.csv"), index=False)
    print(f"{ck}: {len(res)} pairs to review ({res['why'].value_counts().to_dict()}) -> reports/{ck}/dish_pairs.csv")
    print(res.to_string(index=False))
