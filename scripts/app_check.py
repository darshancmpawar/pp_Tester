"""
The real app, headless: fill in one real day from a client's test cases (its own menu and headcounts), press Predict,
print the plans beside what was eaten. A second dish of a category goes to the "… 2" box, each non-veg dish to its own
non-veg box. Optionally plan the same menu for another date (e.g. a biryani menu on a Wednesday).
Usage, from the project root:  python scripts/app_check.py <client> <date> [plan for date]
"""
import os, re, sys
import pandas as pd
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1 import element_tree as et
from streamlit.proto.WidgetStates_pb2 import WidgetState
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); sys.stdout.reconfigure(encoding="utf-8")
from client_logic import get_logic

_known_state = et.Selectbox._widget_state
def _typed_state(self):
    """A dish typed into a dropdown (accept_new_options) goes to the app as its text, as the browser sends it;
    the test harness only knows how to send listed options."""
    if self.value is not None and str(self.value) not in self.options:
        ws = WidgetState(); ws.id = self.id; ws.string_value = str(self.value); return ws
    return _known_state.fget(self)
et.Selectbox._widget_state = property(_typed_state)
et.Selectbox.index = property(lambda self: None if self.value is None or str(self.value) not in self.options
                              else self.options.index(str(self.value)))

ck, day = sys.argv[1], pd.Timestamp(sys.argv[2])
when = pd.Timestamp(sys.argv[3]) if len(sys.argv) > 3 else day
c = pd.read_excel(os.path.join(ROOT, "test_cases", f"{ck}_test.xlsx"), "cases")
c = c[pd.to_datetime(c["date"]) == day]
assert len(c), f"{day.date()} is not a test-case day of {ck}"
slug = lambda s: s.strip().lower().replace(" ", "_").replace("/", "_").replace("-", "_")
k = lambda n: f"{ck}::{n}"
nv = c["category"].str.lower().str.startswith("non")
L = get_logic(ck)

def pick(box_key, name):
    """A dish box: the known dish (as the app lists it), else typed as a new dish."""
    box, known = at.selectbox(key=box_key), L.canonicalize_dish(name).title()
    if known in box.options:
        box.set_value(known)
    else:
        box.set_value(name); print("new dish typed:", name)

at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=600).run()
at.selectbox(key="client_sel").select(next(o for o in at.selectbox(key="client_sel").options if o.lower() == ck)).run()
at.date_input(key=k("sel_date")).set_value(when.date()).run()
keys = {w.key for w in list(at.number_input) + list(at.selectbox) + list(at.toggle)}
if not nv.any() and k("is_nv") in keys:
    at.toggle(key=k("is_nv")).set_value(False).run()
for i, (_, r) in enumerate(c[nv].iterrows()):
    if k(f"nvc_{i}") not in keys:
        print("no non-veg box for", r["menu_items"]); continue
    box = at.selectbox(key=k(f"nvc_{i}"))
    box.select(next(o for o in box.options if o.lower() == r["category"].lower()))
    pick(k(f"nvi_{i}"), r["menu_items"]); at.run()
    if k(f"nvmg_{i}") in {w.key for w in at.number_input}:   # Tekion: the non-veg headcount per dish
        at.number_input(key=k(f"nvmg_{i}")).set_value(int(r["client_mg"]))
at.number_input(key=k("shared_cmg")).set_value(int(c.loc[~nv, "client_mg"].iloc[0] if (~nv).any() else c["client_mg"].iloc[0]))
seen, boxes = {}, {w.key for w in at.selectbox}
for _, r in c[~nv].iterrows():
    s = slug(r["category"]); seen[s] = seen.get(s, 0) + 1
    key = k(f"item_{s}" + (f"_{seen[s]}" if seen[s] > 1 else ""))
    if key in boxes:
        pick(key, r["menu_items"])
    else:
        print("no box for", r["category"], r["menu_items"])
at.run()
at.button(key=k("predict_btn")).click().run()
print(f"{ck}: menu of {day:%d %b %Y} planned for {when:%a %d %b} | errors: {[e.value for e in at.error]} | "
      f"exceptions: {[str(e.value)[:300] for e in at.exception]}")
for w in at.warning:
    print("warning:", w.value[:160])
for m in at.markdown:
    if "MG" in m.value and ("chip" in m.value or "plan" in m.value):
        print("CARD:", " ".join(re.sub(r"<[^>]+>", " ", m.value).split())[:200])
for df in at.dataframe[:2]:
    print(df.value.to_string(index=False)); print()
print("EATEN that day (g per head):")
print(c.assign(g=(c["ideal_pp"] * 1000).round(0))[["category", "menu_items", "client_mg", "g"]].to_string(index=False))
