"""
Client Logic — every client's tunable configuration in one file.

ARCHITECTURE:
  BaseLogic           — the contract + the default (Tekion-like) values
  Per-client classes  — override only what differs
  LOGIC_REGISTRY      — maps client key → logic class

TO ADD A CLIENT WITH THE SAME LOGIC:   add 1 line to LOGIC_REGISTRY
TO ADD A CLIENT WITH DIFFERENT LOGIC:  subclass, override, add to LOGIC_REGISTRY


═══ UNITS AND VOCABULARY (read this before touching any number) ═══

  MG   Meal Group — headcount. How many people eat that meal.
  PP   Per-Pax quantity — kilograms of one dish per person.
       Typical range 0.03 (rasam) to 0.22 (biryani).
  Total Qty = Client PP × Client MG     — what the client is billed for (kg)
  Vendor PP = Client PP + bump          — what the kitchen cooks per head (kg)
  Vendor MG = Total Qty / Vendor PP     — headcount implied by the vendor's PP
  Ordered Qty = Vendor PP × Vendor MG   — what the kitchen actually prepares (kg)

  The vendor plan exists because the kitchen cooks a little more per head than
  the client is billed for, and therefore serves a smaller "effective" MG for
  the same total weight. Every tunable below moves one of two dials:
    • how much extra goes into each portion   (the *bump* family)
    • how far the vendor headcount is trimmed (the *adjust_vendor_mg* family)


═══ WHERE THE NUMBERS COME FROM ═══

  These are operational constants fitted to each site's observed wastage, not
  model outputs. They were derived from each client's historical dataset
  (the same .xlsx the model trains on) and are reviewed when a site's volume
  shifts. Raising a bump or lifting a floor means more food cooked and more
  wastage; lowering it risks running out. Change one dial at a time and
  compare against that client's wastage sheet for the following week.
"""
from abc import ABC, abstractmethod
from ml_core import norm

# ═══════════════════════════════════════════════════════════════════════
# Base contract — also the default (Tekion-shaped) parameter set
# ═══════════════════════════════════════════════════════════════════════

class BaseLogic(ABC):

    # ── Schema: what the model trains on and what the UI shows ──────────

    @property
    @abstractmethod
    def encoder_columns(self):
        """Dataset columns that become model features. One LabelEncoder and one
        Embedding layer per entry, so changing this list changes the model shape
        and REQUIRES retraining (scripts/train.py --force)."""

    @property
    @abstractmethod
    def fixed_categories(self):
        """The menu-item input boxes the UI renders, in order. Display spelling —
        canonicalize_category() maps these to the model's internal names."""

    @property
    @abstractmethod
    def star_categories(self):
        """Premium categories (canonical lowercase). They carry the menu: vendor
        MG is averaged per group with star split out from the rest, and the
        aggressive plan bumps only these (plus non-veg). Moving a category in or
        out of this set shifts vendor MG for the whole day, not just that row."""

    # ── Feature switches ────────────────────────────────────────────────

    # True  → user chooses veg/non-veg day with a toggle (Tekion).
    # False → the non-veg section is always shown, sharing the client MG.
    @property
    def has_nonveg_toggle(self): return True

    # How many non-veg input rows to render. Only Stripe uses 2.
    @property
    def nonveg_item_count(self): return 1

    @property
    def has_vendor_plan(self): return True
    @property
    def has_aggressive_plan(self): return True
    @property
    def has_special_day(self): return True

    # False = multiplier-only client with no ML artifacts (Toasttab). Must match
    # has_embeddings in client_database.py — app.py errors out if they disagree.
    @property
    def has_embeddings(self): return True

    # ── TUNING: portion sizes ───────────────────────────────────────────

    # kg/person. Salad is a fixed serving, never predicted — a standard 60 g
    # side. Model predictions for salad were noisy because portioning is by
    # hand, so this bypasses the model entirely.
    @property
    def salad_per_pax(self): return 0.06

    # Headcount pre-filled in the MG boxes. Set to the client's typical daily
    # footfall so the operator usually only tweaks it. Cosmetic — it never
    # enters a formula, it is only the starting value in the UI.
    @property
    def default_mg(self): return 300

    # ── TUNING: vendor bumps (extra kg per head above the client PP) ─────

    # kg/person added to every dish's Client PP to get Vendor PP. 10 g/head
    # covers serving spillage and the last-in-queue margin.
    # Raise → more cooked, more wastage. Lower → risk of shortfall.
    @property
    def default_bump(self): return 0.01

    # kg/person for non-veg biryani on a non-veg day (replaces default_bump).
    # 3.5× the normal bump because biryani is the day's hero dish: uptake runs
    # well above forecast and a shortfall is the most visible failure.
    @property
    def biryani_bump(self): return 0.035

    # Safety floor, as a fraction of Client MG. The combined vendor MG
    # (veg + non-veg) may not fall below 82.5% of what the client is paying
    # for, whatever the averages say — this catches a menu of unusually heavy
    # dishes dragging the implied headcount down. 0.0 disables the floor
    # (used by the 3-group and day-based clients, whose formulas trim less).
    @property
    def vendor_floor_ratio(self): return 0.825

    # Which formula planner.vendor_plan() dispatches to:
    #   "tekion_2group"    veg MG and non-veg MG tracked separately
    #   "3group"           one blended MG across non-veg / star / rest
    #   "day_based"        MG derived from the weekday reduction table
    #   "toasttab_formula" no plan; MG arithmetic only
    #   None               no vendor plan
    @property
    def vendor_mg_method(self): return "tekion_2group"

    # True → veg and non-veg headcounts are split and shown as two chips
    # (Tekion bills them separately). False → one headcount for everyone.
    @property
    def has_separate_nonveg_mg(self): return True

    # True → on a non-veg day the veg dishes are cooked for the veg eaters only: shared MG − non-veg MG,
    # the headcount the client's data logs on veg rows (Tekion). False → veg dishes are for everyone and
    # the non-veg eaters are a subset (Clario logs the shared MG on veg rows).
    split_veg_mg = False

    # Optional {canonical category: kg/person}. When set, the CLIENT plan
    # ignores model predictions and bills these contracted portions instead.
    # The vendor plan still uses the model — only billing is fixed.
    @property
    def fixed_pp_map(self): return None

    # ── Canonical spelling maps ─────────────────────────────────────────
    # Datasets are hand-maintained, so the same category arrives spelled many
    # ways. These collapse the variants to the one token the encoders were
    # fitted on. A missing alias silently becomes an unseen value at predict
    # time and falls into the encoder's "other" bucket — add aliases freely.

    @property
    def category_map(self): return {}
    # Dish spellings that are the same dish → one name, so its history is not split in two.
    @property
    def dish_map(self): return {}
    # Dish → (category, sub-category) where some rows logged it under the wrong one.
    @property
    def dish_category_map(self): return {}
    # True: the model's meal_day input is veg / non-veg biryani / non-veg gravy / non-veg dry, worked
    # out from the day's menu (ml_core.day_kind) in training, test cases and the app, instead of the
    # logged column. In the app it is exactly the non-veg category picked.
    meal_day_from_menu = False
    @property
    def day_type_map(self): return {"regular":"regular","previous day of holiday":"previous day of holiday","next day of holiday":"next day of holiday","holiday":"holiday"}
    @property
    def holiday_type_map(self): return {"n/a":"not applicable","na":"not applicable","not applicable":"not applicable","non-important holiday":"non-important holiday","important holiday":"important holiday","compulsory holiday":"compulsory holiday"}
    @property
    def meal_day_map(self): return {"veg":"veg","nonveg":"nonveg","non-veg":"nonveg","non veg":"nonveg"}

    def canonicalize_category(self,s): n=norm(s); return self.category_map.get(n,n)
    def canonicalize_dish(self,s):   # twice: a merge may point at a spelling that is itself merged
        m = self.dish_map; n = norm(s); n = m.get(n, n); return m.get(n, n)
    def canonicalize_day_type(self,s): n=norm(s); return self.day_type_map.get(n,n)
    def canonicalize_holiday_type(self,s): n=norm(s); return self.holiday_type_map.get(n,n)
    def canonicalize_meal_day(self,s): n=norm(s); return self.meal_day_map.get(n,n)

    # ── TUNING: vendor MG tier adjustment ───────────────────────────────
    # Trim the raw averaged vendor MG down a tier. Small kitchens are trimmed
    # by a PERCENTAGE (their absolute numbers are small, so a flat cut would
    # gut them); larger kitchens by a FLAT headcount (the percentage would be
    # a bigger trim than the wastage justifies). The thresholds are each
    # client's own volume bands — see the per-client overrides below.
    # Default: no adjustment, for clients with no tiering rule.

    def adjust_vendor_mg(self, mg): return mg
    def adjust_nonveg_vendor_mg(self, mg): return mg

    # ── TUNING: aggressive plan bump ────────────────────────────────────

    def aggressive_bump(self, w):
        """
        Add a sliding safety margin to one Ordered Qty (kg) for a star/non-veg
        dish. `sp` is a flat 10% "spare" of the row, of which we actually add
        back a fraction `f` that SHRINKS as the dish gets bigger:

            spare ≤ 2 kg   → +100% of it  (tiny dishes: 10% is noise, take it all)
            ≤ 4 kg         → +35%
            ≤ 6 kg         → +25%
            ≤ 8 kg         → +15%
            > 8 kg         → +10%         (big dishes: 10% is already a lot of food)

        Net effect ranges from +10% on a small dish down to about +1% on a
        large one. Raising any `f` means more cooked for the popular dishes.
        """
        sp=0.10*w
        if sp<=2:f=1.0
        elif sp<=4:f=0.35
        elif sp<=6:f=0.25
        elif sp<=8:f=0.15
        else:f=0.10
        return round(w+f*sp,1)

    # ── TUNING: special-day MG reduction matrix ─────────────────────────
    # Percentage of the client MG to REMOVE when a day sits next to a holiday
    # — people take the bridge day off, so fewer eat. Keyed by
    # (day_type, holiday_type, weekday); values are whole percents.
    #
    # Read a row as: "on this kind of day, attendance drops by N%".
    # Mondays and Fridays drop hardest (long weekends); midweek drops least.
    # A holiday itself cuts most (8–13%); the days either side cut 6–11%.
    # Any combination not listed falls back to DEFAULT_REDUCTION_PCT below.
    # Derived from attendance logs; re-fit when a site's holiday calendar changes.

    DEFAULT_REDUCTION_PCT = 10

    _REDUCTION = {
        ("holiday","important holiday","monday"):12,("holiday","important holiday","tuesday"):10,("holiday","important holiday","wednesday"):10,("holiday","important holiday","thursday"):10,("holiday","important holiday","friday"):12,
        ("holiday","non-important holiday","monday"):13,("holiday","non-important holiday","tuesday"):10,("holiday","non-important holiday","wednesday"):10,("holiday","non-important holiday","thursday"):9,("holiday","non-important holiday","friday"):8,
        ("next day of holiday","compulsory holiday","monday"):10,("next day of holiday","compulsory holiday","tuesday"):8,("next day of holiday","compulsory holiday","wednesday"):9,("next day of holiday","compulsory holiday","thursday"):10,("next day of holiday","compulsory holiday","friday"):11,
        ("next day of holiday","important holiday","monday"):9,("next day of holiday","important holiday","tuesday"):8,("next day of holiday","important holiday","wednesday"):7,("next day of holiday","important holiday","thursday"):8,("next day of holiday","important holiday","friday"):9,
        ("next day of holiday","non-important holiday","monday"):9,("next day of holiday","non-important holiday","tuesday"):9,("next day of holiday","non-important holiday","wednesday"):8,("next day of holiday","non-important holiday","thursday"):8,("next day of holiday","non-important holiday","friday"):9,
        ("previous day of holiday","compulsory holiday","monday"):10,("previous day of holiday","compulsory holiday","tuesday"):9,("previous day of holiday","compulsory holiday","wednesday"):9,("previous day of holiday","compulsory holiday","thursday"):8,("previous day of holiday","compulsory holiday","friday"):10,
        ("previous day of holiday","important holiday","monday"):10,("previous day of holiday","important holiday","tuesday"):6,("previous day of holiday","important holiday","wednesday"):6,("previous day of holiday","important holiday","thursday"):7,("previous day of holiday","important holiday","friday"):9,
        ("previous day of holiday","non-important holiday","monday"):9,("previous day of holiday","non-important holiday","tuesday"):8,("previous day of holiday","non-important holiday","wednesday"):11,("previous day of holiday","non-important holiday","thursday"):10,("previous day of holiday","non-important holiday","friday"):10,
    }

    def get_reduction_pct(self,dt,ht,wd):
        """Look up the attendance drop % for (day_type, holiday_type, weekday)."""
        return self._REDUCTION.get((dt.strip().lower(),ht.strip().lower(),wd.strip().lower()),
                                   self.DEFAULT_REDUCTION_PCT)


# ═══════════════════════════════════════════════════════════════════════
# TEKION — 7-feature model, 2-group vendor MG, separate non-veg track
# Volume band: roughly 150–900 MG, median ~300.
# ═══════════════════════════════════════════════════════════════════════
class TekionLogic(BaseLogic):
    # Headcount bands (mg_band setting): since 2025 the veg counter on non-veg days is ~200 heads;
    # the other groups sit at 350–600 (non-veg until 2024), 600–900 and above 900.
    mg_bands = (300, 600, 900)
    # 26 Nov (owner's data): veg dishes on non-veg days are cooked and logged for the whole headcount (veg + non-veg),
    # as Clario. The weighed leftovers agree (3.7% of cooked vs 4.2% on veg days). Before: veg eaters only (True).
    split_veg_mg = False
    # 30 Nov (owner): the kind of day (veg / non veg biryani / non veg curry) comes from the menu, as Clario: in training
    # from each day's categories, in the app from the non-veg dropdown. Before, the logged veg / nonveg left biryani days to
    # the weekday (biryani was a Friday on 45 of 46 days), which breaks if biryani moves.
    meal_day_from_menu = True
    # Same dish, different spellings → one name (2026-11-25, as Clario's A4): pairs ≥ 88% alike in one category,
    # the most frequent spelling kept; similar names that are different dishes stay apart (paneer butter vs
    # mutter masala, malai vs lauki kofta, awadhi vs nawabi biryani). Rebuilt 26 Nov for the owner's new file: 1,381 → 1,268 names.
    @property
    def dish_map(self):
        return {
            'ajwain chapati,': 'ajwain chapati',
            'alasande kaalu sambar': 'alasande kalu sambar',
            'alasandi sambar': 'alasande sambar',
            'aloo hara pyaza': 'aloo hara pyaz',
            'aloo mattar curry': 'aloo matar curry',
            'amritasri choley masala': 'amritsari choley masala',
            'amritsari rajama masala': 'amritsari rajma masala',
            'amritsari rajama raseela': 'amritsari rajma raseela',
            'andhra chicken curry': 'andra chicken curry',
            'avial (dry)': 'avial dry',
            'baby corn manchurian': 'babycorn manchruian',
            'bhindi do pyaza': 'bhindi dopyaza',
            'bottle gourd sambar': 'bottlegourd sambar',
            'bottle guard sambar': 'bottlegourd sambar',
            'bottleguard sambar': 'bottlegourd sambar',
            'brown rice veg tawa pulao': 'brown rice tawa pulao',
            'chana dal fry': 'channa dal fry',
            'chicken kolhapuri': 'chicken kholapuri',
            'chicken korma': 'chicken kurma',
            'chicken patiyala': 'chicken patiala',
            'chilli garlic veg fried rice': 'chilli garlic fried rice',
            'chole masala': 'choley masala',
            'coriander rasam,': 'coriander rasam',
            'dal afgani': 'dal afghani',
            'dal bukhara': 'dal bukara',
            'dal kholapuri': 'dal kolhapuri',
            'dal kolapuri': 'dal kolhapuri',
            'dal kolhauri': 'dal kolhapuri',
            'dal makhni,': 'dal makhani',
            'dal palak (jain)': 'dal palak(jain)',
            'dal panchmel,': 'dal panchamel',
            'dal panjabi': 'dal punjabi',
            'dal tadka,': 'dal tadka',
            'dalcha': 'dal cha',
            'dhaba style mix veg': 'dhaba style mix veg dry',
            'drumstick and veg sambar': 'drumstick veg sambar',
            'garlic rasam,': 'garlic rasam',
            'guajarati dal': 'gujarati dal',
            'gujarathi dal (jain)': 'gujarathi dal(jain)',
            'gujarathi kadhi pakora': 'gujarati kadhi pakora',
            'gujarathi khichdi': 'gujarati khichdi',
            'heerekai sambar': 'heerekayi sambar',
            'heereykayi sambar': 'heerekayi sambar',
            'hurali kalu sambar': 'urli kalu sambar',
            'jaipuri aloo pyaaz': 'jaipuri aloo pyaz',
            'jeera chapati,': 'jeera chapati',
            'jeera rasam,': 'jeera rasam',
            'kaali mirch chicken masala': 'kali mirch chicken masala',
            'kaalu sambar': 'kalu sambar',
            'kadhi pakora': 'kadhi pakoda',
            'kadmba samabr': 'kadamba sambar',
            'kadmba sambar': 'kadamba sambar',
            'kashmari pulao': 'kashmiri pulao',
            'khata meetha kaddu': 'khatta meetha kaddu',
            'lahsooni dal': 'lasooni dal',
            'langar wali dal': 'langarwali dal',
            'lobiya masala': 'lobia masala',
            'majjige hulli': 'majjige huli',
            'malka masur dal': 'malka masoor dal',
            'mangalore soppo sambar': 'mangalore soppu sambar',
            'mango chitrana': 'mango chitranna',
            'masala khichidi': 'masala khichdi',
            'masur dal tadka (jain)': 'massor dal tadka (jain)',
            'matar dal masala (jain)': 'matar dal masala(jain)',
            'meloni subzi dry': 'meloni subz dry',
            'mix veg khicdi': 'mix veg khichdi',
            'mixed veg sambar': 'mix veg sambar',
            'monng dal fry': 'moong dal fry',
            'moolangi sambar': 'mullangi sambar',
            'mooli sambar': 'mullangi sambar',
            'moong daal khichdi': 'moong dal khichdi',
            'moong dal tadaka': 'moong dal tadka',
            'mulangi sambar': 'mullangi sambar',
            'murgh makhani': 'murgh makhni',
            'mutter paneer': 'mutter panner',
            'pachmela dal': 'panchmel dal',
            'palak kichidi': 'palak khichdi',
            'paneer dopyaza': 'paneer do pyaza',
            'paneer kadhai': 'paneer kadai',
            'paneer lazawab': 'paneer lajawab',
            'panjabi choley masala': 'punjabi chole masala',
            'panner butter masala': 'paneer butter masala',
            'paruppu rasam': 'parappu rasam',
            'pauppu rasam': 'parappu rasam',
            'pepper rasam,': 'pepper rasam',
            'phulka,': 'phulka',
            'pudina rasam,': 'pudina rasam',
            'pumpkin eriserry': 'pumpkin erissery',
            'punjabi choley masala': 'punjabi chole masala',
            'punjabi rajama masala': 'punjabi rajma masala',
            'rajama masala': 'rajma masala',
            'rajma raseela': 'rajmah raseela',
            'ridgegourd sambar': 'ridgeguard sambar',
            'ridgegourd sambar,': 'ridgeguard sambar',
            'sabz diwani handi': 'subz diwani hundi',
            'sabz shabnam curry': 'subz shabnam curry',
            'schezwan veg fried rice': 'schezwan fried rice',
            'seasame chapati': 'sesame chapati',
            'soppu sambar,': 'soppu sambar',
            'sorekaye sambar': 'sorekayi sambar',
            'subz banjara': 'sabz banjara',
            'tamrind rasam': 'tamarind rasam',
            'thakkali rasam': 'takkali rasam',
            'tomato bhath': 'tomato bath',
            'tomato dal': 'tomoto dal',
            'tomato galic rasam': 'tomato garlic rasam',
            'veg ball munchurian': 'veg ball manchurian',
            'veg black beans hot garlic sauce': 'veg black been hot garlic sauce',
            'veg dumplings with hot garlic sauce': 'veg dumplings in hot garlic sauce',
            'veg kholapuri': 'veg kolhapuri',
            'veg navarathna kurma': 'veg navratana kurma',
            'veg schezwan fried rice': 'schezwan fried rice',
            'vendakkai more kuzhambu': 'vendakkai mor kuzhambu',
            # Same words in another order = the same dish (owner, 30 Nov: "ghee jeera rice / jeera ghee rice its same").
            'dal butter fry': 'butter dal fry',
            'butter fry dal': 'butter dal fry',
            'mango masoor dal ,': 'masoor mango dal',
            'methi dal': 'dal methi',
            'nawabi dal': 'dal nawabi',
            'palak dal': 'dal palak',
            'triveni dal': 'dal triveni',
            'paneer achari biryani': 'achari paneer biryani',
            'corn & paneer biryani': 'paneer & corn biryani',
            'veg hyd biryani': 'hyd veg biryani',
            'veg nawabi biryani': 'nawabi veg biryani',
            'moong dal matar khichdi': 'matar moong dal khichdi',
            'bhuna chicken masala': 'chicken bhuna masala',
            'chicken butter masala': 'butter chicken masala',
            'chicken mughlai': 'mughlai chicken',
            'dum methi murgh': 'methi dum murgh',
            'murgh mughlai': 'mughlai murgh',
            'jeera pepper rasam': 'pepper jeera rasam',
            'banarasi dum aloo': 'banarasi aloo dum',
            'corn methi malai': 'methi malai corn',
            'mushroom matar curry': 'matar mushroom curry',
            'shabnam mushroom curry': 'mushroom shabnam curry',
            'veg paneer kurma': 'paneer veg kurma',
            'bihari fried aloo bhujia': 'fried bihari aloo bhujia',
            'masaledar jeera aloo': 'masaledar aloo jeera',
        }
    @property
    def encoder_columns(self): return ["weekday","menu_items","sub_category","category","day_type","holiday_type","meal_day"]
    @property
    def fixed_categories(self): return ["Flavour Rice","Indian Bread","White Rice","Veg Dry","Veg Curry","Dal","Sambar","Rasam","Salad"]
    @property
    def star_categories(self): return {"flavoured rice","veg curry"}
    @property
    def category_map(self): return {"indian bread":"indian bread","indian breads":"indian bread","veg dry":"veg dry","veg curry":"veg curry","gravy veg":"veg curry","flavour rice":"flavoured rice","flavoured rice":"flavoured rice","white rice":"white rice","steamed rice":"white rice","dal":"dal","sambar":"sambar","rasam":"rasam","salad":"salad","non veg biryani":"non veg biryani","non veg curry":"non veg curry"}

    # Veg tiers: below 350 heads trim 6%; mid-size trim a flat 10 heads;
    # above 700 trim 20 — large kitchens absorb a bigger flat cut.
    def adjust_vendor_mg(self,mg):
        if mg<350: return mg*0.94
        elif 350<=mg<=700: return mg-10
        else: return mg-20

    # Non-veg is trimmed more gently (3% / 15 heads): non-veg uptake is
    # steadier than veg, and running out of the day's meat dish is costly.
    def adjust_nonveg_vendor_mg(self,mg):
        if mg<400: return mg*0.97
        else: return mg-15

# ═══════════════════════════════════════════════════════════════════════
# CLARIO — 5-feature model (no day_type/holiday_type in its dataset),
# 2-group vendor MG, client plan only.
# Volume band: 40–240 MG, median ~130 — the smallest site.
# ═══════════════════════════════════════════════════════════════════════
class ClarioLogic(BaseLogic):
    meal_day_from_menu = True   # tested 2026-11-12: 4 values beat 3 and the logged veg/nonveg
    @property
    def encoder_columns(self): return ["weekday","menu_items","sub_category","category","meal_day"]
    @property
    def fixed_categories(self): return ["Flavoured Rice","Indian Bread","White Rice","Healthy Rice","Veg Dry","Veg Gravy","Dal","Sambar/Rasam"]
    @property
    def star_categories(self): return {"flavoured rice","veg gravy"}
    @property
    def category_map(self):
        return {
            "indian bread":"indian bread",
            "indian breads":"indian bread",
            "veg dry":"veg dry",
            "veg curry":"veg gravy",
            "gravy veg":"veg gravy",
            "veg gravy":"veg gravy",
            "healty rice":"healthy rice",   # typo alias
            "healthy rice":"healthy rice",  # correct form
            "flavour rice":"flavoured rice",
            "flavoured rice":"flavoured rice",
            "white rice":"white rice",
            "steamed rice":"white rice",
            "dal":"dal",
            "sambar":"sambar/rasam",
            "sambar/rasam":"sambar/rasam",
            "rasam":"sambar/rasam",
        }
    @property
    def dish_map(self):
        # Confirmed by the kitchen 2026-11-11 as the same dish; mapped to the correct spelling.
        # (paneer butter masala and paneer mutter masala are different dishes: not merged.)
        return {
            "alesunde kalu sambar":"alasande kalu sambar",
            "allesunde kalu sambar":"alasande kalu sambar",
            "awaidi veg biryani":"awadhi veg biryani",
            "nawadi veg biryani":"awadhi veg biryani",
            "baalekayi baji":"balekayi bajji",
            "babycorn capcicum tawa fry":"babycorn capsicum tawa fry",
            "babycorn capsicum tawa dry":"babycorn capsicum tawa fry",
            "blackgrape curd rice":"black grape curd rice",
            "boonda soup":"bonda soup",
            "drumstic sambar":"drumstick sambar",
            "greenmoong ridgegourd masala":"green moong ridgegourd masala",
            "gujarathi kadi":"gujarati kadi",
            "mcucumber sambar":"m cucumber sambar",
            "majjigehuli":"majjige huli",
            "mashroom kadai":"mushroom kadai",
            "pundina veg pulao":"pudina veg pulao",
            "toordal fry":"toor dal fry",
            "toordal tadka":"toor dal tadka",
        }
    @property
    def dish_category_map(self):
        # Kitchen-confirmed 2026-11-11 (each was logged under two categories).
        return {
            "gujarati kadi":        ("dal", "north dal"),
            "alasande kalu sambar": ("sambar/rasam", "traditional sambar"),
            "bonda soup":           ("veg dry", "south veg dry"),
        }

    @property
    def has_special_day(self): return False   # no day_type data to drive it
    @property
    def vendor_mg_method(self): return "tekion_2group"
    @property
    def default_mg(self): return 130          # site median

    # Same shape as Tekion, thresholds scaled to Clario's much smaller band:
    # under 80 heads trim 6%, mid trim 5 heads, above 160 trim 8.
    def adjust_vendor_mg(self, mg):
        if mg < 80:          return mg * 0.94
        elif 80 <= mg <= 160: return mg - 5
        else:                 return mg - 8

    def adjust_nonveg_vendor_mg(self, mg):
        if mg < 80: return mg * 0.97
        else:       return mg - 5

# ═══════════════════════════════════════════════════════════════════════
# ODESSIA — 5-feature model, 3-group vendor MG, contracted PP billing
# Volume band: roughly 80–500 MG.
# ═══════════════════════════════════════════════════════════════════════
class OdessiaLogic(BaseLogic):
    # Headcount bands (mg_band setting) = this client's vendor-MG tiers below (120 / 230 / 400).
    mg_bands = (120, 230, 400)
    # Same dish, different spellings → one name (2026-11-25, as Clario's A4 / Tekion): pairs ≥ 86% alike in one
    # category reviewed by hand, the most frequent spelling kept; similar names that are different dishes stay
    # apart (dal maharani vs makhani, malai vs lauki kofta, X vs X dry). Rebuilt 26 Nov for the owner's cleaned file.
    @property
    def dish_map(self):
        return {
            'achari lauki dry': 'achari louki dry',
            'ajwain chaptahi': 'ajwain chapati',
            'aloo karela dry': 'aloo karela fry',
            'amrithsari chole masala': 'amristari chole masala',
            'amrithsari paneer capsicum bhurji': 'amrithsari paneer capsicum burji',
            'andhara chilly chicken gravy': 'andhra chilly chicken(gravy)',
            'andhra chilli chicken': 'andhra chilly chicken',
            'andhra egg masala': 'andra egg masala',
            'andhra pappu': 'andra pappu',
            'andhra style chilly chicken': 'andhra chilly chicken',
            'andhra style rasam': 'andra style rasam',
            'andra chilli chicken gravy': 'andhra chilly chicken(gravy)',
            'andra rasam': 'andhra rasam',
            'baby corn pepper fry': 'babycorn pepper dry',
            'babycorn chilli': 'babycorn chilly',
            'banana pepper fry': 'raw banana pepper fry',
            'beetroot chana palya': 'beetroot chana poriyal',
            'beetroot channadal palya': 'beetroot chana poriyal',
            'beetroot channadal poriyal': 'beetroot chana poriyal',
            'bhindi kurkure': 'bhindi kukure',
            'bihari aloo bujjiya': 'bihari aloo bujiya',
            'bisibelebath': 'bisi bele bath',
            'bread pualo': 'bread pulao',
            'brunt garlic rice': 'burnt garlic rice',
            'burnt garlice noodles': 'burnt garlic noodles',
            'butter chapatti': 'butter chapati',
            'cabbage mutter dry': 'cabbage mutter',
            'carrot chapatti': 'carrot chapati',
            'carrot chapthi': 'carrot chapati',
            'chana dal fry': 'channa dal fry',
            'chetnadu veg biryanii': 'chettinadu veg biryani',
            'chicken do payaza': 'chicken do pyaza',
            'chicken korma': 'chicken kurma',
            'chicken tikka masala gravy': 'chicken tikka masala',
            'chilli chicken': 'chilly chicken',
            'chilli chicken dry': 'chilly chicken dry',
            'chilly chicken(gravy)': 'chilli chicken gravy',
            'cholay masala': 'chole masala',
            'chow chow kai sambar': 'chow chow sambar',
            'cococnut rasam': 'coconut rasam',
            'coriender rasam': 'coriander rasam',
            'corn & capsicum pulao': 'corn capsicum pulao',
            'corriander rasam': 'coriander rasam',
            'dal kholapuri': 'dal kolapuri',
            'dal kolhapuri': 'dal kolapuri',
            'dal makhni': 'dal makhani',
            'dal panchamel': 'dal panchmel',
            'dal pancharangai': 'dal panchrangi',
            'darshini veg pulao': 'darshini pulao',
            'dhaba style chicken curry': 'dhaba chicken curry',
            'dhabha style dal': 'dhaba style dal',
            'dhaniya chapati': 'dhania chapati',
            'drum stick sambar': 'drumstick sambar',
            'drumstick mix veg sambar': 'drumstick mix sambar',
            'dum aloo banarasi': 'dum aloo banarsi',
            'dum ka murgh': 'dum ka murg',
            'enga manga battani sunda': 'tenga menga batani sundal',
            'ghugni masala': 'gugni masala',
            'gingar rasam': 'ginger rasam',
            'gobhi manchurian': 'gobi manchurian',
            'gujrati dal': 'gujarathi dal',
            'gunter chicken curry': 'guntur chicken curry',
            'harabara kabab': 'hara bhara kabab',
            'home style chicken curry': 'homestyle chicken curry',
            'hyderabad veg biryani': 'hyd veg biryani',
            'hyderabadi chicken biryani': 'hyd chicken biryani',
            'hyderabadi veg biryani': 'hyd veg biryani',
            'hyderabadi veg dum biryani': 'hyd veg dum biryani',
            'kadambar sambar': 'kadamba sambar',
            'kaikiari kurma': 'kaikari kurma',
            'karela fry.': 'karela fry',
            'karela kurkure': 'karela kurkuri',
            'kerela rasam': 'kerala rasam',
            'kerla parata': 'kerala paratha',
            'kurkure bhindi': 'kurkuri bhindi',
            'laccha paratha': 'lachha paratha',
            'lacha parata': 'lachha paratha',
            'lachha paratha (wheat)': 'lachha paratha(wheat)',
            'laknovi veg biryani': 'lucknowi veg biryani',
            'lasooni channa dal': 'lasooni chana dal',
            'lasooni monng': 'lasooni moong',
            'lassoni chana dal': 'lasooni chana dal',
            'lemon coriander chicken curry': 'lemon coriender chicken curry',
            'lobiya masala': 'lobia masala',
            'lucknovi veg biryani': 'lucknowi veg biryani',
            'madaras chicken curry': 'madras chicken curry',
            'madras rasm': 'madras rasam',
            'madur vada': 'maddur vada',
            'mangalore cucumber sambar': 'manglore cucumber sambar',
            'manglore rasam': 'mangalore rasam',
            'masoor dal fry': 'masur dal fry',
            'masoor pulao': 'masur pulao',
            'medrass rasam': 'madras rasam',
            'methi chapthi': 'methi chapati',
            'methi malai mutter curry': 'methi malai mutter gravy',
            'mix veg korma': 'mix veg kurma',
            'mix veg porial': 'mix veg poriyal',
            'mongo chitranna': 'mango chitranna',
            'mooli sambar': 'moolangi sambar',
            'mulangi sambar': 'moolangi sambar',
            'mulilangi sambar': 'moolangi sambar',
            'natti style chicken biryani': 'nati style chicken biryani',
            'navarathan pulao': 'navrathan pulao',
            'navarathna korma': 'navratna korma',
            'navarathna kurma': 'navratna korma',
            'navratan korma': 'navratna korma',
            'navratan pulao': 'navrathan pulao',
            'navrathan korma': 'navratna korma',
            'nizaami chicken biryani': 'nizami chicken biryani',
            'palak chapthi': 'palak chapati',
            'palakh chana curry': 'palak chana curry',
            'parappu rasam': 'parapu rasam',
            'parppu rasam': 'parapu rasam',
            'paruppu rasam': 'parapu rasam',
            'parupu rasam': 'parapu rasam',
            'patta gobi matar ki sabji': 'patta gobi matar ki subji',
            'pepper chicken(gravy)': 'pepper chicken gravy',
            'pepper rasm': 'pepper rasam',
            'phind di chole': 'pindi chole',
            'plain chapatti': 'plain chapati',
            'pudine chapati': 'pudina chapati',
            'puliyogare': 'puliogare',
            'puliyogre': 'puliogare',
            'pulka': 'phulka',
            'punjabi lobiya masala': 'punjabi lobi masala',
            'sappu sambar': 'soppu sambar',
            'schezwan veg fried rice': 'schezwan fried rice',
            'seaseme chapati': 'sesame chapati',
            'shaahi jeera pulao': 'shahi jeera pulao',
            'sorakkai sambar': 'sorakai sambar',
            'soya keema mutter dry': 'soya keema mutter',
            'staem rice': 'steamed rice',
            'steam rice': 'steamed rice',
            'suba shubnam curry': 'subz shabnam curry',
            'suppu sambar': 'soppu sambar',
            'tadka masoor dal': 'tadkwali masoor dal',
            'tamrind rasam': 'tamarind rasam',
            'tawa murgh': 'tawa murg',
            'tawa parata': 'tawa paratha',
            'thalaserry ghee rice': 'thalessery ghee rice',
            'thallaserry ghee rice': 'thalessery ghee rice',
            'thallsery ghee rice': 'thalessery ghee rice',
            'tindly sambar': 'tendly sambar',
            'tomoto bath': 'tomato bath',
            'toor daal fry': 'toor dal fry',
            'toordal tadka': 'toor dal tadka',
            'traingle chapati': 'triangle chapati',
            'triangle parata': 'triangle paratha',
            'triangle partha': 'triangle paratha',
            'trianle chapati': 'triangle chapati',
            'tulsi rasam': 'tulasi rasam',
            'vangi bhath': 'vangi bath',
            'veg hyd biryani': 'veg hyderabadi biryani',
            'veg korma': 'veg kurma',
            'veg manchurian(gravy': 'veg manchurian(gravy)',
            'veg masala kushka': 'masala kushka',
            'veg munchurian': 'veg manchurian',
            'veg shahi biryani': 'shahi biryani',
            'vendhayam rice': 'venthayam rice',
            'yam pepper dry': 'yam pepper fry',
            # Same words in another order = the same dish (owner, 30 Nov: "ghee jeera rice / jeera ghee rice its same").
            'andra pappu dal': 'andra dal pappu',
            'dal butter fry': 'butter dal fry',
            'dal palak': 'palak dal',
            'panchmel dal': 'dal panchmel',
            'punjabi dal': 'dal punjabi',
            'dal sultani': 'sultani dal',
            'triveni dal': 'dal triveni',
            'soppu moong palya': 'moong soppu palya',
            'jeera ghee rice': 'ghee jeera rice',
            'donne chicken biryani': 'chicken donne biryani',
            'egg bhuna masala': 'bhuna egg masala',
            'chicken butter masala': 'butter chicken masala',
            'ghee roast chicken': 'chicken ghee roast',
            'kadai chicken tikka': 'chicken kadai tikka',
            'malabar roast chicken': 'malabar chicken roast',
            'mughlai egg curry': 'egg mughlai curry',
            'pepper garlic rasam': 'garlic pepper rasam',
            'dum aloo kashmiri': 'kashmiri dum aloo',
            'kashmiri aloo dum': 'kashmiri dum aloo',
            'corn palak mutter curry': 'corn mutter palak curry',
            'subz diwani handi': 'diwani subz handi',
            'paneer kadai': 'kadai paneer',
            'methi mutter malai': 'methi malai mutter',
            'aloo karela fry': 'karela aloo fry',
            'veg manchurian ball': 'veg ball manchurian',
            'mushroom capsicum dry': 'capsicum mushroom dry',
        }
    # Clario's features (26 Nov search): kind of day from the menu, no day / holiday type. Biryani falls on
    # Tue, Wed or Thu, so the weekday doesn't carry it.
    meal_day_from_menu = True
    # Non-veg box on every day (owner, 26 Nov): non-veg is served on 96% of days; leave it empty on a veg day.
    @property
    def custom_nonveg_mode(self): return "Required"
    @property
    def encoder_columns(self): return ["weekday","menu_items","sub_category","category","meal_day"]
    @property
    def fixed_categories(self): return ["Dal","Sambar","Flavour Rice","Indian Bread","Rasam","Veg Dry","Veg Curry","White Rice"]
    @property
    def star_categories(self): return {"flavoured rice","veg curry"}
    @property
    def category_map(self): return {"indian breads":"indian bread","indian bread":"indian bread","veg dry":"veg dry","veg gravy":"veg curry","veg curry":"veg curry","flavoured rice":"flavoured rice","flavour rice":"flavoured rice","white rice":"white rice","steamed rice":"white rice","dal":"dal","sambar":"sambar","rasam":"rasam"}
    @property
    def vendor_mg_method(self): return "3group"
    @property
    def has_separate_nonveg_mg(self): return False   # one headcount for everyone
    @property
    def has_nonveg_toggle(self): return False        # non-veg section always shown
    @property
    def vendor_floor_ratio(self): return 0.0         # 3-group already trims lightly

    # Contracted per-pax portions (kg/person) — the client is billed on these
    # regardless of what the model predicts. Unlisted categories fall back to
    # 0.10 kg in planner.fixed_pp_client_plan().
    @property
    def fixed_pp_map(self):
        # 26 Nov: the data's names (dal and sambar were "dal/sambar", non veg curry was "non veg gravy"); same values.
        # Biryani stays 220 g (owner) although the kitchen plans 122 g since Jul 2026.
        return {"dal":0.066,"sambar":0.066,"flavoured rice":0.102,"indian bread":0.05,"rasam":0.033,"veg dry":0.075,"veg curry":0.102,"white rice":0.088,"non veg curry":0.122,"non veg biryani":0.22,"non veg dry":0.099}

    # Four tiers rather than three: 6% under 120 heads, then flat 5 / 10 / 15.
    def adjust_vendor_mg(self,mg):
        if mg<120: return mg*0.94
        elif 121<=mg<=230: return mg-5
        elif 231<=mg<=400: return mg-10
        else: return mg-15

# ═══════════════════════════════════════════════════════════════════════
# RIPPLING — 6-feature model, 3-group vendor MG.
# Two veg-dry counters (North / South) with DIFFERENT dishes since Aug 2025 (e.g. 15 Jul 2026: ivy gourd fry
# 83 g eaten vs chow chow poriyal 44 g); both are predicted (owner, 30 Nov; before: South copied North).
# ═══════════════════════════════════════════════════════════════════════
class RipplingLogic(BaseLogic):
    # Headcount bands (mg_band setting): client MG 125-620 (5-95%), median 330.
    mg_bands = (120, 300, 500)
    # The simple rule (30 Nov) plans by kind of day (biryani / curry / veg day): the app passes it from the menu.
    meal_day_from_menu = True
    # Same dish, different spellings → one name (30 Nov, as Odessia / Tekion): 142 pairs reviewed by hand, the most frequent
    # spelling kept; different dishes stay apart (dal maharani vs makhani, dum vs plain biryani, malai vs lauki kofta).
    # 1,244 → 1,143 names.
    @property
    def dish_map(self):
        return {
            'allesande kalu sambar': 'alsande kalu sambar',
            'aloo shimla mirchi': 'aloo shimla mirch',
            'ambur chicken biriyani': 'ambur chicken biryani',
            'amristari dal': 'amritsari dal',
            'amristari dal tadka': 'amritsari dal tadka',
            'andhra chicken chettinad': 'andhra chicken chettinadu',
            'andhra style chicken curry': 'andhra style chicken',
            'arachuvitta sambar': 'arachivitta sambar',
            'beetroot palya': 'betroot palya',
            'bhindi do pyaza': 'bhindi do pyaaza',
            'bhindi do pyazaa': 'bhindi do pyaaza',
            'bisibelebath + khara bhoondhi': 'bisibele bath + kharabhoondi',
            'cabbage and peas thoran': 'cabbage peas toran',
            'cabbage peas thoran': 'cabbage peas toran',
            'carrot & beans poriyal': 'carrot beans poriyal',
            'channa dal': 'chana dal',
            'channa dal with tadka': 'channa dal tadka',
            'chicken chettinadu': 'chicken chettinad',
            'chicken do pyaaza': 'chicken do pyaza',
            'chicken do pyazza': 'chicken do pyaza',
            'chicken pepper fry': 'chicken pepper dry',
            'coiander rasam': 'coriander rasam',
            'crispy paneer in black beans sauce': 'crispy paneer in black bean sauce',
            'dal kholapuri': 'dal kolapuri',
            'dal makhni': 'dal makhani',
            'dhaba style chicken curry': 'dhaba style chicken',
            'dhaba style dal fry': 'dhaba style dal',
            'dry gobi manchurian': 'gobi manchoorian',
            'gajar lahsuni bhujiya': 'gajar lasuni bhujiya',
            'gavar bhaji': 'gvar bhaji',
            'gobi manchurian': 'gobi manchoorian',
            'gujarthi dal': 'gujarati dal',
            'halasandae kalu palya': 'allsade kalu palya',
            'halasandi kaalu sambar': 'alsande kalu sambar',
            'halasundae kaalu sambar': 'alsande kalu sambar',
            'hot & spicy baby potato fry': 'hot & spicy baby potato',
            'hyd chicken biryani': 'hyd chicken biriyani',
            'hyderabad dum ka murgh': 'hyd dum ka murgh',
            'hyderabadi chicken biryani': 'hyd chicken biriyani',
            'hyderabadi chicken dum biriyani': 'hydrabadi dum chicken biryani',
            'hyderabadi chicken dum biryani rice': 'hydrabadi dum chicken biryani',
            'hyderabadi dum biryani': 'hyd dum biriyani',
            'hyderabadi subz dum biryani': 'hyd dum biriyani',
            'hyderabadi veg biryani': 'hyd veg biryani',
            'hyderabadi vegetable dum biryani': 'hyd dum biriyani',
            'hydrabad chicken biryani': 'hyd chicken biriyani',
            'hydrabadi chicken dum biryani': 'hydrabadi dum chicken biryani',
            'hydrabadi veg biryani': 'hyd veg biryani',
            'hydrabadi veg dum biryani': 'hyd dum biriyani',
            'jeera & dhaniya pulao': 'jeera & daniya pulao',
            'jeeraka rasam': 'jeera rasam',
            'kadala curry': 'kadla curry',
            'kadhai paneer': 'kadai paneer',
            'kadle curry': 'kadla curry',
            'kara kozhambu': 'kara kuzhambu',
            'khatta meetha kaddu': 'katta meetha kaddu',
            'koftha curry': 'kofta curry',
            'kundapura chicken curry': 'kundapura chicken gravy',
            'kundhapura chicken curry': 'kundapura chicken gravy',
            'lauk kofta curry': 'lauki koftha curry',
            'lemon & pepper rasam': 'lemon pepper rasam',
            'lucknowi veg biryani': 'luknowi veg biriyani',
            'majjigae huli': 'mujjige huli',
            'malai koftha curry': 'malai kofta curry',
            'mangalore cucumber sambar': 'manglore cucumber sambar',
            'matter paneer': 'mutter paneer',
            'methi malai mutter mushroom masala': 'methi malai mutter mushroom',
            'milloni handi masala': 'miloni handi masala',
            'mix veg biryani': 'mix veg biriyani',
            'mix veg kurma': 'mix veg korma',
            'mix vegetable sambar': 'vegetable sambar',
            'mughalai chicken biryani': 'mughlai chicken biriyani',
            'mughalai dal': 'mughlai dal',
            'murgh makhni': 'murgh makhani',
            'murgh saagwala': 'murg saagwala',
            'murungakkai rasam': 'murungkkai rasam',
            'mushroom & spinach in craem sauce': 'mushroom & spinach in cream sauce',
            'mushroom pepper dry': 'mushroom pepper fry',
            'mushrooom pepper dry': 'mushroom pepper fry',
            'mutter gobhi dry': 'mutter gobi dry',
            'navratan pulao': 'navrathan pulao',
            'panchemel dal': 'panchmel dal',
            'paneer lababdaar': 'paneer lababdar',
            'parappu rasam': 'paruppu rasam',
            'parippu dal': 'paruppu dal',
            'parippu rasam': 'paruppu rasam',
            'punjabi dhaba style chicken curry': 'dhaba style chicken',
            'raddish sambar': 'radish sambar',
            'sauteed chicken paprikash semi gravy': 'chicken paprikash semi gravy',
            'soppu kalu palya': 'soppu kaalu palya',
            'sorakkaya pappu': 'sorakaya pappu',
            'soya chunk dry': 'soya chunk fry',
            'soya chunk pulao': 'soy chunk pulao',
            'subzi panchmel': 'subz panchmel',
            'tamil nadu style spicy chicken curry': 'tamilnadu style spicy chicken curry',
            'tendli methi bhaji': 'tindli methi bhaji',
            'thalappakatti chicken biryani': 'thalapakatti chicken biryani',
            'vangi bath': 'vangibath',
            'veg burnt garlic fried rice': 'burnt garlic fried rice',
            'veg malai koftha curry': 'malai kofta curry',
            'veg schezwan fried rice': 'schezwan fried rice',
            # Same words in another order = the same dish (owner, 30 Nov: "ghee jeera rice / jeera ghee rice its same").
            'afghani dal': 'dal afghani',
            'dal lasooni': 'lasooni dal',
            'masoor malka dal': 'malka masoor dal',
            'dal methi': 'methi dal',
            'panchmel dal': 'dal panchmel',
            'donne veg biryani': 'veg donne biryani',
            'hyd veg biryani': 'veg hyd biryani',
            'donne chicken biryani': 'chicken donne biryani',
            'chicken achari': 'achari chicken',
            'chicken chettinad': 'chettinad chicken',
            'ghee chicken roast': 'chicken ghee roast',
            'gobi mutter dry': 'mutter gobi dry',
            'lemon ginger rasam': 'ginger lemon rasam',
            'beans & carrot poriyal': 'carrot beans poriyal',
            'carrot & beans thoran': 'beans carrot thoran',
            'mushroom matar gravy': 'matar mushroom gravy',
            'paneer methi malai': 'methi malai paneer',
        }
    # Non-veg box on every day (owner, 30 Nov): a non-veg dish on 372 of 380 days; leave it empty on a veg day.
    @property
    def custom_nonveg_mode(self): return "Required"
    @property
    def encoder_columns(self): return ["weekday","menu_items","sub_category","category","day_type","holiday_type"]
    # The menu's shape changes (owner, 1 Dec): 2 flavour rice in the past, 2 non-veg some days, 2 veg curry / dal on
    # some days. The "… 2" boxes and a second non-veg box are optional; a second dish gets its category's level (a
    # measured per-dish share for 2-dish days lowered the backtest: 753 vs 764, so not used).
    @property
    def fixed_categories(self): return ["Flavour Rice","Flavour Rice 2","White Rice","North Veg Dry","South Veg Dry",
                                        "Veg Curry","Veg Curry 2","Dal","Dal 2","Sambar","Rasam"]
    @property
    def category_map(self): return {"flavour rice 2":"flavour rice","veg curry 2":"veg curry","dal 2":"dal"}
    @property
    def nonveg_item_count(self): return 2
    @property
    def star_categories(self): return {"flavour rice","veg curry"}
    # North / South Veg Dry are two categories (owner, 30 Nov: the side depends on the dish; data split by dish name,
    # see the dataset's veg_dry_sides sheet). In the app the first box is North, the second South.
    @property
    def vendor_mg_method(self): return "3group"
    @property
    def has_separate_nonveg_mg(self): return False
    @property
    def has_nonveg_toggle(self): return False
    @property
    def vendor_floor_ratio(self): return 0.0

    # Two tiers only: 6% under 120 heads, flat 10 above.
    def adjust_vendor_mg(self,mg):
        if mg<120: return mg*0.94
        else: return mg-10

# ═══════════════════════════════════════════════════════════════════════
# STRIPE — 6-feature model, day-based vendor MG, always non-veg (2 items)
# ═══════════════════════════════════════════════════════════════════════
class StripeLogic(BaseLogic):
    @property
    def encoder_columns(self): return ["weekday","menu_items","sub_category","category","day_type","holiday_type"]
    @property
    def fixed_categories(self): return ["indian bread","veg dry","veg curry","flavoured rice","white rice","dal","sambar","rasam"]
    @property
    def star_categories(self): return {"flavoured rice","veg curry"}
    @property
    def category_map(self): return {"indian breads":"indian bread","indian bread":"indian bread","veg dry":"veg dry","gravy veg":"veg curry","veg curry":"veg curry","flavoured rice":"flavoured rice","steamed rice":"white rice","white rice":"white rice","dal":"dal","sambar":"sambar","rasam":"rasam","non veg dry":"non veg dry","non veg gravy":"non veg gravy","non veg biryani":"non veg biryani","non veg curry":"non veg curry"}
    @property
    def custom_nonveg_mode(self): return "Required"   # every day is a non-veg day
    @property
    def nonveg_cats(self): return ["non veg dry","non veg gravy","non veg biryani","non veg curry"]
    @property
    def vendor_mg_method(self): return "day_based"
    @property
    def nonveg_item_count(self): return 2
    @property
    def has_nonveg_toggle(self): return False
    @property
    def has_separate_nonveg_mg(self): return False
    @property
    def vendor_floor_ratio(self): return 0.0

    # TUNING: fraction of Client MG removed per weekday to get Vendor MG.
    # Stripe's vendor MG comes straight off the calendar rather than off the
    # menu — attendance here is a stable weekly shape. Mondays and Fridays
    # drop most (23%, WFH bookends), midweek least (21%). Raising a value
    # orders LESS food that day. Re-fit from swipe data, not from wastage.
    @property
    def day_reductions(self): return {"monday":0.23,"tuesday":0.21,"wednesday":0.21,"thursday":0.22,"friday":0.23}

# ═══════════════════════════════════════════════════════════════════════
# TESSOLVE — 4-feature model (dataset has no day_type/holiday_type/meal_day),
# veg only, 2-group vendor MG, client plan only.
# Volume band: 75–650 MG, median ~570 — the largest site.
# ═══════════════════════════════════════════════════════════════════════
class TessolveLogic(BaseLogic):
    # 30 Nov (owner's new file): normal category names; the second rice (boiled / red, ~27 g eaten vs ~126 g white rice)
    # is its own category, Healthy Rice, with its own box (owner). Headcount bands: client MG 500-675 (5-95%), median 640.
    mg_bands = (300, 550, 650)
    # Same dish, different spellings → one name (30 Nov): 135 pairs reviewed by hand, the most frequent spelling kept;
    # different dishes stay apart (dal dakhani vs makhani, dum vs plain biryani, andhra vs madras rasam). 671 → 536 names.
    @property
    def dish_map(self):
        return {
            'ajwain chapathi': 'ajwain chapati',
            'ajwani chapathi': 'ajwain chapati',
            'aloo drumsticks sambar': 'aloo drumstick sambar',
            'aloo simla mirch dry': 'aloo simla mirchi dry',
            'andhra pappu': 'andra papu',
            'andhra rasam': 'andra rasam',
            'andra pappu': 'andra papu',
            'avarekalu soppu saru': 'averekalu suppu saru',
            'beetroot porial': 'beetroot poriyal',
            'beetroot sambar': 'betroot sambar',
            'bhendi masala': 'bendi masala',
            'bhindi masala': 'bendi masala',
            'bisbhele bath': 'bisi bele bath',
            'bisibele bath ( boondi)': 'bisibelebath + boondi',
            'bisibele bath - boondi': 'bisibelebath + boondi',
            'bisibelebath': 'bisi bele bath',
            'bisibhele bath': 'bisi bele bath',
            'black urad dal': 'blck urad dal',
            'cabbage ,carrot palya': 'cabbage carrot palya',
            'carrot beans palya': 'carrot beans porial',
            "carrot beans poriyal'": 'carrot beans porial',
            'carrot chapati': 'carrot chapathi',
            'carrot chapthi': 'carrot chapathi',
            'carrot kushkha': 'carrot kushka',
            'chana masala': 'channa masala',
            'channa pulav': 'chana pulao',
            'chapathi & ragi mudde': 'chapathi/ ragi mudde',
            'chapathi + raagi mudde': 'chapathi/ ragi mudde',
            'chapathi + ragi mudde': 'chapathi/ ragi mudde',
            'chapathi / ragi mudde': 'chapathi/ ragi mudde',
            'chapathi/ragi ball': 'chapathi/ragiball',
            'chapathi/ragi mudde': 'chapathi/ ragi mudde',
            'chapathi/ragibal': 'chapathi/ragiball',
            'chapathi/ragimudde': 'chapathi/ ragi mudde',
            'chapati': 'chapathi',
            'choe chow palya': 'chow chow palya',
            'chow chow channna palya': 'chow chow channa palya',
            'coriander rasam': 'corrinder rasam',
            'corn carrot pulao': 'corn carrot pulav',
            'corn peas pulao': 'corn peas pulav',
            'corriander rasam': 'corrinder rasam',
            'curry leavs rasam': 'curry leves rasam',
            'curryleaves rasma': 'curry leves rasam',
            'dal cha': 'dalcha',
            'dal makani': 'dal makhani',
            'dal makhni': 'dal makhani',
            'dal papu': 'dal pappu',
            'donne veg biriyani': 'donne veg biryani',
            'drumstick,aloo sambar': 'drumstick aloo sambar',
            'drustick aloo sambar': 'drumstick aloo sambar',
            'durmstic sambar': 'drumstick sambar',
            'garlick rasam': 'garlic rasam',
            'gralic rasam': 'garlic rasam',
            'green moong dall': 'green moong dal',
            'green peas masala': 'greenpeas masala',
            'gujarathi dum aloo': 'gujarati dum aloo',
            'heerakai koot': 'heerekai kootu',
            'heereka moong sambar': 'heerekai moong sambar',
            'heerekai koot': 'heerekai kootu',
            'hirekai moong sambar': 'heerekai moong sambar',
            'hyd veg briyani': 'hyd veg biryani',
            'hydrabdi veg biryani': 'hyderbadi veg biryani',
            'jeera chapathu': 'jeera chapathi',
            'jeera chapati': 'jeera chapathi',
            'kadale curry': 'kadle curry',
            'kaikary kurma': 'kaikari kurma',
            'kalan veg kulambu': 'kalan veg kulombu',
            'knol knol sambar': 'knol khol sambar',
            'knolkhol sambar': 'knol khol sambar',
            'lassoni dal tadka': 'lasooni dal tadka',
            'lobia usli': 'lobya usli',
            'lobiya masala': 'lobia masala',
            'lobya masala': 'lobia masala',
            'madrass rasam': 'madras rasam',
            'majigehuli': 'majjige huli',
            'mangalore cucumber sambar': 'manglore cucumber sambar',
            'mango chitrana': 'mango chitranna',
            'masala chapati': 'masala chapathi',
            'masoor dal tadka': 'masore dal tadka',
            'menthe bath': 'menthya bath',
            'methi mala mutter': 'methi malai mutter',
            "mint rasam'": 'mint rasam',
            'mutter pulao': 'mutter pulav',
            'mysore kott': 'mysore koot',
            'nil giri kurma': 'nilgiri kurma',
            'nilagiri kurma': 'nilgiri kurma',
            'nilgiri veg kurma': 'nilgiri kurma',
            'niligiri kurma': 'nilgiri kurma',
            'padvalkai koot': 'padavalkai kootu',
            'palak chapathi': 'palak chapati',
            'paneer curry': 'panner curry',
            'paneer mutter masala': 'paneer matar masala',
            'panjabi dal fry': 'punjabi dal fry',
            'peas pulav': 'peas pulao',
            'pepper rsam': 'pepper rasam',
            'phulka': 'pulka',
            'pudina bhath': 'pudina bath',
            'pulisri': 'pulisiri',
            'puliyogare': 'puliogare',
            'pulka/ ragi ball': 'pulka/ragiball',
            'pundina vegetable pulao': 'pudina vegetable pulao',
            'radish sambar': 'raddish sambar',
            'raw mango chitranna': 'mango chitranna',
            'rigdegourd sambar': 'ridgegourd sambar',
            'sappu averekalu sambar': 'soppu avrekalu sambar',
            'shahi veg pulav': 'shahi veg pulao',
            'soppu avarekalu sambar': 'soppu avrekalu sambar',
            'soya capcicum curry': 'soya capsicum curry',
            'soya pulao': 'soya pulav',
            'sprout masala': 'sprouts masala',
            'subzi jalfrezi dry': 'subz jalfrezi dry',
            'suppu averekalu sambar': 'soppu avrekalu sambar',
            'suppu sambar': 'soppu sambar',
            'tawa paratha': 'tawa parota',
            'tawa porota': 'tawa parota',
            'tendli sambar': 'tendly sambar',
            'thodekai palya': 'thondekai palya',
            'toamto pappu': 'tomato pappu',
            'tomato peas pulao': 'tomato peas pulav',
            'tomato rasa,': 'tomato rasam',
            'tomatobath': 'tomato bath',
            'triangle paratha': 'triange paratha',
            'udupi mix veg sambar': 'udupi veg sambar',
            'usli': 'husli',
            'usuli': 'husli',
            'vangibath': 'vangi bath',
            'veg ball manchurian': 'veg ball manchuri',
            'veg biriyani': 'veg briyani',
            'veg biryani': 'veg briyani',
            'veg fried rice': 'veg friedrice',
            'veg hydrabhadhi': 'veg hyderabadi',
            'veg jalfrazzi dry': 'veg jalfrezi dry',
            'veg jalfrezzi dry': 'veg jalfrezi dry',
            'veg pulao': 'veg pulav',
            'veg pulao white': 'veg pulav white',
            # Same words in another order = the same dish (owner, 30 Nov: "ghee jeera rice / jeera ghee rice its same").
            'veg donne biryani': 'donne veg biryani',
            'jeera ghee rice': 'ghee jeera rice',
            'aloo drumstick sambar': 'drumstick aloo sambar',
            'kashmiri dum aloo': 'dum aloo kashmiri',
            'methi matar malai': 'methi malai matar',
            'methi mutter malai': 'methi malai mutter',
            'mutter paneer': 'paneer mutter',
        }
    @property
    def encoder_columns(self): return ["weekday","menu_items","sub_category","category"]
    @property
    def fixed_categories(self): return ["White Rice","Healthy Rice","Indian Bread","Flavour Rice","Veg Curry","Veg Dry","Dal","Sambar","Rasam"]
    @property
    def star_categories(self): return {"flavour rice","veg curry"}
    @property
    def has_nonveg_toggle(self): return False
    @property
    def has_separate_nonveg_mg(self): return False
    @property
    def has_special_day(self): return False
    @property
    def vendor_mg_method(self): return "tekion_2group"
    @property
    def default_mg(self): return 570          # site median

    # Tekion's shape with thresholds scaled up to Tessolve's band:
    # 6% under 300 heads, flat 10 mid, flat 20 above 600.
    def adjust_vendor_mg(self, mg):
        if mg < 300:           return mg * 0.94
        elif 300 <= mg <= 600: return mg - 10
        else:                  return mg - 20

# ═══════════════════════════════════════════════════════════════════════
# TOASTTAB — multiplier only. No dataset, no model, no menu input:
# the operator enters a headcount and gets a vendor headcount back.
# ═══════════════════════════════════════════════════════════════════════
class ToasttabLogic(BaseLogic):
    @property
    def has_embeddings(self): return False
    @property
    def encoder_columns(self): return []
    @property
    def fixed_categories(self): return []
    @property
    def star_categories(self): return set()
    @property
    def has_nonveg_toggle(self): return False
    @property
    def has_vendor_plan(self): return False
    @property
    def has_aggressive_plan(self): return False
    @property
    def has_special_day(self): return False
    @property
    def vendor_mg_method(self): return "toasttab_formula"
    @property
    def default_mg(self): return 100

    def toasttab_adjust(self, c):
        """
        TUNING: flat headcount trim by band (c = Client MG, heads).
          ≥135 → −15      95–134 → −10      55–94 → −5      <55 → no trim
        Flat rather than percentage all the way up, and nothing at all below
        55 heads where a trim would be larger than the day's actual no-shows.
        """
        if c>=135: return c-15
        elif c>=95: return c-10
        elif c<55: return c
        else: return c-5



# ═══════════════════════════════════════════════════════════════════════
# REGISTRY — map client keys to logic classes
# Same logic? Just point to the same class.
# ═══════════════════════════════════════════════════════════════════════
LOGIC_REGISTRY = {
    "tekion":    TekionLogic,
    "clario":    ClarioLogic,
    "odessia":   OdessiaLogic,
    "rippling":  RipplingLogic,
    "stripe":    StripeLogic,
    "tessolve":  TessolveLogic,
    "toasttab":  ToasttabLogic,
}

def get_logic(ck):
    key = ck.strip().lower()
    cls = LOGIC_REGISTRY.get(key)
    if not cls: raise ValueError(f"No logic for '{ck}'. Available: {sorted(LOGIC_REGISTRY)}")
    return cls()
