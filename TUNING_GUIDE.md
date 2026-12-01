# Per-pax model: tuning and improvement guide

What to change, what it costs, what it gave, and when to use it. This is the
*Model_Tuning_Guide.pdf* rewritten after tuning Clario (3–17 Nov 2026):
- Every item from the PDF is here, plus everything added on the way.
- The PDF's "Reward" was a guess. Here each item shows what it **measured** on Clario.
- Every number comes from [CHANGELOG.md](CHANGELOG.md).

**Status:**
- **KEPT**: in production for Clario.
- **REJECTED**: tested, no gain or worse; removed from the code.
- **NOT TRIED**
- **OPEN**: needs data or work.

**Tags:**
- `[DO FIRST]`: cheap and needed before anything else.
- `[HIGHEST IMPACT]`: the biggest measured wins.

## Principles (read first)

- **Everything is eaten (owner's rule, 26 Nov).** Every client's model is trained on what was eaten and nothing else:
  - The target is `ideal_pp` = (cooked − leftover) ÷ client MG.
  - Re-basing reads `ideal_pp` too (`rebase: "eaten"`): today's standard portions and each month's level.
  - The cooked column (`per_pax`) never enters training. It is only shown as "the kitchen's own plan" in the
    reports.
  - Live: Clario, Odessia, Tekion (networks); Rippling and Tessolve (the simple rule, 30 Nov). Stripe moves when
    its search is done.
  - Where leftovers are not weighed, eaten is estimated: Odessia, cooked − the category's usual waste share.
- **A network must beat the simplest rule (30 Nov).** Every search ends with no-model checks: the kitchen's own
  plan, the category average and the median eaten per head over the newest 30 / 60 days. On Rippling and Tessolve the
  rule won (the backtest above all), so they run the rule itself: `model: "rule"` in `model_params.json` (no network;
  the category's recent eaten level, + each dish's own gap from its last servings when `rule_dish_servings` > 0).
  Lesser is better when it is as good.
- **The kitchen's knowledge beat every model setting.** The PDF expected its biggest wins
  from headcount and season features. On Clario both lost. What won was data that says how
  the kitchen decides portions: standard portions (B1) and the kind of day (B2).
- **Measure; don't trust guesses.** Three of the PDF's top-rated changes did nothing or harm
  on Clario: shrinking the dish embedding (E1), the shortage-weighted loss (C4) and headcount
  or season features (B5, B6).
- **One random start proves nothing.** The seed alone moves Clario by about ±1.4%, about 6 of
  170 dishes. Use 3 seeds; for a close call, 10 seed groups compared in pairs.
- **Gains seen only on validation do not count,** and neither do gains seen only on the days
  you chose with. Confirm on a sealed test set and a walk-forward.
- **Every setting has a name** in `model_params.json`, so nothing depends on line numbers.
  The model reads them all from there.
- **Embedding width follows the number of distinct values, not importance.** Fixed widths:
  weekday 2, sub-category 4, category 4, kind of day 2. Don't widen one to make it "matter
  more".
- **Compute the no-model baseline per client:** each category's average.
- **Remove what fails, keep the record.** Rejected options are deleted from the code. Their
  configs stay on the workbook's settings tab, and their results stay in the CHANGELOG.
- **When the data's meaning changes, re-test the structure.** On Clario's cleaned data (20 Nov),
  three verdicts flipped:
  - **Calibration** helped before; now it hurts.
  - **The co-menu** helped before; now it hurts.
  - **The headcount input** failed before; now it helps.

## Part 1: The workflow (in this order)

Don't start with the knobs: they gave Clario nothing. Work top-down:

1. **Clean the data** (section A). Wrong units, inconsistent targets, duplicate names. Nothing
   else matters while the target is dirty.
2. **Ask the kitchen** (B1, B2, B11). Standard portions per category and kind of day; how close
   is close enough; how bad a shortage is compared with waste; who the MG counts.
3. **Set aside the test days and fix the measures** (section I). Newest ~30 days, split in time
   order into Test 1, 2 and 3, the last sealed. Measure within 5 g, within ±10%, kitchen cost,
   and the no-model baseline.
4. **Build the structure** (B, C, D, G): category-offset target, the 5 g loss, masking,
   re-basing, kind of day, averaged models. One change at a time.
5. **Then the knobs** (E, F) with `scripts/site_search.py`, in this order: early stopping, dropout,
   embedding width, learning rate, layer sizes, batch. Expect noise.
6. **Verify** on the sealed Test 3 and an October-style walk-forward.
7. **Ship** (Part 3 checklist), then a **shadow trial** and **monthly retrains**.

## Part 2: Master list of changes

### Scoreboard

| Biggest measured wins on Clario | Gain |
|---|---|
| B1 Standard portions + re-basing | +20.7 dishes within 5 g (Test 1+2, 3 seeds) |
| B2 Kind of day from the menu + biryani-day portions | +15.3 within 5 g; October +12 of 135 |
| C1 Category-offset target | Error 0.0269 → 0.0074 kg (3 Nov data) |
| A1–A2 Units in kg, consistent targets | Error 0.253 → 0.0125 kg; the model beat the baseline for the first time |
| G3 Calibration (old data only; removed 23 Nov) | +8.4 within ±10% (Test 1+2, 3 seeds) |
| G1 Averaged models, 1 → 3 | +5.6 within 5 g (10 seed groups) |
| D7 Co-menu off (cleaned data) | +21 within 5 g (Test 1+2, 5 models) |
| B5 Headcount band (cleaned data) | +12 within 5 g; October +6 |

| The PDF expected a lot, Clario measured | Result |
|---|---|
| B5–B6 Headcount and season features ("highest impact") | Lost on the test days; removed |
| E1 Shrink the dish embedding 8 → 4 ("biggest parameter lever") | 8 is better |
| C4 Shortage-weighted loss ("do first") | Each shortage removed cost 1.6–3.3 extra overs |
| C2 Huber, delta ~0.1 | Pseudo-Huber at 0.005 (5 g) won |

---

### A. Data and labels `[DO FIRST]`

**A1. Every category in kg per person** `[DO FIRST]` `[HIGHEST IMPACT]`
- Effort: Low · Clario: 70 snack rows were counted in pieces (about 2 per person) under kg
  categories. The error was 0.253 kg; after the kitchen re-weighed them, 0.0125 kg, beating the
  category baseline (0.0138) for the first time. **KEPT** (fixed in the file).
- Check: the median `ideal_pp` per category. Anything near 1–2 is pieces.

**A2. Target consistent with its inputs** `[DO FIRST]` `[HIGHEST IMPACT]`
- Effort: Low · Clario: one dataset file was only 53% consistent after hand edits. The clean file
  (every `ideal_pp` = (quantity − wastage) ÷ client MG) moved the mean from 0.0925 to 0.100.
  **KEPT**.
- Check: recompute `ideal_pp` and compare.

**A3. Impossible rows**
- Effort: Low · Clario: 4 rows with wastage > quantity (ideal_pp −0.58 to −0.008). Dropping
  them: 83.0 → 85.7 normal, 79.7 → 78.7 past-only (within ±10% of 129, mixed). **KEPT**: fix
  the rows in the dataset file, no code filter.

**A4. Same dish, different spellings** (`dish_map` in `client_logic.py`)
- Effort: Low (the kitchen confirms) · Clario:
  - 3 Nov: 651 → 584 names.
  - 11 Nov: 15 more, 977 → 962 (paneer butter and paneer mutter masala kept apart).
  - **KEPT**.
- Why: a split dish learns half as much from each name. The app's input goes through the same
  map.

**A5. Category name variants** (`category_map`)
- Effort: Low · Clario: "Healty Rice" → "Healthy Rice", "steamed rice" → white rice, and others.
  **KEPT**.

**A6. A dish under the wrong category** (`dish_category_map`)
- Effort: Low · Clario: Gujarati Kadi → Dal, Alasande Kalu Sambar → Sambar/Rasam, Bonda Soup →
  Veg Dry. **KEPT**.
- Still open: Tomato Gujju, a condiment (~30 g), is filed under Veg Gravy and always missed.

**A7. Test dishes the model can never predict**
- Effort: Low · Clario: Curd, Dessert, Raitha/Chutney, Salad and Welcome Drink were removed from
  the test cases; predictable dishes went 84/134 → 84/84. Salad uses a fixed 60 g
  (`salad_per_pax`). **KEPT**.

**A8. Know what a zero leftover means** `[DO FIRST]`
- Effort: Low · Clario: 48% of training rows and 62% of Test 3 dishes had zero leftover. There,
  eaten = cooked, the kitchen's plan, so true demand is hidden.
  - On rows with leftovers, the model beat the category average (63.2% vs 59.1%).
  - On zero-leftover rows it lost (61.9% vs 68.6%).
  - The kitchen says zero means "the quantity was right", but run-outs also show as zero.
- **OPEN**: needs the run-out headcount (B11).

**A9. Portions that changed over time**
- Check the median cooked per category per month. Clario's 2026 portions differed from 2025.
  That led to B1.
- **Train only on recent days** (`train_from`) · Effort: Low · Clario, 23 Nov: on biryani days
  people ate less every quarter (biryani 350 → 315 g, veg dry 120 → 99 g, white rice 70 → 55 g
  from 2025 Q1 to 2026 Q3), and the model over-cooked them by about 6 g. Tested from Jul 2025,
  Oct 2025 and Jan 2026 (5 models, 3 seeds; production 119.0 within 5 g on Test 1+2, kitchen
  cost 154 kg, October 89.3):
  - From Jan 2026: **124.7** within 5 g and biryani days 42.7 vs 39.0 of 65, but kitchen cost
    **+8%** and October 87.0. From Oct 2025: 120.0, cost +9%, October 78.3. From Jul 2025: 118.3,
    October 82.7.
  - **REJECTED** for Clario: fewer days hit more dishes but miss the rest by more, and lose the
    walk-forward. The drift needs data the model can use (people served on biryani days, B11),
    not less data.
  - Tekion, 23 Nov, from Jan 2025 (its headcount split and standards changed then): 123.7 vs 89.7
    within 5 g on Test 1–3 (5 models), but the Test 3 walk-forward fell (46.0 vs 47.3) and
    Clario's settings on all days did better (135.0). **REJECTED**; the setting was removed from
    the code.

**A12. One wrong number in a row** · Clario, 23 Nov: 24 Jun 2026 had vendor MG 35 for client MG
160 (eaten 9–32 g against 47–133 g around it). The kitchen has not confirmed 135, so the day was
dropped, not guessed. Delete rows in Excel when the file has formulas: other tools leave the
formulas pointing at the wrong rows and drop their values. **KEPT**.

**A10. Train on targets rounded to 5 g**
- Effort: Low · Clario: within 107.7 vs 109.0; cost and real demand slightly worse.
  **REJECTED**.

**A11. Cooked quantity on the scale the kitchen cooks for** `[HIGHEST IMPACT]`
- Effort: Low (a formula in the file) · Clario, 20 Nov:
  - **The rule:** the kitchen cooks for the vendor MG, so `qty = per_pax × vendor MG`,
    `ideal qty = qty − wastage`, `ideal pp = ideal qty ÷ client MG`.
  - The old file used per_pax × client MG. That overstated eaten food by about 14% wherever the
    vendor MG was lower (45% of rows from Nov 2025).
  - The test days must follow the same rule. On the corrected days the old model fell to 54/171
    within 5 g.
  - **KEPT**: the cleaned file and the test days follow the rule.

### B. Kitchen knowledge and features `[HIGHEST IMPACT]`

**B1. Standard portions + re-basing** (`rebase: true`, `data/<client>_standard_portions.csv`) `[HIGHEST IMPACT]`
- Effort: Med (the kitchen fills a table) · Clario:
  - Within 5 g: Test 1+2 **123.7 vs 103.0**; sealed Test 3 57.0 vs 46.0.
  - Shortages about halved; cost about 18% lower.
  - Switching it off costs 21 dishes.
  - **KEPT**.
- What: before each retrain, every past row is scaled × today's standard ÷ that month's median
  cooked portion for its category. Old months then teach today's kitchen.
- The table: columns `category`, `day`, `grams`, `note`. A blank day = every day; a weekday or a
  kind of day overrides it. Mark anything unconfirmed as provisional. Editing the table marks the
  model out of date.
- **Auto re-basing** (`rebase: "auto"`, 24 Nov): no table. Today's standard = the median cooked
  per person of the newest 90 training days, per category and kind of day. 3 seeds, 5 models:
  - **Tekion: KEPT.** 148.7 vs 135.0 within 5 g on Test 1–3; walk-forward 63.0 vs 58.0; August
    81.3 vs 74.7. Gain on veg days only.
  - **Clario: as good as the kitchen's file, not better.** Test 1+2 117.7 vs 119.0, cost 6–8%
    lower, October 88.3 vs 89.3; sealed Test 3 51.0 vs 52.0 but ±10% 52 vs 57. **Owner chose auto
    (24 Nov)** to drop the dependence on the kitchen; the file is kept as a record.
  - **What it learned is on the Model Test page:** the standards the newest data gives beside those
    of the last retrain, with a warning when one moved more than 10% (the kitchen changed a portion:
    retrain to follow).
  - **Monthly backtest** (retrain each month on everything before it; 12 months, 1,825 dishes, no
    test days): auto beats no re-basing in every month for both clients (Tekion 393 → 489 of 950
    within 5 g, Clario 256 → 327 of 875). The window hardly matters (30–180 days within 6 dishes on
    Tekion, 15 on Clario); 90 days was best on both and stays. On Clario the kitchen's file still
    edges it (332, ±10% 405 vs 391).
  - **Improvements tested (24 Nov):** a 3-month level and a capped factor fail. Re-basing on
    what was **eaten** instead of cooked (D) wins within 5 g in all four backtest blocks (+239
    dishes over Tekion and Clario) but fails the confirming rule on Tekion's cost (+5% in Jun – Nov
    2025, the months of its headcount split change). **Not adopted; the strongest lead.** It also
    needs no cooked column, so it would work for every client.
  - **Owner's rule (26 Nov): every client's model uses auto re-basing, the best variant**: no kitchen file, so
    the model learns from its own newest data. Eaten (`rebase: "eaten"`, from ideal_pp) is the default start for a
    client's search, with cooked (`"auto"`) as a candidate against it.
  - **Clario (26 Nov): eaten re-basing KEPT** on the owner's overrule (Test 1+2 130.0 vs 117.7, backtest 441.7 vs
    327.3 / 875; walk-forward −2).
  - **Odessia (26 Nov): eaten re-basing KEPT** (`rebase: "eaten"`): 186.7 vs 150.3 within 5 g alone, and part
    of the winning setup (220.3/240, walk-forward 71.7 vs 68.3 for Clario's setup with cooked re-basing).
  - Use it when the kitchen has no table, or as a fallback when the table goes stale. It copies
    what the kitchen *cooked* recently, so it can't correct a kitchen that over-cooks.

**B2. Kind of day from the menu** (`meal_day_from_menu = True` in the client's logic) `[HIGHEST IMPACT]`
- Effort: Med · Clario (single models, 3 seeds):
  - The kind of day takes one of 4 values: veg / non-veg biryani / non-veg gravy / non-veg dry.
  - With biryani-day portions (B3): Test 1+2 within 5 g 123.7 → **139.0**; October walk-forward
    90.3 → **102.3** of 135.
  - 4 values beat 3 (137.7) and beat the logged veg/non-veg column.
  - **KEPT**.
- What: training, the test cases and the app all work it out from the day's menu
  (`ml_core.day_kind`). Biryani wins on the rare day with two non-veg categories.
- **Tekion, 23 Nov: REJECTED** (5 models, 3 seeds). Alone: 137.7 vs 135.0 within 5 g on Test 1–3,
  Test 3 walk-forward 56.3 vs 58.0. On top of re-basing: 149.0 vs 148.7. Tekion's weekday already
  says it: biryani every Friday, curry Monday and Wednesday. Worth testing only where the kind of
  day doesn't follow the weekday.

**B3. Standard portions per kind of day** (rows like `veg gravy, non-veg biryani, 120`)
- Effort: Low · Clario: biryani-day portions were estimated, then confirmed by the kitchen on
  13 Nov. Test sets 202 → 197 within 5 g, because September had been cooked closer to the old
  estimates. October walk-forward 100 → **104** of 135, kg short 39.5 → 27.8. **KEPT**: the
  truth comes first.

**B4. Calibration**: see G3.

**B5. Headcount feature** (`mg_band`) `[the PDF: HIGHEST IMPACT]`
- Effort: Low (`mg_band` setting: client MG in bands ≤60 / 61–80 / 81–120 / 121–160 / >160)
- **Old data:** first tested with every test dish's MG wrongly set to 1. After the fix: 80.3 /
  76.7 vs 83.0 / 79.7 (within ±10% of 129, normal / past-only). **REJECTED** on 11 Nov.
- **Cleaned data (20 Nov):** the vendor ÷ client MG ratio falls from 0.93 (≤60) to 0.84 (>160),
  so the per-client-person portion depends on the MG.
  - Alone: 105.0 vs 93.0 within 5 g on Test 1+2; October 80.7 vs 74.7.
  - **KEPT** (`mg_band: true`).

**B6. Season and day of month** (`month`, `month_part`) `[the PDF: HIGHEST IMPACT]`
- Effort: Med (code removed) · Clario: better on validation (0.01515 vs 0.01553), worse on the
  test days (84.5% vs 84.7%). **REJECTED**, removed 11 Nov.
- **26 Nov: back as a search-only setting** (`calendar`: false / "month" / "month_part" / "both", off by
  default). Owner: keep it in the code for every client's search; switch it on for a client only when it
  passes that client's search. An exception to "remove what fails".

**B7. Menu presence flags** (which categories and sub-categories are on today)
- Effort: Med · Clario, within 5 g on Test 1+2:

  | Version | Within 5 g | Result |
  |---|---|---|
  | Full | 116.0 vs 123.7 | Overfits |
  | Light | 125.7 (+2) | Fails the rule; loses 1 within ±10% |

  **REJECTED**.

**B8. Co-menu category layer** (each dish also sees the other dishes' categories)
- Effort: Med · Clario: with dish names, widths 2/4/8 scored 133.3 / 137.7 / 132.3. Categories
  only: 135.7 / 136.7 / 134.7. Baseline: 139.0. **REJECTED**: B2 already carries "a biryani is
  on".

**B9. Weight training rows by MG** (`weight_by_mg`)
- Effort: Low · Clario: no gain. **REJECTED**, removed.

**B10. Sub-category starting level**
- Effort: Med · Clario: 123.0 vs 123.7 within 5 g (cheaper, 208.0 vs 215.5, but fails +4).
  **REJECTED**.

**B11. People served, and the headcount at a run-out** `[HIGHEST IMPACT, expected]`
- Effort: High (a daily kitchen log) · **OPEN**. It's the only way to see shortages (A8) and
  real demand. Today the model assumes people served = client MG. Request:
  [KITCHEN_DATA_REQUEST.md](KITCHEN_DATA_REQUEST.md).

### C. Target and loss

**C1. Predict the gap from the category average** (`target_mode: category_offset`) `[DO FIRST]` `[HIGHEST IMPACT]`
- Effort: Low · Clario: error 0.0269 → **0.0074** kg (3 Nov data). Raw vs offset in the 11 Nov
  search: raw did not pass. **KEPT**.
- Why: categories differ up to 10× (bread 60 g, biryani 350 g). The network only learns the small
  adjustment per dish and day.

**C2. Pseudo-Huber loss, delta 0.005** (`loss: pseudo_huber`, `loss_delta: 0.005`) `[DO FIRST]`
- Effort: Low · Clario (6 Nov package, 3 seeds): error 0.0110 vs 0.0114; 15-day accuracy 86.6%
  vs 84.4%. **KEPT**.
- What: errors below 5 g are treated like MSE, above like MAE. The training aims at the kitchen's
  5 g target. The PDF suggested Huber with delta ~0.1, which is 20× looser.

**C3. Other losses** (`mse`, `mae`, `huber`; delta 0.0025–0.05)
- Effort: Low · Clario: none passed in the 11 Nov search. **REJECTED**.

**C4. Shortage-weighted loss** `[the PDF: DO FIRST]`
- Effort: Med · Clario, within ±10% of 129 (normal / past-only):

  | Weight | Shortages | Overs | Within ±10% |
  |---|---|---|---|
  | None (production) | 23.7 | 22.3 | 83.0 / 79.7 |
  | ×1.25 | — | — | Unstable: one seed had 11 short and 41 over |
  | ×1.5 | 15.0 | 36.0 | 78.0 / 69.7 |
  | ×2 | — | — | Worse |

  **REJECTED**: each shortage removed cost 1.6–3.3 extra overs. Shortages are handled by the
  kitchen cost in the keep rule (I4) instead.

**C5. Softplus output** (always above zero)
- Effort: Low · Clario: no gain; only works with the raw target. **REJECTED**, removed.
  The output stays linear: never ReLU on the output.

**C6. Per vendor person instead of per client person** (eaten ÷ vendor MG; the app multiplies by vendor MG)
- Effort: Med (app change) · Clario (cleaned data, 20 Nov):

  | Vendor MG used | Within 5 g, Test 1+2 | Kitchen cost |
  |---|---|---|
  | Each day's **logged** vendor MG | 139.7 vs 93.0 | — |
  | The **app's own** vendor MG (the planner scales the client MG from the predictions) | 96.3 | 356.6 vs 229.5 |

  **REJECTED**: the gain came from knowing the kitchen's exact vendor MG, which the app doesn't
  have before predicting.

### D. Co-menu and padding

**D1. Ignore empty co-menu slots** (`mask_padding: true`) `[DO FIRST]`
- Effort: Low · Clario: alone, no change (84.6% vs 84.7%, 4 Nov). Kept as part of the 6 Nov
  package. Checked: with masking, the pad slots change predictions by exactly 0 (unmasked: up to
  0.24 kg).
  - **Fixed 12 Nov:** Keras' masked average gave 0 ÷ 0 = NaN on a one-dish menu. `masked_mean`
    now returns "nothing else on the menu".
  - **KEPT**.

**D2. Zero the pad embedding** (the PDF's cheaper alternative)
- **NOT TRIED**: D1 makes it unnecessary.

**D3. Co-menu length** (`CTX_LEN` = 10)
- Clario's menus have 7–10 dishes, so 10 covers a day. **KEPT**.

**D4. Pooling type: max instead of average**
- Effort: Low · Clario: 74.3 / 71.3 vs 83.0 / 79.7. **REJECTED**. Attention pooling **NOT
  TRIED**.

**D5. Share the dish and co-menu embeddings**
- Effort: Low · Clario: 81.3 / 75.3 vs 83.0 / 79.7. **REJECTED**.

**D6. Does the model read the menu?**: see I10. Clario: old data, no (swapped 205 vs real 200).
Cleaned data: it hurts (swapped 141 vs real 129).

**D7. Switch the co-menu off** (`co_menu: false`: the other dishes of the day are ignored) `[HIGHEST IMPACT]`
- Effort: Low · Clario (cleaned data, 20 Nov, 5 models): Test 1+2 within 5 g **114.0 vs 93.0**,
  within ±10% 121.7 vs 105.0, kg cost −25%, October 80.0 vs 74.7. **KEPT**: simpler and better.
- With the co-menu off, D1 (masking) has no effect: identical predictions on all 255 test dishes.

### E. Network size and regularisation

**E1. Dish embedding width** (`item_emb_dim`: 4 / 8 / 16) `[the PDF: DO FIRST, shrink 8 → 4]`
- Effort: Low · Clario: 4 → **8** in the 6 Nov package. A 3 Nov re-tune with 16 (plus other
  changes) was worse. 4/8/16 in the search: none beat 8. **KEPT at 8**.

**E2. Layer sizes** (`dense_units`)
- Effort: Low · Clario: 32/16 → **64/32** (6 Nov). 128/64: **+6.7 on Test 1+2, 0 on the sealed
  Test 3**, which is overfitting the tests. **KEPT at 64/32**.

**E3. Dropout** (`dropout`)
- Effort: Low · Clario: 0.5 → **0.1** (6 Nov). The staged tuning's 0.3 → 0.1 had only won on
  validation. Search 0.1–0.5: none passed. **KEPT at 0.1**.
- When: raise it if overfitting, lower it if underfitting.

**E4. Number of hidden layers**
- Effort: Med · Clario: 1 layer 76.7 / 72.0; 3 layers 78.3 / 80.3; production 2 layers
  83.0 / 79.7. **REJECTED**.

**E5. Batch normalisation**
- Effort: Med · Clario: no gain. **REJECTED**, removed.

**E6. L2 weight decay, a second dropout**
- **NOT TRIED** as such. AdamW (weight decay) was in the search: no gain.

**E7. Activation** (`relu`, `leaky_relu`, `elu`, `gelu`, `tanh`)
- Effort: Low · Clario: none passed the search. **KEPT: relu**.

### F. Training loop and optimizer

**F1. Early stopping** (`early_stopping`: patience 5, `epochs` = a maximum of 100) `[DO FIRST]`
- Effort: Low · Always on, keeps the best epoch's weights. Error before → after (kg):

  | Client | Before | After |
  |---|---|---|
  | Clario | 0.0117 | 0.0114 |
  | Tekion | 0.0102 | 0.0097 |
  | Odessia | 0.0169 | 0.0145 |
  | Tessolve | 0.0516 | 0.0230 |
  | Stripe | 0.345 | 0.323 |
  | Rippling | 0.0710 | **0.0883 (worse)** |

  Patience 3/5/8 in the search: none passed. **KEPT**.

**F2. Learning rate** (`learning_rate`)
- Effort: Low · Clario: 0.003. Search 0.0003–0.01: none passed. **KEPT**.

**F3. Batch size** (`batch`)
- Effort: Low · Clario: 32. Search 16/64: none passed. **KEPT**.

**F4. Optimizer** (`adam`, `adamw`, `rmsprop`)
- Effort: Low · Clario: none beat Adam. **KEPT: adam**.

**F5. Learning-rate schedule, ReduceLROnPlateau**
- **NOT TRIED**: early stopping ends training around epochs 8–15.

**F6. ModelCheckpoint**
- Covered: early stopping restores the best epoch's weights.

**F7. See training per epoch**
- `python scripts/train.py --verbose`; the learning curve on the Model Test page.

**F8. Fixed seed** (`seed`: 42)
- The same seed gives the same model. The train/test split always uses 42, so runs stay
  comparable. **KEPT**.

**F9. Validation and internal-test sizes** (`val_split` 0.1, `test_size` 0.2)
- Effort: Low · Clario (19 Nov, 5 models, 3 seeds): none passed the rule. The user chose the
  closest anyway: **production since 19 Nov: `val_split` 0.1, `test_size` 0.05** (live: 203/255
  within 5 g, was 200). The internal test is now 18 days, so its error is noisier.

  | Candidate | Within 5 g, Test 1+2 | Within ±10% | Kitchen cost | October within 5 g | Test 3 within 5 g |
  |---|---|---|---|---|---|
  | `test_size` 0.05 (closest; 19% more rows trained on) | +2.0 (needs +4) | +4.3 | −5.6% | +4.3 | −2.0 |
  | `val_split` 0.05 | +2.3 | — | only −0.9% | October ±10% −1.3 | — |
  | `val_split` 0.15, 0.2 | worse on everything | | | | |

  Holding back more of the newest days hurts.
- What: neither part is trained on.
  - The **internal test** (a random 20% of days) only gives the internal error.
  - The **validation** set (the newest 10% of training rows) drives early stopping.

### G. After training: averaging, calibration, rounding

**G1. Averaged models** (`ensemble`)
- Effort: Low (training takes N× as long) · Clario:
  - 11 Nov: 6 single models averaged 123.5 within 5 g; averaged pairs 128.5 (+5.0), ±10% +3.2,
    kg cost −5.9%.
  - 17 Nov, 10 fresh seed groups:

    | Models | Within 5 g, Test 1+2 | Within ±10% | Kg cost |
    |---|---|---|---|
    | 1 | 131.9 | — | — |
    | 3 | 137.5 | 150.6 | — |
    | 5 | 137.7 | 152.3 | about 2% lower than 3 |

  - Live with 5 models: 200/255.
  - **KEPT at 5**: chosen over the rule's bar, reason written down.
- What: same data and settings, different seeds; the app averages their **answers**.

**G2. Average the models' weights into one model**
- Effort: Low · Clario: 149/255 vs 197 for averaging answers. **REJECTED**: each model stores
  what it learns in different hidden units, so averaging weights blurs dishes together.

**G3. Calibration** (`calibrate: true`) (the PDF: "bias correction / tilt") `[HIGHEST IMPACT]`
- Effort: Low · **Old data:** Test 1+2 within ±10% 117.7 vs 109.3; sealed Test 3 53.0 vs 50.7.
  Off cost 7 dishes within 5 g. **KEPT** until 20 Nov.
- **Cleaned data:** calibration off is better: 102.3 vs 93.0 within 5 g on Test 1+2 (5 models);
  October 77.0 vs 74.7. **Off since 20 Nov**: the newest days' miss now overshoots.
- **Tekion, 23 Nov:** 129.0 vs 89.7 within 5 g on Test 1–3 (5 models), but internal error up 9%
  (the rule allows 5%), and below Clario's settings without it (135.0). **REJECTED** for both
  clients; **removed from the code 23 Nov**.
- What: each category's median miss on the validation rows (the newest 10% of training days),
  shrunk by n/(n+10), is added to its predictions. It follows the current kitchen instead of a
  blend of old and new.

**G4. Round the output to 5 g** (nearest 0.005)
- Effort: Low · Clario: rounding down instead cost 0.3% accuracy and gave more shortages.
  **KEPT**: nearest, for predictions and actuals in the tests.

### H. Serving and speed

**H1. Call the model directly** (`m(x, training=False)`, not `model.predict`)
- Effort: Low · Clario: about 6× faster per dish, same numbers. The Model Test page went from
  62 s to 14 s. **KEPT**.

**H2. Predict the whole menu in one call** `[the PDF: DO FIRST]`
- Effort: Low–Med · **OPEN**: still one call per dish per model, about 0.5 s for a 7-dish day
  with 3 models (5 models about 0.8 s, scaled up, not timed). One call per model would give the
  same numbers.

**H3. Load models once, reload after a retrain**
- `_model_cache`, keyed by file time. **KEPT**.

**H4. A dish the model has never seen**
- Effort: Low · The first known dish of its sub-category is used. Its sub-category median
  instead: within ±10% 79 → 76. **REJECTED**; the first-dish rule stays.

### I. Evaluation: how to judge better or worse

**I1. Dishes within 5 g** (prediction and actual both rounded to 0.005) `[DO FIRST]`
- The primary measure since 11 Nov: one serving-spoon step, the kitchen's own target. It replaced
  RMSE and then ±10% as the lead.

**I2. Dishes within ±10%**
- Must not drop. It guards the big dishes, where 5 g is under 2%. Tightened from ±15% on
  3 Nov.

**I3. Days on target**
- Days where more than 70% of the dishes are within 5 g.

**I4. Kitchen cost** = Σ MG × (1.5 × kg short + kg over) per person `[HIGHEST IMPACT]`
- The kitchen set the shortage weight: 1.5. The cost must fall per person, per √MG and per MG,
  so no win depends on the scaling. 1.0 and 2.0 are shown for comparison.

**I5. RMSE and MAE** (on the internal test days)
- A sanity check only: the internal days mix 2025 and 2026. A change can win on RMSE and lose in
  the kitchen.

**I6. Bias** = mean(predicted − actual)
- Plus = waste, minus = shortage. Shown per set on the Model Test page; per category it is
  what calibration (G3, removed) tried to correct.

**I7. By segment** (category, kind of day, day)
- Clario Test 3:
  - **By kind of day:** veg days 40/46 within 5 g; biryani days 21/38, the weak spot.
  - **By category:** Veg Dry ran 9 g high, Sambar/Rasam 3 g low.
  - **By day:** the Model Test page shows each Test 3 day and each dish.

**I8. The no-model baseline** (each category's average) `[DO FIRST]`
- Clario today: 131/255 within 5 g vs the model's 200. On 11 Nov the model was only level with
  it (165 vs 164 within ±10%). That is what started the data work.

**I9. The kitchen's own plan** (the `per_pax` column)
- Clario Test 3: kitchen 70/84 within 5 g, model 61. On zero-leftover dishes the plan scores
  "exact" by construction, so this flatters the kitchen until run-outs are logged (A8, B11).

**I10. Menu-swap check**
- Predict each day with another day's menu. If the score doesn't drop, the model isn't using the
  other dishes. Clario, old data: 205 swapped vs 200 real. Cleaned data: 141 vs 129, which led to
  D7.

**I11. Seeds**
- 3 seeds (42, 7, 123) for every comparison. For a close call, 10 fresh seed groups compared in
  pairs, with a 95% range: that is how the number of averaged models was settled.

**I12. Test sets: held out, in time order, the last one sealed** `[DO FIRST]`
- `test_cases/<client>_test.xlsx`, `cases` tab, `test` column. Every date on it is dropped from
  training automatically (`ml_core.holdout_dates`); never add those days to the training data.
- Test 1+2 choose; Test 3 is opened only at the end (`scripts/site_search.py` does this).
- A set you have looked at many times is no longer fair.

**I13. Walk-forward**
- Train up to the end of a month, predict every day of the next. Clario: trained to 30 Sep,
  16 October days.
- It also proved monthly retraining pays: trained to 30 Sep vs 3 Sep, 94 vs 88 within 5 g.
- **In the repo since 24 Nov** as a monthly backtest: `scripts/backtest.py` retrains before each of
  the newest months and predicts it, the way the tool runs.

**I14. The learning curve must match the measured error**
- Clario: the chart showed √loss as "RMSE": 3.7 g, when the real figure was 7.5 g. Training now
  records the real RMSE, and the Model Test page warns if the curve and the model files
  disagree. **KEPT**.

**I15. Real-world verdict: waste %, run-outs, cost, how often the kitchen overrides** `[HIGHEST IMPACT]`
- **OPEN**: needs the shadow trial and the kitchen log (B11).

## Part 3: The one rule

1. **Write the keep rule before the run.** Default (`keeps` in `scripts/site_search.py`; its seeds and margins come from `scripts/search.py`), averaged
   over 3 seeds:

   | Measure (pp only since 25 Nov) | To keep a change |
   |---|---|
   | Within 5 g | At least **4 more** dishes |
   | Within ±10% | **No fewer** |
   | Internal RMSE | No more than **5% worse** (not checked when the re-basing changes) |
   | Walk-forward | Within 5 g and ±10% **not lower** |
   | Bias = mean(predicted − actual) | No more than **1 g further from zero** (the PDF's one rule, 26 Nov) |
   | Segments (each kind of day) | No segment more than **2 dishes lower** within 5 g (the PDF's one rule, 26 Nov) |

   Kitchen cost (kg) was dropped on 25 Nov (owner: pp only). The search script is `scripts/site_search.py`
   (26 Nov; in the repo since 1 Dec); `scripts/search.py` still has the older kg-cost rule and the shared constants.

2. **One change at a time from production**, then combine only the winners.
3. **Confirm on the sealed test set and the walk-forward.** If you overrule the rule, write
   down why.
4. **Ship:**
   - **Settings:** set them in `model_params.json` with `_chosen_at` and `_why`.
   - **Retrain:** `python scripts/train.py --client <client> --force --note "why"`.
   - **Verify:** the Model Test page loads with no warning; the scores on the test sets and
     the walk-forward; real menus, including a one-dish menu and a new dish; `pytest` passes.
   - **Record:** Config-1 on the settings tab = production; a CHANGELOG row (change / not
     changed / result, including what got worse).
   - **Commit and push**, with a tag before a big change (e.g. `clario-model-frozen-2026-11-12`).
5. **Then prove it on new days:**
   - **Shadow trial, 2–4 weeks:** note the app's numbers, cook to the kitchen's plan. Replace the
     plan for a category only if the app is within 5 g on more dishes with no more run-outs.
   - **Retrain monthly.**

A model can win on every test and still lose in the kitchen. Only the shadow trial settles it.

## The PDF checklist, per client (owner, 26 Nov: every item for every client)

The PDF (`Model_Tuning_Guide.pdf`) items, and where each stands per client. Options that failed on
Clario long ago are back in the code as **search-only settings, off by default**: `calendar`,
`shortage_weight`, `l2`, `dropout2`, `dense_units` with 1–3 layers, `batch_norm`, `lr_schedule`,
`bias_tilt`. Every client's search tries them all. A client gets one only when it passes that
client's rule.

| PDF item | Clario | Odessia | Tekion (all in its 30 Nov search: none kept) | Rippling (30 Nov search; live: the rule) | Tessolve (30 Nov search; live: the rule) | Stripe |
|---|---|---|---|---|---|---|
| Clean outliers / bad labels | done | done | done (owner's file, veg for the whole headcount) | done (9 category moves) | done (Healthy Rice its own category, 1 dessert, 1 day) | to do |
| Headcount feature (`mg_band`) | kept | kept | kept (off and 700/850/1000 tried) | network: tried; the rule has no headcount input | network: kept (off 198.3 vs 201.7); the rule has none | to do |
| Season / day of month (`calendar`) | rejected | rejected | tried, not kept | tried, not kept | tried, not kept (month 193.0 vs 201.7) | to do |
| Item embedding 8 → 4 / 16, dropout, learning rate, widths, batch, early stopping | searched, none kept | searched, none kept | tried, not kept | tried, not kept | tried, not kept | to do |
| AdamW, gelu, leaky_relu, elu | none kept (leaky_relu 123.7, elu 93.3) | none kept (leaky_relu 232.3 vs 230.0, 5 models; elu 218.7) | tried, not kept | elu kept in the network (69.7 vs 65.0) | none kept (elu 193.0, gelu 191.7) | to do |
| Huber, MAE, MSE (pseudo-Huber 5 g live) | MAE / Huber / MSE rejected | rejected | tried, not kept | tried, not kept | tried, not kept (MSE 131.3) | to do |
| Shortage-weighted loss (1.5, 2) | rejected (121.0 / 113.0 vs 123.0, 1 model) | rejected (223.0 / 225.7 vs 225.3) | tried, not kept | tried, not kept | tried, not kept (199.0 / 190.7) | to do |
| L2 weight decay, second dropout | rejected (L2 89; dropout2 0.2 130.3 vs 130.0, 5 models) | rejected (L2 216.7; dropout2 222.3) | tried, not kept | tried, not kept | tried, not kept | to do |
| 1 or 3 hidden layers, batch normalisation | rejected (122.0 / 124.7; batch norm 79) | rejected (219.7 / 224.7; batch norm 89) | tried, not kept | tried, not kept | tried, not kept (batch norm 132.7) | to do |
| LR halved on plateau (`lr_schedule`) | near-miss: 134.0 vs 130.0 (5 models), walk-forward ±10% −0.3 → no | rejected (221.7) | tried, not kept | tried, not kept | tried, not kept (201.3) | to do |
| Bias correction / tilt (`bias_tilt`) | rejected (131.3 vs 130.0, 5 models) | rejected (229.3 vs 230.0, 5 models) | tried, not kept | tried, not kept | tried, not kept (202.3 vs 201.7, 1 model) | to do |
| Averaged models 3 / 5 / 7 | 5 kept | 5 kept | 5 kept | 5 (3 / 7 not kept); none in the rule | 5 (3 / 7 not kept); none in the rule | to do |
| Chronological split, per-client settings | yes | yes | yes | yes | yes | to do |
| Masking, zero pad, pooling, shared embeddings, CTX_LEN | not applicable: co-menu off for all three (re-test if a client turns the co-menu on) | same | co-menu on tried (217.3), not kept | co-menu on tried, not kept | co-menu on tried (199.7), not kept | to do |
| Softplus output | not applicable: the category-offset target can be negative | same | same | same | same | to do |
| Batch prediction (speed, H2) | open | open | open | not needed: the rule is a lookup | not needed: the rule is a lookup | open |
| Evaluation: within 5 g, ±10%, median % error, RMSE, bias, segments, walk-forward, backtest | yes | yes | yes | yes; the 30-day rule beat every network | yes; the rule won the backtest | to do |
| Real-world waste / shortage / override (I15) | needs the shadow trial | same | same | same | same | same |

## Menu effects: does one dish change what is eaten of another? (all clients, 30 Nov)

The owner asked for every client what Clario showed: does having one dish on the menu change how much of another is
eaten? Measured on each client's training days only (the test and shadow days are dropped):
- Each dish is compared with its category's median that month and kind of day, so drift and the kind of day are out.
- X is: another category on the menu; a dish served on 15+ days; a short or long menu (2+ dishes fewer or more than
  usual); a second dish of the same category.
- An effect counts at 5 g a head or more, with 15+ days on each side, and passing a check for running many tests at
  once (Benjamini-Hochberg q < 0.05). `scripts/menu_effects.py`.

**1. The kind of day is the menu effect, and every live setup has it.** Eaten g a head, last 12 training months:

| Client | Biryani day | Curry / gravy day | Veg day | How the live setup knows |
|---|---|---|---|---|
| Clario, white rice | 60 | 87–88 | 91 | kind of day from the menu |
| Tekion, white rice | 40 | 84 | 86 | kind of day from the menu (owner, 30 Nov; before, only the weekday: biryani is a Friday on 45 of 46 days) |
| Rippling, flavour rice | 69 | 104 | 115 | the rule's levels by kind of day |
| Odessia | no difference | | | eaten follows the contract plan |
| Tessolve | — | — | every day | all veg |

**2. Beyond the kind of day, nothing for Clario, Odessia, Rippling and Tessolve.** Their largest effects are 2–6 g,
and none passes the check. Tessolve's short menus don't change white rice: 126 g on short-menu days and on normal ones.
The 30 Nov changelog note "white rice nearly doubles" was wrong.

**3. Tekion has real but rare effects.**
- On the 22 of 731 days without flavoured rice, white rice was eaten 50 g more a head and Indian bread 8 g more.
- Without rasam, white rice was eaten 8 g more.
- On curry days, non-veg curry was 10–12 g higher on short menus or without sambar.

Tested as an adjustment on the live network's predictions, with the effects re-measured from the data before each
backtest month. The rule was fixed beforehand: tests not lower, backtest higher, August not lower.
- Test 1–3: 222.3 → 222.3 (no test day has these menus).
- August: 134.7 → 134.3.
- Backtest: 2,027.7 → 2,027.0 of 2,807.

**Not kept.** The menus are too rare to learn from in time. The co-menu input, the network's own way of seeing the
other dishes, was already rejected for every client.

**Tekion now reads the kind of day from the menu** (owner, 30 Nov), as Clario: 226.3 vs 223.3/258 with 5 models × 3
seeds, August 136.0 vs 134.7. Because biryani has almost always been a Friday, the weekday still carries part of it.
The same biryani menu planned for a Wednesday gets white rice at 75–80 g (the old model 90 g; eaten ~44 g). Taking the
weekday out fixes that (45 g) but costs 8 dishes on the tests (218.0), so it is not live. If the kitchen moves biryani,
retrain after a few weeks of the new pattern, or drop the weekday then.

## Where things live

| What | Where |
|---|---|
| Settings per client | `model_params.json`; defaults in `ml_core.DEFAULT_PARAMS` (a misspelled setting stops training) |
| Spellings, categories, kind of day | `client_logic.py`: `category_map`, `dish_map`, `dish_category_map`, `meal_day_from_menu` |
| Standard portions | `data/<client>_standard_portions.csv` |
| Test days and the log of configs tried | `test_cases/<client>_test.xlsx` (`cases` and `settings` tabs) |
| Train | `python scripts/train.py --client <client> [--force] [--note "..."] [--verbose]` |
| Search settings (pp only: 3 seeds, test sets + sealed month, walk-forward, backtest, no-model checks) | `python scripts/site_search.py <client> [full\|losses\|pdf]` (log on screen; cache and result in `reports/<client>/`) |
| Does one dish change another's eating? | `python scripts/menu_effects.py [client ...]` (`reports/<client>/menu_effects.csv`) |
| Same-dish names to review for `dish_map` | `python scripts/dish_pairs.py <client>` (`reports/<client>/dish_pairs.csv`) |
| Clean an owner's new file | `python scripts/clean_<client>.py <file> data/<dataset>.xlsx` (Rippling, Tessolve, Odessia; Rippling then `scripts/rippling_veg_dry.py`) |
| One real day through the real app | `python scripts/app_check.py <client> <date> [plan for date]` |
| Monthly backtest of the live settings (after new data) | `python scripts/backtest.py --client <client> [--months 6]` |
| Full report, settings tests | `python test_model.py --client <client> [--tests]` |
| Live check | App → Model Test |
| History | [CHANGELOG.md](CHANGELOG.md), `artifacts/<client>_training_log.csv` |
| What to ask the kitchen | [KITCHEN_DATA_REQUEST.md](KITCHEN_DATA_REQUEST.md) |

## Clario in production (26 Nov 2026) — DONE

**Status: DONE (30 Nov).** Every item in this guide and the tuning PDF has been tested on Clario (PDF options on 27 Nov: none passed; LR halved on plateau a near-miss, +4.0 within 5 g but walk-forward ±10% 94.0 vs 94.3). The 26 Nov finish-up search re-checked
the structure, the calendar, day / holiday type and the settings on pp only, from the live setup. Only eaten re-basing
was adopted (owner's overrule). Next work here needs new kitchen data (B11), not tuning.

**Data:** the cleaned file: qty = per_pax × vendor MG, ideal pp = (qty − wastage) ÷ client MG.
The test days are corrected the same way. 24 Jun 2026 dropped (A12).

**Settings:** category-offset target · pseudo-Huber, delta 0.005 · layers 64/32 · dropout 0.1 ·
dish embedding 8 · **co-menu off** · **headcount band on** · **re-basing on eaten** (`rebase: "eaten"`,
since 26 Nov; auto on cooked from 24 Nov, the kitchen's file before) · 5 averaged models · Adam,
learning rate 0.003 · batch 32 · early stopping 5 · kind of day from the menu · no calendar, no day /
holiday type · validation = newest 10% of training rows · internal test = 5% of days.

**Results, pp only** (5 models, mean of seeds 42 / 7 / 123; the 26 Nov search):

| Set | Within 5 g, **eaten** (cooked) | Within ±10%, **eaten** (cooked) |
|---|---|---|
| Test 1+2 (used to choose) | **130.0** (117.7)/171 | **132.0** (126.0)/171 |
| Biryani days in Test 1+2 | **47.3** (37.7)/65 | — |
| Sealed Test 3 | 50.3 (51.0)/84; kitchen's own plan 67/84 | **55.7** (52.0)/84 |
| October walk-forward | 86.3 (88.3)/135 | 94.3 (96.3)/135 |
| Monthly backtest Mar–Aug 2026, 1 model | **441.7** (327.3)/875, better in all 6 months | **466.0** (391.3)/875 |
| No model: 60-day median eaten | 127/171, Test 3 49/84, backtest 442/875 | 142/171 |
| The kitchen's own plan (its cooked ÷ client MG) | 152/171, Test 3 67/84 | 146/171 |

The rule said no (walk-forward −2); the owner overruled for the test-day and backtest gains (26 Nov).
Not kept in the search:
- the calendar inputs (month: 90 vs 107 in the 1-model screen; 2025's Sep / Oct ate more and the month carries it
  into 2026; month part +0.6);
- day / holiday type, kind of day logged or off, the kitchen's file, no re-basing (66);
- co-menu on, mask off, raw target, MSE, test size;
- every setting (dropout, learning rate, widths, batch, early stopping, gelu, adamw, delta);
- 3 or 7 averaged models.

Every comparison is a mean over at least 3 seeds; one seed is a quick look only.

For a new client these settings are one candidate to test, not the default: start from
`DEFAULT_PARAMS`, record that baseline, then follow Part 1.

**Still open for Clario (data, not tuning):**
- **Biryani days:** better with eaten re-basing, still the weak spot. Example: 28 Oct, the model plans 315 g of
  biryani for 150 people (47.2 kg), but 210 g was eaten (31.5 kg). Needs people served on biryani days (B11).
- **Shortages:** the run-out headcount (B11).
- **Waiting on the kitchen:** everyday bread (60 or 66 g) and Wednesday Healthy Rice (100 or 120 g).
- **Speed:** H2.

## Tekion in production (30 Nov 2026) — DONE

**Status: DONE (30 Nov).** Every item in this guide and the tuning PDF was tried on Tekion's new data in one search
(pp only, rule + bias / segment guards). Nothing beat the live settings with eaten re-basing.

**Data:** the owner's file (`Tekion_dataset_2_cleaned (3).xlsx` → `data/Tekion_dataset.xlsx`, 6,603 rows, 783 days,
Apr 2023 – Aug 2026), used as it is.
- **Veg dishes on non-veg days are cooked and logged for the whole headcount** (client MG = veg + non-veg). The
  weighed leftovers agree: 3.7% of cooked vs 4.2% on veg days. The earlier split (veg eaters only) came from
  computed quantities, not weighed ones, and is gone: `TekionLogic.split_veg_mg = False`, as Clario.
- Category numbers ("Veg Dry 2" = a second veg dry) dropped from the names.
- Short menus in Mar–Apr 2026 (3–5 veg dishes, bigger portions) are real.
- `dish_map`: 1,381 → 1,268 names.

**Test days:** Test 1–3 = 22 Jun – 31 Jul 2026 (258 dishes), used to choose. August 2026 (20 days, 165 dishes) is the
shadow set; it was also looked at on the old data.

**Settings:** Clario's (category offset, pseudo-Huber 5 g, 64/32, dropout 0.1, embedding 8, co-menu off, masking,
headcount bands 300 / 600 / 900, 5 averaged models, lr 0.003, batch 32, early stopping 5) with **re-basing on eaten**;
Tekion's features: weekday, dish, sub-category, category, day type, holiday type, **kind of day from the menu** (30 Nov,
owner: veg / non veg biryani / non veg curry, as Clario; in the app from the non-veg dropdown).

**Results** (pp only; 5 models, mean of seeds 42 / 7 / 123):

| Set | Within 5 g | Within ±10% |
|---|---|---|
| Test 1–3 | **222.3/258** (veg days 95.7/96, biryani days 48.0/54, curry days 78.7/108) | 213.7 |
| Test 3 walk-forward | 67.3/86 | 61.7 |
| August 2026 | **134.7/165** | 131.0 |
| Backtest (1 model, 2,807 dishes) | 2,028 | 1,748 |
| No model: 60-day median eaten | 219 / Aug 132 / backtest 2,031 | 204 / 125 / 1,788 |
| No model: category average | 139 / Aug 96 | 142 / 90 |

Not kept (1-model screen unless noted):
- the calendar, re-basing on cooked (212.3 vs 219.0) and no re-basing (191.3);
- day / holiday type off, kind of day from the menu or off (5 models 222.0), bands off (5 models 222.3) or
  700 / 850 / 1000, co-menu on (217.3);
- raw target (5 models 222.0), MSE, MAE, Huber (5 models 221.0);
- the PDF options (3 layers 223.3 with 5 models; shortage weight, L2, second dropout, batch norm 160.7, plateau,
  bias tilt, leaky_relu, elu);
- every setting (lr 0.005 with 5 models 221.7);
- 3 / 7 averaged models (222.3 = 222.3).

Real app, 31 Aug (1,000 heads, 800 non-veg): veg dishes planned for all 1,000 within 0–4 kg of what was eaten
(rice 85 vs 86.8 kg); Butter Chicken ordered 108 kg vs 101.9 eaten. Veg day 27 Aug: within 1–4 kg; rasam runs over.

**Still open for Tekion (data, not tuning):**
- **Curry days** are the weak spot (78.7/108 within 5 g vs veg days 95.7/96).
- **Non-veg vendor MG** in the app is below the kitchen's (31 Aug: 705 vs 750); the order still covered what was eaten.
- No run-out headcount (B11).

## Odessia in production (26 Nov 2026) — DONE

**Status: DONE (30 Nov).** PDF options on 27 Nov: none passed (leaky_relu 232.3 vs 230.0, bias tilt 229.3). Searched on its own data (structure, settings, calendar, 3 / 5 / 7 averaged models); nothing beat the live setup. Next work needs data (leftover weights), not tuning.

**Data:** `data/Odessia_Dataset.xlsx`, built from the **owner's cleaned file** (`Odessia_Dataset_cleaned.xlsx`,
Jun 2024 – Oct 2026). The owner's fixes are kept:
- desserts removed;
- the 220 g slips on dal / sambar fixed;
- **biryani 220 g since Jul 2026**;
- a `wastage_recorded` column (False from Jul 2025).

On top, each change on the `corrections` sheet:
- Days whose plan values sat on the wrong dishes dropped (A12, not guessed), including days where a single non-veg
  dish carried a dessert's or veg dish's value. Dropping only that row would have turned the day into a "veg day".
- Buttermilk rows removed, and one two-menu day.
- Koli sukka + non-veg dishes named dry / sukka → **Non Veg Dry** (billed 99 g). Every sundal → Veg Dry.
  Ambur / Malabar biryani stay Flavour Rice (owner).
- **Waste not recorded since Jul 2025:** eaten = cooked − the category's usual waste share from the weighed months
  (owner's choice; sheet `waste_shares`: rasam 14.5%, veg curry 12.8%, dal 8.8%, veg dry 8.4%, … bread 1.0%).

Size: 3,108 rows, 412 days. `dish_map`: 1,352 → 1,192 names (A4).

**Test days:** Test 1–3 = 10 days each, 20 Jul – 30 Sep 2026 (240 dishes), used to choose. **October 2026**
(10 days, 76 dishes) is the shadow test. October was also shown on the first data, so it is not pristine.

**Settings:** Clario's, with **re-basing on eaten** (`rebase: "eaten"`), kind of day from the menu (biryani falls on
Tue, Wed or Thu, so the weekday doesn't carry it), no day or holiday type, headcount bands 120 / 230 / 400 (the
vendor tiers), layers 64/32. Two searches with the rule fixed before they ran (on the first data, and on the owner's
file) found nothing better. 128/64 looked +4 only while the swapped rows were in.

**Results on the final data** (pp only; 5 models, mean of seeds 42 / 7 / 123 unless noted):

| Set | **Live** | No model: plan − usual waste | No model: 60-day median eaten |
|---|---|---|---|
| Test 1–3, within 5 g | **230.0/240** | 227 | 226 |
| Test 1–3, within ±10% | 228.7 | 229 | 227 |
| Test 3 walk-forward, within 5 g | 77.3/80 | — | — |
| October 2026, within 5 g | **67.7/76** | 67 | 63 |
| Backtest, months with waste weighed (Jan–Jun 2025, 1 model) | 319/775 | 350 | **387** |
| Backtest, months with waste imputed (Jul 2025 – Jul 2026, 1 model) | 807/1,074 | **860** | 843 |

The old settings (defaults, 1 model) scored 113/240 on the first data.

**Honest reading:** the model matches the kitchen's own plan on the test days. In the backtest both no-model
rules beat it. The owner chose the model (26 Nov). If waste starts being weighed again, re-test the rules.

**Still open for Odessia:**
- **Leftover weights since Jul 2025.** The imputed waste is an average, not what came back.
- **Non Veg Dry** has few rows (38). It is predicted ~100 g against 110–115 g eaten on its two test days.
- **Contract table vs the kitchen:** bread 50 g vs 60 g planned, veg dry 75 g vs 66 g. Biryani matches again
  (220 g) in the owner's file.
- About a quarter of the test dishes are names the model has never seen (sub-category fallback).

## Tessolve in production (30 Nov 2026) — DONE

**Status: DONE (30 Nov).** Live is the **simple rule, per dish** (owner's choice, "based on the item … its recent
grammage"), not a network.

**Data:** the owner's file (`Tessolve_Dataset.xlsx` → `data/Tessolve_Dataset.xlsx`, 2,815 rows, 373 days,
Jan 2025 – Jun 2026, all veg), used as it is except:
- boiled / red rice is its own category, **Healthy Rice** (owner: two rice boxes; ~27 g eaten vs ~126 g white rice);
- one dessert removed, and 29 Jan 2025 dropped (plan values on the wrong dishes).

`dish_map`: 671 → 536 names. `mg_bands` 300 / 550 / 650 (used by the network only).

**Test days:** Test 1–3 = 17 Apr – 29 May 2026 (238 dishes); June 2026 (22 days, 115 dishes) is the shadow set.

**How it plans** (`model: "rule"`, `rebase_days: 60`, `rule_dish_servings: 3`): each dish gets its category's median
eaten per head over the newest 60 days. Then it adds the dish's own usual gap to its category: the median, over its
last 3 servings, of what it ate minus its category's median that month. A dish with fewer than 3 servings gets the
category's level. Example: flavour rice ran at 161 g a head, and Bisibelebath + Boondi usually runs ~15 g above that,
so it gets ~176 g (it ate 180 and 183 g on the test days). The category rule alone would have planned 161 g.

**Results** (pp only):

| Option | Test 1–3 (238) | June (115) | Backtest Apr 2025 – Apr 2026 (1,980) |
|---|---|---|---|
| **Rule, per dish (live)** | **203** | **100** | 1,714 |
| Rule, category only, 60 days | 199 | 99 | **1,722** |
| Network: Clario's setup + eaten (search winner, 5 models) | 201.3 | 99.3 | 1,607 (1 model) |
| Network, 60-day window | 200.3 (1 model) | 98.0 | 1,665 |
| The kitchen's own plan | 188 | 100 | — |
| Old defaults (as served before) | 80.0 | 30.7 | — |

The network search tried everything in this guide and the PDF; nothing passed on top of Clario's setup. The rule
beat it over the past year because the 90-day window lags. In Feb 2026, for example, flavour rice ate 159 g, the network
planned 200 g and the rule 175 g. June was looked at for several options after the search.

Real app, 1 Jun 2026 (660 people): every dish within 0–7 g a head of what was eaten (white rice 125 vs 127 g, red rice
25 vs 28, chapathi 75 vs 73, mint pulao 160 vs 163).

**Still open:**
- "ghee jeera rice" and "jeera ghee rice" are two names for one dish; merging them helps the dish gap a little.

## Rippling in production (30 Nov 2026) — DONE

**Status: DONE (30 Nov).** Live on the **simple rule, category only, newest 30 days**, with **North and South
Veg Dry as two categories** (owner's choices).

**Data:** the owner's file (`Rippling_Dataset (1).xlsx` → `data/Rippling_Dataset.xlsx`, 2,742 rows, 380 days,
Sep 2024 – Oct 2026), 9 category moves. **Veg Dry is split by the dish** (owner: "depends on the item"): South =
names with poriyal, palya, thoran, podimas, kootu, usli, avial, coconut / mustard, Kerala / Chettinad / Andhra /
Mangalore styles, raw banana, yam, gourds…; the rest North (322 / 183 rows; the list of 301 dishes is on the dataset's
`veg_dry_sides` sheet: correct a dish there). A new Rippling file needs the same split (`scripts/rippling_veg_dry.py`). In the app the first box is North, the second South. There is a non-veg box every day. `dish_map`: 1,244 → 1,143 names.

**Test days:** Test 1–3 = 18 Aug – 30 Sep 2026 (233 dishes); October 2026 (21 days, 163 dishes) is the shadow set.

**Why a rule: Rippling eats what the kitchen cooks.** Waste is ~0%, so eaten follows the plan:

| Months | Non-veg curry planned | Eaten |
|---|---|---|
| Until Jan 2026 | 180 g | ~155 g |
| Apr–Jun 2026 | 265–270 g | ~230 g |
| From Aug 2026 | 200 g | 160–175 g |

Any memory of 60–90 days still counts the high months and over-plans after a cut. From 18 Aug, chicken curry ate
~167 g a head; the last 30 days said 179 g, the last 60–90 days 216 g (~22 kg too much a day for 500 people).

**How it plans** (`model: "rule"`, `rebase_days: 30`, `rule_dish_servings: 0`): each dish gets its category's
median eaten per head over the newest 30 days, by kind of day (biryani / curry / veg day, from the menu:
`RipplingLogic.meal_day_from_menu = True`). A kind with fewer than 5 rows in the 30 days (biryani days: ~4 a month) gets
the 30-day every-day level × its usual ratio over the last year (1 Dec; before, it fell back to the every-day level: biryani-day
flavour rice 89 g vs ~69 eaten, now 64 g). The day-type and holiday inputs on the screen do nothing under the rule.

**The menu's shape changes** (owner, 1 Dec: 2 flavour rice → 1, 1 veg dry → 2, non-veg twice → mostly once). The app has
optional second boxes for flavour rice, veg curry, dal and non-veg; a second dish gets its category's level. On 2-dish days each
dish was eaten a little less in the same month (dal 0.84, non veg curry 0.81, veg curry 0.88; veg dry ~1.0), but planning with that
share lowered the backtest (753 vs 764), so it is not used. Portion swings are what the 30-day window follows.

**Splitting a category between its dishes** (owner, 1 Dec: "1 veg dry ≈ the whole counter, 2 = a split by item"). The data
shows the split by item (two veg dry: ~53 + ~89 g; two curries 57 + 99 g), but a single veg dry ate 68 g, not 100–120 g: waste
is ~0%, so a single dish can only be eaten as far as it was cooked (80 g). A rule that plans the category's total and splits it by
item tied the live rule when used only on unusual menu shapes (99 / 90 / 786 vs 98 / 91 / 790) and lost when used every day
(769), so the owner kept the live rule. The usual two-dish veg-dry day is already split by item through the North and South
levels. Known gap: a South dish served alone ate 63 g; the live rule plans 52 g.

**Results** (pp only):

| Option | Test 1–3 (233) | October (163) | Backtest (1,753) |
|---|---|---|---|
| **Rule, 30 days, North / South veg dry, rare kinds of day kept (live, 1 Dec)** | **98** | **91** | **790** |
| Rule, 30 days, North / South veg dry (30 Nov) | 95 | 90 | 764 |
| Rule, 30 days, one veg-dry level | 100 | 80 | 741 |
| Network, 30-day window (5 models) | 95.7 | 81.3 | 669 (1 model) |
| Rule, 60 days | 78 | 45 | 747 |
| Rule, 30 days + dish gaps | 96–99 | 77–83 | 689–712 |
| The kitchen's own plan | 90 | 56 | — |
| Category average | 88 | 60 | — |
| Network search winner (elu, 90 days) | 69.7 | 45.7 | 597 |
| Old defaults (as served before) | 69.7 | 50.7 | — |

Every network setting was tried (the PDF checklist column). The best on the test days still lost to the kitchen's
plan. The network with a 30-day window failed only one check fixed before the search: Test 3 walk-forward within
±10%, 37.3 vs 39.7 of 78. October was looked at for several options after the search, so only a shadow trial
settles it.

The split lost 5 on the Aug–Sep tests (South ate 58 g there; the one level's 60 g was nearer than South's 50 g) and
won October (veg dry 20 vs 10/41) and the backtest, so the pre-set rule said no and the owner overruled. North ate
71–83 g a head a year, South 52–57 g.

Real app, 1 Oct 2026 (620 people): Chicken Chettinadu 180 g vs 174 eaten; rice 85 vs 85; Bhindi Do Pyaaza (North)
70 g vs 79; Chow Chow Palya (South) 50 g vs 44 (one level gave both 60 g).

**Still open for Rippling:**
- **No run-out data:** with waste ~0%, the data cannot show when food ran short, so the rule learns what was cooked.
- The data gaps (Jun–Jul 2025, Nov–Dec 2025, Feb–Mar 2026) are months with no rows.
