"""Render docs/customer/worked-example-walkthrough.md from assets/walkthrough.json.

    python docs/customer/make_walkthrough_data.py IMAGE_DIR   # measures (slow)
    python docs/customer/build_walkthrough_md.py              # renders (fast)
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).parent
D = json.loads((HERE / "assets" / "walkthrough.json").read_text())
A, B = D["photos"]
IDS = {"Car_on_Fire.jpg": "img-A", "obersendling_10.jpg": "img-B"}
PH = D["plan"]["must"]                       # ["a white truck", "fire"]
RMIN, OMIN, RP = D["region_cos_min"], D["object_cos"], D["region_p"]
MEAS, ILLU = "**[measured]**", "**[illustrative]**"
out = []
w = out.append


def vec(head, dim):
    return "[" + ", ".join(f"{v:+.4f}" for v in head) + f", … ] ({dim} floats)"


def table(header, rows):
    w("| " + " | ".join(header) + " |")
    w("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        w("| " + " | ".join(str(c) for c in r) + " |")
    w("")


def best(photo, ph):
    return max(photo["regions"], key=lambda r: r["cos"][ph])


def best_obj(photo, ph):
    return max(photo["scene_graph"]["objects"], key=lambda o: o["cos"][ph])


# --------------------------------------------------------------------------- #
w("# Worked example, step by step: “Which photo has a white truck and fire?”")
w("")
w("This walks one question through the whole system and shows **exactly what is stored in "
  "each table** and **what each step computes**. It complements section 3 of "
  "`Worksite-Visual-QA-Design.docx`; the code is in `snippets/`.")
w("")
w(f"Every value is labelled. {MEAS} values come from running the snippet code on the two "
  "photos (`make_walkthrough_data.py`). Text similarities use `all-MiniLM-L12-v2`, the "
  f"same model the database loads as `ALL_MINILM_L12_V2`. {ILLU} values stand in for model "
  "calls that were not made (the VLM scene graph, the LLM plan, the VLM verdict) or for "
  "metadata a real system would supply; they were written by hand from what is visible in "
  "the photos.")
w("")
w("## 0. The two photos")
w("")
table(["image_id", "File", "Size (px)", "What it shows"],
      [["img-A", "`Car_on_Fire.jpg`", f"{A['width']}×{A['height']}", "Two white pickups stopped on a highway; a car burning further down the road"],
       ["img-B", "`obersendling_10.jpg`", f"{B['width']}×{B['height']}", "A burnt-out dump truck with a blue body; no fire"]])
w("Correct answer: **img-A**. Whole-image CLIP ranked img-B first (cosine 0.255 vs 0.247).")
w("")

# --------------------------------------------------------------------------- #
w("---")
w("")
w("## Part 1: Ingest (once per photo, before anyone asks)")
w("")
w("`ingest()` in `store.py` runs four steps per photo and writes four tables. Shown in full for "
  "img-A, then only the differences for img-B.")
w("")
w("### Step 1.1: one row in `IMAGE`")
w("")
table(["Column", "img-A", "img-B", "Source"],
      [["image_id", "`img-A`", "`img-B`", "caller"],
       ["captured_at", "`2026-12-01 14:32:00`", "`2026-12-01 09:10:00`", f"camera {ILLU}"],
       ["uri", "`s3://site-photos/img-A.jpg`", "`s3://site-photos/img-B.jpg`", f"storage {ILLU}"],
       ["metadata", '`{"site": "S-07", "camera": "inspector phone"}`', '`{"site": "S-12", "camera": "inspector phone"}`', f"source system {ILLU}"],
       ["caption", A["scene_graph"]["caption"], B["scene_graph"]["caption"], f"VLM, step 1.4 {ILLU}"],
       ["pipeline_version", "`v1`", "`v1`", "constant"]])

w("### Step 1.2: propose regions (no labels)")
w("")
w("`propose_regions()` asks OWLv2 for its class-agnostic boxes. Each of the 3,600 patches of the "
  "960×960 input predicts one box and an objectness score. The loop walks them from the most to "
  "the least object-like:")
w("")
fa, fb = A["funnel"], B["funnel"]
table(["", "img-A", "img-B"],
      [["Candidate boxes (one per patch)", fa["candidates"], fb["candidates"]],
       ["Examined before 30 were kept", fa["examined"], fb["examined"]],
       ["Skipped: smaller than 0.2% of the photo", fa["skipped_small"], fb["skipped_small"]],
       ["Skipped: overlaps a kept box by > 50% IoU", fa["skipped_overlap"], fb["skipped_overlap"]],
       ["Kept (proposals)", fa["kept"], fb["kept"]],
       ["Objectness probability of the 30th box kept", fa["objectness_of_last_kept"], fb["objectness_of_last_kept"]],
       ["+ whole frame + 4 tiles = regions stored", len(A["regions"]), len(B["regions"])]])
w(f"{MEAS} Only {fa['examined']} (img-A) and {fb['examined']} (img-B) of the 3,600 candidates "
  "are ever looked at: the loop stops once 30 are kept, and everything below ranks lower.")
w("")

def region_rows(photo):
    return [[r["region_id"], r["kind"], f"`{r['bbox']}`", f"{r['area_frac']:.4f}",
             f"`{vec(r['embedding_head'], 1152)}`"] for r in photo["regions"]]

w("### Step 1.3: one row per region in `IMAGE_REGION`")
w("")
w(f"Each region is cropped and embedded by SigLIP2 on its own. Every row of img-A {MEAS}:")
w("")
w("<details><summary>All 35 rows for img-A</summary>")
w("")
table(["region_id", "Kind", "bbox [x0, y0, x1, y1]", "area_frac", "embedding (first 4 of 1152)"], region_rows(A))
w("</details>")
w("")
ba_t, ba_f = best(A, PH[0]), best(A, PH[1])
w(f"Two rows matter for this question. Region {ba_t['region_id']} (`{ba_t['bbox']}`) is the white "
  f"pickup at the left edge. Region {ba_f['region_id']} (`{ba_f['bbox']}`, "
  f"{ba_f['area_frac']*100:.1f}% of the frame) is the burning car. Nobody told the system what "
  "either one is: they are just boxes with vectors.")
w("")

w("### Step 1.4: the scene graph into `IMAGE_OBJECT` and `IMAGE_RELATION`")
w("")
w(f"`describe()` sends the photo to the VLM with the open-vocabulary prompt. The reply below is "
  f"{ILLU} (no VLM was called); the embeddings computed from it are {MEAS}.")
w("")
def sg_json(photo):
    g = photo["scene_graph"]
    return json.dumps({"objects": [{k: o[k] for k in ("id", "phrase", "attributes")} for o in g["objects"]],
                       "relations": [{k: r[k] for k in ("subject", "predicate", "object")} for r in g["relations"]],
                       "caption": g["caption"]}, indent=1, ensure_ascii=False)
w("VLM reply for img-A:")
w("```json"); w(sg_json(A)); w("```"); w("")
w("`IMAGE_OBJECT` rows for img-A (`phrase_embedding` is computed in the database by "
  "`VECTOR_EMBEDDING(ALL_MINILM_L12_V2 USING phrase AS data)`):")
w("")
table(["image_id", "object_id", "phrase", "attributes", "phrase_embedding (first 4 of 384)"],
      [["img-A", o["id"], o["phrase"], f"`{json.dumps(o['attributes'])}`", f"`{vec(o['embedding_head'], 384)}`"]
       for o in A["scene_graph"]["objects"]])
w("`IMAGE_RELATION` rows for img-A:")
w("")
table(["image_id", "subject_id", "predicate", "object_id", "predicate_embedding (first 4 of 384)"],
      [["img-A", r["subject"], r["predicate"], r["object"], f"`{vec(r['predicate_embedding_head'], 384)}`"]
       for r in A["scene_graph"]["relations"]])

w("### img-B, briefly")
w("")
w(f"Same four steps. `IMAGE` gets one row, `IMAGE_REGION` {len(B['regions'])} rows {MEAS}, and "
  f"the scene graph {ILLU} gives:")
w("")
table(["object_id", "phrase", "attributes"],
      [[o["id"], o["phrase"], f"`{json.dumps(o['attributes'])}`"] for o in B["scene_graph"]["objects"]])
table(["subject_id", "predicate", "object_id"],
      [[r["subject"], r["predicate"], r["object"]] for r in B["scene_graph"]["relations"]])
w("<details><summary>All 35 IMAGE_REGION rows for img-B</summary>")
w("")
table(["region_id", "Kind", "bbox [x0, y0, x1, y1]", "area_frac", "embedding (first 4 of 1152)"], region_rows(B))
w("</details>")
w("")
w("After ingest the tables hold, for these two photos:")
w("")
table(["Table", "Rows"],
      [["IMAGE", 2],
       ["IMAGE_REGION", len(A["regions"]) + len(B["regions"])],
       ["IMAGE_OBJECT", len(A["scene_graph"]["objects"]) + len(B["scene_graph"]["objects"])],
       ["IMAGE_RELATION", len(A["scene_graph"]["relations"]) + len(B["scene_graph"]["relations"])]])

# --------------------------------------------------------------------------- #
w("---")
w("")
w("## Part 2: The question arrives")
w("")
w("### Step 2.1: plan (LLM, text only)")
w("")
w(f"`answer()` sends `PLAN_PROMPT` plus the question to a text-only LLM. Its reply {ILLU}:")
w("```json"); w(json.dumps(D["plan"], indent=1)); w("```"); w("")
w("One phrase per object; no relation, because the question only says “and”.")
w("")
w("### Step 2.2: embed the phrases")
w("")
w(f"Each phrase is embedded twice {MEAS}: by SigLIP2 (to compare with region crops) and, inside "
  "the database, by MiniLM (to compare with scene-graph phrases).")
w("")
table(["Phrase", "SigLIP2 vector (first 4 of 1152)", "MiniLM vector (first 4 of 384)"],
      [[f"“{p}”", f"`{vec(D['phrase_vectors'][p]['siglip_head'], 1152)}`",
        f"`{vec(D['phrase_vectors'][p]['minilm_head'], 384)}`"] for p in PH])

w("### Step 2.3: turn the probability cut-off into a cosine cut-off")
w("")
logit = math.log(RP / (1 - RP))
w(f"SigLIP2 turns a cosine into a probability with p = sigmoid(cos × {D['logit_scale']} + "
  f"({D['logit_bias']})). `region_cos_min()` inverts that for `REGION_P = {RP}` {MEAS}:")
w("")
w(f"> cos_min = (logit({RP}) − bias) / scale = ({logit:.3f} − ({D['logit_bias']})) / "
  f"{D['logit_scale']} = **{RMIN}**")
w("")
w(f"So the SQL can compare raw cosines: a region “matches” a phrase when its cosine ≥ {RMIN}. "
  f"A scene-graph object matches when its text cosine ≥ `OBJECT_COS` = {OMIN}.")
w("")
w("### Step 2.4: the SQL that runs")
w("")
w(f"`build_sql()` generates this for the plan above {MEAS}. Binds: "
  f"`{json.dumps(D['sql']['plain_binds'])}`.")
w("```sql"); w(D["sql"]["plain"].strip()); w("```"); w("")
w("For every photo, the `scored` block computes four numbers: `r0`/`r1` = best region cosine for "
  "phrase 0/1, `o0`/`o1` = best scene-graph object cosine for phrase 0/1.")
w("")

w("### Step 2.5: what the SQL computes, photo by photo")
w("")
w(f"**Region side.** The top 3 regions per phrase per photo {MEAS}:")
w("")
rows = []
for photo in (A, B):
    for ph in PH:
        top = sorted(photo["regions"], key=lambda r: -r["cos"][ph])[:3]
        rows.append([IDS[photo["file"]], f"“{ph}”",
                     "<br>".join(f"region {r['region_id']} ({r['kind']}): cos {r['cos'][ph]:.4f}, p {r['p'][ph]:.4f}" for r in top)])
table(["Photo", "Phrase", "Top 3 regions"], rows)

w(f"**Scene-graph side.** Text cosine between each phrase and each stored object phrase "
  f"(object phrases {ILLU}, cosines {MEAS}):")
w("")
rows = []
for photo in (A, B):
    for o in photo["scene_graph"]["objects"]:
        rows.append([IDS[photo["file"]], o["id"], o["phrase"]] +
                    [f"{o['cos'][ph]:.4f}" + (" ✔" if o["cos"][ph] >= OMIN else "") for ph in PH])
table(["Photo", "object_id", "phrase"] + [f"cos to “{p}”" for p in PH], rows)

_false = [(IDS[p["file"]], o["phrase"], o["cos"][PH[0]]) for p in (A, B) for o in p["scene_graph"]["objects"]
          if o["cos"][PH[0]] >= OMIN and "truck" not in o["phrase"]]
if _false:
    w("Watch the false friend: " + "; ".join(f"“{ph}” in {i} scores {c:.4f} against “a white truck”"
      for i, ph, c in _false) + f", above {OMIN}. Text similarity treats a white car as close to a "
      "white truck. It changes nothing here, because img-A also has real white trucks, but it is "
      "exactly the kind of error the VLM verification in step 2.6 exists to catch.")
    w("")
w(f"**Putting it together.** A phrase is satisfied when `r ≥ {RMIN}` **or** `o ≥ {OMIN}`. "
  "Both phrases must be satisfied. Rank = the weaker region score:")
w("")
rows, survivors = [], []
for photo in (A, B):
    r = [best(photo, ph)["cos"][ph] for ph in PH]
    o = [best_obj(photo, ph)["cos"][ph] for ph in PH]
    ok = [r[i] >= RMIN or o[i] >= OMIN for i in range(2)]
    passed = all(ok)
    if passed:
        survivors.append(IDS[photo["file"]])
    rows.append([IDS[photo["file"]], f"{r[0]:.4f}", f"{o[0]:.4f}", "yes" if ok[0] else "no",
                 f"{r[1]:.4f}", f"{o[1]:.4f}", "yes" if ok[1] else "no",
                 f"{min(r):.4f}", "**passes**" if passed else "excluded"])
table(["Photo", "r0", "o0", "“white truck” ok?", "r1", "o1", "“fire” ok?", "rank = LEAST(r0, r1)", "Result"], rows)
fa_r = best(A, PH[1]); fb_r = best(B, PH[1])
w(f"img-B fails on “fire”: its best region (region {fb_r['region_id']}) has cosine "
  f"{fb_r['cos'][PH[1]]:.4f}, below {RMIN}, and no stored object reads as fire. img-A's region "
  f"{fa_r['region_id']}, the burning car, clears the bar. "
  + ("Note that the scene-graph side alone would not have found the fire either: “car engulfed "
     f"in flames” scores {best_obj(A, PH[1])['cos'][PH[1]]:.4f} against “fire”, under {OMIN}. "
     "The region index carried this question." if best_obj(A, PH[1])["cos"][PH[1]] < OMIN else ""))
w("")

w(f"**Be honest about the margin.** img-B misses the “fire” cut-off by "
  f"{RMIN - fb_r['cos'][PH[1]]:.4f} in cosine (p = {fb_r['p'][PH[1]]:.4f} against {RP}), and img-A "
  f"clears the “white truck” cut-off by only {best(A, PH[0])['cos'][PH[0]] - RMIN:.4f}. The cut-off is a "
  "coarse, recall-oriented gate, not the decision. What decides is the ranking (img-A is ahead "
  f"on its weaker phrase, {min(best(A, p)['cos'][p] for p in PH):.4f} vs "
  f"{min(best(B, p)['cos'][p] for p in PH):.4f}) and, above all, verification in the next step. "
  "If img-B had slipped through, the VLM would reject it.")
w("")
w("### Step 2.6: verify (VLM, looks at the photo again)")
w("")
w(f"Surviving photos: {', '.join(survivors) or 'none'}. For each, `answer()` sends the image file "
  "and this exact text to the VLM:")
w("```text")
w('Question: "Which photo has a white truck and fire?". Does this image satisfy it? Reply JSON: '
  '{"match": "yes|no|unsure", "evidence": "..."}')
w("```")
w(f"Reply {ILLU}:")
w("```json")
w('{"match": "yes", "evidence": "Two white pickup trucks in the foreground on the left; a car is burning on the road ahead."}')
w("```")
w("The verifier never reads `IMAGE_OBJECT` or `IMAGE_RELATION`. It judges the pixels, so a "
  "mistake made at ingest cannot confirm itself.")
w("")
w("### Step 2.7: answer")
w("")
w(f"**img-A**, with region {ba_t['region_id']} (`{ba_t['bbox']}`) and region {ba_f['region_id']} "
  f"(`{ba_f['bbox']}`) as evidence boxes. If no photo had survived step 2.5 or 2.6, the answer "
  "would be “no match”.")
w("")

# --------------------------------------------------------------------------- #
w("---")
w("")
w("## Part 3: The same question with a relation: “white truck **next to** fire”")
w("")
w(f"The plan gains a relation {ILLU}:")
w("```json"); w(json.dumps(D["plan_relation"]["relations"], indent=1)); w("```"); w("")
w("`build_sql()` adds one `EXISTS` filter to the `WHERE` clause of `scored` (full SQL in "
  "`assets/walkthrough.json`):")
rel_sql = D["sql"]["relation"]
_end = rel_sql.index(">= :omin)", rel_sql.index(":rp0")) + len(">= :omin)")
frag = rel_sql[rel_sql.index("EXISTS ("): _end]
w("```sql"); w(frag.strip()); w("```"); w("")
w(f"A stored relation satisfies it only if all three of its parts clear `OBJECT_COS` = {OMIN}. "
  f"Checking img-A's four relations (relations {ILLU}, cosines {MEAS}):")
w("")
objs = {o["id"]: o for o in A["scene_graph"]["objects"]}
rows, any_pass = [], False
for r in A["scene_graph"]["relations"]:
    s, o = objs[r["subject"]], objs[r["object"]]
    cs, co, cp = s["cos"][PH[0]], o["cos"][PH[1]], r["cos_to_next_to"]
    ok = cs >= OMIN and co >= OMIN and cp >= OMIN
    any_pass |= ok
    rows.append([f"{s['phrase']} —{r['predicate']}→ {o['phrase']}", f"{cs:.4f}", f"{co:.4f}", f"{cp:.4f}",
                 "**yes**" if ok else "no"])
table(["Stored relation", "subject vs “a white truck”", "object vs “fire”", "predicate vs “next to”", "Satisfies?"], rows)
if any_pass:
    w("img-A passes the relation check and goes on to verification as before.")
else:
    w("**No relation qualifies, so img-A would be excluded, even though it is the right answer.** "
      "Two things fail. First, “car engulfed in flames” is not close enough to “fire” in plain "
      "text similarity. Second, the VLM described the layout as “parked behind”, which is not "
      "close to “next to”. Relation matching by text similarity with one global cut-off is "
      "brittle. Two remedies, both generic: (1) match a relation's subject and object by either "
      "index, so the flame **region** can stand in for the object phrase; (2) derive spatial "
      "relations (near, left of, above) from the region boxes instead of the VLM's wording, and "
      "keep VLM relations for actions (operating, carrying). The current snippet does neither; "
      "this is the next thing to build and measure.")
w("")

# --------------------------------------------------------------------------- #
w("---")
w("")
w("## Summary: who touched what")
w("")
table(["Step", "Who", "Reads", "Writes / returns"],
      [["1.1–1.4 Ingest", "OWLv2, SigLIP2, VLM, in-DB MiniLM", "the photo", "IMAGE, IMAGE_REGION, IMAGE_OBJECT, IMAGE_RELATION rows"],
       ["2.1 Plan", "LLM (text only)", "the question", "phrases (+ relations)"],
       ["2.2–2.5 Search", "SQL (no model; phrase vectors bound in)", "the four tables", "ranked image_ids"],
       ["2.6 Verify", "VLM", "the photo again + the question", "yes / no + evidence"],
       ["2.7 Answer", "application", "verified ids + region boxes", "answer with evidence, or “no match”"]])

(HERE / "worked-example-walkthrough.md").write_text("\n".join(out) + "\n")
print("wrote worked-example-walkthrough.md")
