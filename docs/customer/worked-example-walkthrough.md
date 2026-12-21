# Worked example, step by step: “Which photo has a white truck and fire?”

This walks one question through the whole system and shows **exactly what is stored in each table** and **what each step computes**. It complements section 3 of `Worksite-Visual-QA-Design.docx`; the code is in `snippets/`.

Every value is labelled. **[measured]** values come from running the snippet code on the two photos (`make_walkthrough_data.py`). Text similarities use `all-MiniLM-L12-v2`, the same model the database loads as `ALL_MINILM_L12_V2`. **[illustrative]** values stand in for model calls that were not made (the VLM scene graph, the LLM plan, the VLM verdict) or for metadata a real system would supply; they were written by hand from what is visible in the photos.

## 0. The two photos

| image_id | File | Size (px) | What it shows |
|---|---|---|---|
| img-A | `Car_on_Fire.jpg` | 960×637 | Two white pickups stopped on a highway; a car burning further down the road |
| img-B | `obersendling_10.jpg` | 960×720 | A burnt-out dump truck with a blue body; no fire |

Correct answer: **img-A**. Whole-image CLIP ranked img-B first (cosine 0.255 vs 0.247).

---

## Part 1: Ingest (once per photo, before anyone asks)

`ingest()` in `store.py` runs four steps per photo and writes four tables. Shown in full for img-A, then only the differences for img-B.

### Step 1.1: one row in `IMAGE`

| Column | img-A | img-B | Source |
|---|---|---|---|
| image_id | `img-A` | `img-B` | caller |
| captured_at | `2026-12-01 14:32:00` | `2026-12-01 09:10:00` | camera **[illustrative]** |
| uri | `s3://site-photos/img-A.jpg` | `s3://site-photos/img-B.jpg` | storage **[illustrative]** |
| metadata | `{"site": "S-07", "camera": "inspector phone"}` | `{"site": "S-12", "camera": "inspector phone"}` | source system **[illustrative]** |
| caption | Two white pickup trucks are stopped on a forest highway while a car burns further down the road under a large smoke plume. | A burnt-out dump truck with a blue body stands on a gravel lot beside debris. | VLM, step 1.4 **[illustrative]** |
| pipeline_version | `v1` | `v1` | constant |

### Step 1.2: propose regions (no labels)

`propose_regions()` asks OWLv2 for its class-agnostic boxes. Each of the 3,600 patches of the 960×960 input predicts one box and an objectness score. The loop walks them from the most to the least object-like:

|  | img-A | img-B |
|---|---|---|
| Candidate boxes (one per patch) | 3600 | 3600 |
| Examined before 30 were kept | 56 | 46 |
| Skipped: smaller than 0.2% of the photo | 20 | 8 |
| Skipped: overlaps a kept box by > 50% IoU | 6 | 8 |
| Kept (proposals) | 30 | 30 |
| Objectness probability of the 30th box kept | 0.0759 | 0.0573 |
| + whole frame + 4 tiles = regions stored | 35 | 35 |

**[measured]** Only 56 (img-A) and 46 (img-B) of the 3,600 candidates are ever looked at: the loop stops once 30 are kept, and everything below ranks lower.

### Step 1.3: one row per region in `IMAGE_REGION`

Each region is cropped and embedded by SigLIP2 on its own. Every row of img-A **[measured]**:

<details><summary>All 35 rows for img-A</summary>

| region_id | Kind | bbox [x0, y0, x1, y1] | area_frac | embedding (first 4 of 1152) |
|---|---|---|---|---|
| 0 | whole frame | `[0, 0, 960, 637]` | 1.0000 | `[+0.0009, -0.0209, -0.0115, +0.0183, … ] (1152 floats)` |
| 1 | tile | `[0, 0, 480, 318]` | 0.2496 | `[+0.0093, -0.0111, -0.0296, +0.0015, … ] (1152 floats)` |
| 2 | tile | `[0, 318, 480, 637]` | 0.2504 | `[+0.0049, -0.0035, -0.0120, -0.0047, … ] (1152 floats)` |
| 3 | tile | `[480, 0, 960, 318]` | 0.2496 | `[+0.0060, -0.0146, -0.0200, +0.0037, … ] (1152 floats)` |
| 4 | tile | `[480, 318, 960, 637]` | 0.2504 | `[+0.0018, -0.0131, -0.0240, +0.0179, … ] (1152 floats)` |
| 5 | proposal 1 | `[59, 458, 88, 516]` | 0.0028 | `[+0.0130, -0.0201, +0.0059, -0.0095, … ] (1152 floats)` |
| 6 | proposal 2 | `[63, 345, 333, 621]` | 0.1219 | `[+0.0110, +0.0177, -0.0154, -0.0207, … ] (1152 floats)` |
| 7 | proposal 3 | `[445, 482, 563, 565]` | 0.0160 | `[+0.0028, -0.0390, -0.0369, -0.0098, … ] (1152 floats)` |
| 8 | proposal 4 | `[111, 442, 218, 636]` | 0.0339 | `[+0.0167, +0.0020, +0.0036, -0.0134, … ] (1152 floats)` |
| 9 | proposal 5 | `[0, 339, 117, 637]` | 0.0570 | `[+0.0189, +0.0008, -0.0123, -0.0107, … ] (1152 floats)` |
| 10 | proposal 6 | `[207, 5, 604, 552]` | 0.3551 | `[+0.0012, -0.0097, -0.0252, +0.0198, … ] (1152 floats)` |
| 11 | proposal 7 | `[291, 425, 363, 551]` | 0.0148 | `[+0.0193, -0.0082, -0.0387, -0.0017, … ] (1152 floats)` |
| 12 | proposal 8 | `[300, 424, 363, 464]` | 0.0041 | `[+0.0067, +0.0015, -0.0152, -0.0113, … ] (1152 floats)` |
| 13 | proposal 9 | `[86, 376, 169, 637]` | 0.0354 | `[+0.0230, -0.0132, +0.0020, -0.0243, … ] (1152 floats)` |
| 14 | proposal 10 | `[371, 454, 433, 555]` | 0.0102 | `[-0.0054, -0.0057, -0.0049, +0.0029, … ] (1152 floats)` |
| 15 | proposal 11 | `[0, 2, 945, 637]` | 0.9813 | `[+0.0001, -0.0150, -0.0109, +0.0153, … ] (1152 floats)` |
| 16 | proposal 12 | `[320, 431, 570, 568]` | 0.0560 | `[-0.0013, -0.0240, -0.0341, +0.0065, … ] (1152 floats)` |
| 17 | proposal 13 | `[177, 449, 325, 614]` | 0.0399 | `[-0.0097, -0.0014, -0.0316, -0.0166, … ] (1152 floats)` |
| 18 | proposal 14 | `[666, 505, 691, 636]` | 0.0054 | `[+0.0135, +0.0004, +0.0028, -0.0198, … ] (1152 floats)` |
| 19 | proposal 15 | `[533, 467, 577, 549]` | 0.0059 | `[-0.0024, -0.0035, -0.0115, -0.0110, … ] (1152 floats)` |
| 20 | proposal 16 | `[202, 457, 300, 502]` | 0.0072 | `[-0.0267, -0.0007, -0.0158, +0.0041, … ] (1152 floats)` |
| 21 | proposal 17 | `[345, 496, 376, 558]` | 0.0031 | `[+0.0053, -0.0123, +0.0102, -0.0035, … ] (1152 floats)` |
| 22 | proposal 18 | `[0, 187, 23, 294]` | 0.0040 | `[-0.0082, -0.0060, -0.0016, -0.0150, … ] (1152 floats)` |
| 23 | proposal 19 | `[307, 460, 339, 544]` | 0.0044 | `[+0.0022, +0.0083, -0.0160, -0.0083, … ] (1152 floats)` |
| 24 | proposal 20 | `[382, 450, 427, 481]` | 0.0023 | `[+0.0162, -0.0189, +0.0000, -0.0072, … ] (1152 floats)` |
| 25 | proposal 21 | `[325, 495, 353, 558]` | 0.0029 | `[+0.0074, +0.0000, +0.0026, -0.0095, … ] (1152 floats)` |
| 26 | proposal 22 | `[0, 549, 88, 597]` | 0.0069 | `[+0.0044, -0.0091, -0.0084, -0.0315, … ] (1152 floats)` |
| 27 | proposal 23 | `[0, 8, 333, 633]` | 0.3403 | `[+0.0027, +0.0116, -0.0063, +0.0069, … ] (1152 floats)` |
| 28 | proposal 24 | `[66, 349, 305, 502]` | 0.0598 | `[+0.0196, +0.0170, -0.0120, -0.0237, … ] (1152 floats)` |
| 29 | proposal 25 | `[91, 538, 122, 637]` | 0.0050 | `[+0.0010, -0.0058, -0.0062, -0.0142, … ] (1152 floats)` |
| 30 | proposal 26 | `[114, 511, 169, 586]` | 0.0067 | `[+0.0133, -0.0062, +0.0141, -0.0071, … ] (1152 floats)` |
| 31 | proposal 27 | `[93, 410, 169, 515]` | 0.0130 | `[+0.0137, -0.0092, +0.0086, -0.0087, … ] (1152 floats)` |
| 32 | proposal 28 | `[324, 554, 533, 571]` | 0.0058 | `[+0.0142, -0.0116, -0.0088, -0.0235, … ] (1152 floats)` |
| 33 | proposal 29 | `[449, 505, 544, 556]` | 0.0079 | `[-0.0109, -0.0172, -0.0210, -0.0136, … ] (1152 floats)` |
| 34 | proposal 30 | `[9, 440, 217, 632]` | 0.0653 | `[+0.0176, -0.0014, +0.0015, -0.0116, … ] (1152 floats)` |

</details>

Two rows matter for this question. Region 9 (`[0, 339, 117, 637]`) is the white pickup at the left edge. Region 33 (`[449, 505, 544, 556]`, 0.8% of the frame) is the burning car. Nobody told the system what either one is: they are just boxes with vectors.

### Step 1.4: the scene graph into `IMAGE_OBJECT` and `IMAGE_RELATION`

`describe()` sends the photo to the VLM with the open-vocabulary prompt. The reply below is **[illustrative]** (no VLM was called); the embeddings computed from it are **[measured]**.

VLM reply for img-A:
```json
{
 "objects": [
  {
   "id": 1,
   "phrase": "white pickup truck, parked",
   "attributes": {
    "color": "white",
    "type": "pickup",
    "state": "parked"
   }
  },
  {
   "id": 2,
   "phrase": "white pickup truck with roof light bar",
   "attributes": {
    "color": "white",
    "type": "pickup"
   }
  },
  {
   "id": 3,
   "phrase": "man in green shirt",
   "attributes": {
    "pose": "standing"
   }
  },
  {
   "id": 4,
   "phrase": "white sedan",
   "attributes": {
    "color": "white"
   }
  },
  {
   "id": 5,
   "phrase": "car engulfed in flames",
   "attributes": {
    "state": "burning"
   }
  },
  {
   "id": 6,
   "phrase": "black smoke plume",
   "attributes": {
    "color": "black"
   }
  },
  {
   "id": 7,
   "phrase": "two-lane highway",
   "attributes": {}
  }
 ],
 "relations": [
  {
   "subject": 3,
   "predicate": "standing next to",
   "object": 1
  },
  {
   "subject": 1,
   "predicate": "parked behind",
   "object": 5
  },
  {
   "subject": 6,
   "predicate": "rising from",
   "object": 5
  },
  {
   "subject": 5,
   "predicate": "on",
   "object": 7
  }
 ],
 "caption": "Two white pickup trucks are stopped on a forest highway while a car burns further down the road under a large smoke plume."
}
```

`IMAGE_OBJECT` rows for img-A (`phrase_embedding` is computed in the database by `VECTOR_EMBEDDING(ALL_MINILM_L12_V2 USING phrase AS data)`):

| image_id | object_id | phrase | attributes | phrase_embedding (first 4 of 384) |
|---|---|---|---|---|
| img-A | 1 | white pickup truck, parked | `{"color": "white", "type": "pickup", "state": "parked"}` | `[+0.0504, +0.0501, -0.0539, +0.0485, … ] (384 floats)` |
| img-A | 2 | white pickup truck with roof light bar | `{"color": "white", "type": "pickup"}` | `[+0.0038, +0.0477, -0.0413, +0.0397, … ] (384 floats)` |
| img-A | 3 | man in green shirt | `{"pose": "standing"}` | `[+0.0280, +0.0365, +0.0520, -0.0307, … ] (384 floats)` |
| img-A | 4 | white sedan | `{"color": "white"}` | `[+0.0167, +0.0892, -0.0258, +0.0020, … ] (384 floats)` |
| img-A | 5 | car engulfed in flames | `{"state": "burning"}` | `[+0.0086, +0.0542, -0.0229, +0.0849, … ] (384 floats)` |
| img-A | 6 | black smoke plume | `{"color": "black"}` | `[+0.0410, +0.0452, -0.0496, -0.0067, … ] (384 floats)` |
| img-A | 7 | two-lane highway | `{}` | `[+0.0819, +0.0110, -0.0795, +0.0414, … ] (384 floats)` |

`IMAGE_RELATION` rows for img-A:

| image_id | subject_id | predicate | object_id | predicate_embedding (first 4 of 384) |
|---|---|---|---|---|
| img-A | 3 | standing next to | 1 | `[-0.0833, +0.0718, -0.0392, +0.0052, … ] (384 floats)` |
| img-A | 1 | parked behind | 5 | `[+0.0887, +0.1422, -0.0853, +0.0528, … ] (384 floats)` |
| img-A | 6 | rising from | 5 | `[-0.0692, +0.0098, +0.0166, +0.0243, … ] (384 floats)` |
| img-A | 5 | on | 7 | `[-0.0113, -0.0071, -0.0541, +0.0509, … ] (384 floats)` |

### img-B, briefly

Same four steps. `IMAGE` gets one row, `IMAGE_REGION` 35 rows **[measured]**, and the scene graph **[illustrative]** gives:

| object_id | phrase | attributes |
|---|---|---|
| 1 | burnt-out dump truck | `{"state": "burnt", "color": "rust"}` |
| 2 | blue dump body | `{"color": "blue"}` |
| 3 | pile of white ash and debris | `{"color": "white"}` |
| 4 | spare tyre | `{}` |

| subject_id | predicate | object_id |
|---|---|---|
| 2 | mounted on | 1 |
| 3 | lying in front of | 1 |
| 4 | leaning against | 1 |

<details><summary>All 35 IMAGE_REGION rows for img-B</summary>

| region_id | Kind | bbox [x0, y0, x1, y1] | area_frac | embedding (first 4 of 1152) |
|---|---|---|---|---|
| 0 | whole frame | `[0, 0, 960, 720]` | 1.0000 | `[-0.0004, +0.0089, -0.0684, -0.0211, … ] (1152 floats)` |
| 1 | tile | `[0, 0, 480, 360]` | 0.2500 | `[+0.0118, -0.0060, -0.0399, -0.0263, … ] (1152 floats)` |
| 2 | tile | `[0, 360, 480, 720]` | 0.2500 | `[-0.0166, +0.0061, -0.0683, +0.0044, … ] (1152 floats)` |
| 3 | tile | `[480, 0, 960, 360]` | 0.2500 | `[-0.0014, +0.0091, -0.0780, -0.0281, … ] (1152 floats)` |
| 4 | tile | `[480, 360, 960, 720]` | 0.2500 | `[-0.0046, +0.0176, -0.0568, +0.0087, … ] (1152 floats)` |
| 5 | proposal 1 | `[105, 10, 797, 601]` | 0.5917 | `[-0.0044, +0.0002, -0.0568, -0.0226, … ] (1152 floats)` |
| 6 | proposal 2 | `[100, 127, 366, 449]` | 0.1239 | `[-0.0051, +0.0096, -0.0662, -0.0162, … ] (1152 floats)` |
| 7 | proposal 3 | `[0, 278, 53, 342]` | 0.0049 | `[-0.0026, +0.0075, -0.0049, -0.0023, … ] (1152 floats)` |
| 8 | proposal 4 | `[804, 469, 960, 524]` | 0.0124 | `[-0.0013, -0.0050, -0.0217, -0.0099, … ] (1152 floats)` |
| 9 | proposal 5 | `[196, 344, 276, 437]` | 0.0108 | `[-0.0232, -0.0017, -0.0365, -0.0114, … ] (1152 floats)` |
| 10 | proposal 6 | `[248, 402, 289, 475]` | 0.0043 | `[-0.0139, -0.0162, -0.0296, -0.0084, … ] (1152 floats)` |
| 11 | proposal 7 | `[360, 445, 425, 545]` | 0.0094 | `[-0.0326, -0.0132, -0.0256, -0.0342, … ] (1152 floats)` |
| 12 | proposal 8 | `[245, 372, 462, 536]` | 0.0515 | `[-0.0134, +0.0019, -0.0750, -0.0171, … ] (1152 floats)` |
| 13 | proposal 9 | `[117, 129, 347, 187]` | 0.0193 | `[+0.0158, +0.0049, -0.0057, -0.0227, … ] (1152 floats)` |
| 14 | proposal 10 | `[444, 9, 523, 47]` | 0.0043 | `[-0.0195, -0.0042, -0.0235, -0.0438, … ] (1152 floats)` |
| 15 | proposal 11 | `[349, 22, 799, 446]` | 0.2760 | `[-0.0083, +0.0108, -0.0729, -0.0087, … ] (1152 floats)` |
| 16 | proposal 12 | `[121, 326, 194, 430]` | 0.0110 | `[-0.0231, -0.0096, -0.0344, -0.0283, … ] (1152 floats)` |
| 17 | proposal 13 | `[397, 499, 508, 617]` | 0.0189 | `[-0.0069, -0.0134, -0.0416, -0.0012, … ] (1152 floats)` |
| 18 | proposal 14 | `[117, 300, 277, 445]` | 0.0336 | `[-0.0239, +0.0073, -0.0695, +0.0139, … ] (1152 floats)` |
| 19 | proposal 15 | `[516, 429, 657, 607]` | 0.0363 | `[-0.0145, -0.0032, -0.0524, -0.0080, … ] (1152 floats)` |
| 20 | proposal 16 | `[128, 398, 227, 443]` | 0.0064 | `[-0.0190, +0.0057, -0.0462, -0.0039, … ] (1152 floats)` |
| 21 | proposal 17 | `[367, 459, 405, 531]` | 0.0040 | `[-0.0033, -0.0066, -0.0121, +0.0054, … ] (1152 floats)` |
| 22 | proposal 18 | `[936, 119, 958, 240]` | 0.0039 | `[-0.0078, -0.0026, +0.0049, -0.0213, … ] (1152 floats)` |
| 23 | proposal 19 | `[354, 363, 419, 407]` | 0.0041 | `[-0.0166, -0.0202, -0.0170, -0.0480, … ] (1152 floats)` |
| 24 | proposal 20 | `[637, 488, 787, 584]` | 0.0208 | `[-0.0196, +0.0072, -0.0431, -0.0201, … ] (1152 floats)` |
| 25 | proposal 21 | `[637, 451, 770, 525]` | 0.0142 | `[-0.0240, +0.0014, -0.0415, -0.0265, … ] (1152 floats)` |
| 26 | proposal 22 | `[583, 291, 807, 430]` | 0.0450 | `[-0.0209, +0.0052, -0.0606, -0.0285, … ] (1152 floats)` |
| 27 | proposal 23 | `[390, 422, 463, 533]` | 0.0117 | `[-0.0322, -0.0040, -0.0369, -0.0045, … ] (1152 floats)` |
| 28 | proposal 24 | `[257, 386, 327, 475]` | 0.0090 | `[-0.0216, -0.0133, -0.0409, -0.0255, … ] (1152 floats)` |
| 29 | proposal 25 | `[604, 377, 798, 434]` | 0.0160 | `[+0.0045, +0.0017, -0.0348, -0.0292, … ] (1152 floats)` |
| 30 | proposal 26 | `[600, 377, 805, 574]` | 0.0584 | `[-0.0134, -0.0017, -0.0510, -0.0233, … ] (1152 floats)` |
| 31 | proposal 27 | `[322, 410, 412, 509]` | 0.0129 | `[-0.0326, -0.0143, -0.0289, -0.0469, … ] (1152 floats)` |
| 32 | proposal 28 | `[811, 200, 827, 451]` | 0.0058 | `[+0.0040, -0.0002, -0.0148, -0.0033, … ] (1152 floats)` |
| 33 | proposal 29 | `[6, 339, 957, 719]` | 0.5228 | `[-0.0126, +0.0068, -0.0604, -0.0012, … ] (1152 floats)` |
| 34 | proposal 30 | `[441, 8, 718, 62]` | 0.0216 | `[-0.0059, +0.0110, -0.0218, -0.0238, … ] (1152 floats)` |

</details>

After ingest the tables hold, for these two photos:

| Table | Rows |
|---|---|
| IMAGE | 2 |
| IMAGE_REGION | 70 |
| IMAGE_OBJECT | 11 |
| IMAGE_RELATION | 7 |

---

## Part 2: The question arrives

### Step 2.1: plan (LLM, text only)

`answer()` sends `PLAN_PROMPT` plus the question to a text-only LLM. Its reply **[illustrative]**:
```json
{
 "must": [
  "a white truck",
  "fire"
 ],
 "must_not": [],
 "relations": [],
 "metadata": {},
 "since_days": null,
 "op": "find"
}
```

One phrase per object; no relation, because the question only says “and”.

### Step 2.2: embed the phrases

Each phrase is embedded twice **[measured]**: by SigLIP2 (to compare with region crops) and, inside the database, by MiniLM (to compare with scene-graph phrases).

| Phrase | SigLIP2 vector (first 4 of 1152) | MiniLM vector (first 4 of 384) |
|---|---|---|
| “a white truck” | `[+0.0053, +0.0146, +0.0061, +0.0095, … ] (1152 floats)` | `[+0.0463, +0.0203, -0.0354, +0.0106, … ] (384 floats)` |
| “fire” | `[-0.0011, -0.0126, +0.0049, -0.0100, … ] (1152 floats)` | `[+0.0039, +0.0511, -0.0314, +0.0780, … ] (384 floats)` |

### Step 2.3: turn the probability cut-off into a cosine cut-off

SigLIP2 turns a cosine into a probability with p = sigmoid(cos × 109.894 + (-15.933)). `region_cos_min()` inverts that for `REGION_P = 0.01` **[measured]**:

> cos_min = (logit(0.01) − bias) / scale = (-4.595 − (-15.933)) / 109.894 = **0.1032**

So the SQL can compare raw cosines: a region “matches” a phrase when its cosine ≥ 0.1032. A scene-graph object matches when its text cosine ≥ `OBJECT_COS` = 0.6.

### Step 2.4: the SQL that runs

`build_sql()` generates this for the plan above **[measured]**. Binds: `{"rmin": 0.10316755315256489, "omin": 0.6, "v0": "<vector of 1152 floats>", "p0": "a white truck", "v1": "<vector of 1152 floats>", "p1": "fire"}`.
```sql
WITH scored AS (
                SELECT i.image_id, i.uri, i.captured_at, (SELECT MAX(1 - VECTOR_DISTANCE(r.embedding, :v0, COSINE))
                         FROM image_region r WHERE r.image_id = i.image_id) AS r0,
                        (SELECT MAX(1 - VECTOR_DISTANCE(o.phrase_embedding, VECTOR_EMBEDDING(ALL_MINILM_L12_V2 USING :p0 AS data), COSINE))
                         FROM image_object o WHERE o.image_id = i.image_id) AS o0, (SELECT MAX(1 - VECTOR_DISTANCE(r.embedding, :v1, COSINE))
                         FROM image_region r WHERE r.image_id = i.image_id) AS r1,
                        (SELECT MAX(1 - VECTOR_DISTANCE(o.phrase_embedding, VECTOR_EMBEDDING(ALL_MINILM_L12_V2 USING :p1 AS data), COSINE))
                         FROM image_object o WHERE o.image_id = i.image_id) AS o1
                FROM image i WHERE 1 = 1)
              SELECT image_id, uri FROM scored
              WHERE (NVL(r0, -1) >= :rmin OR NVL(o0, -1) >= :omin) AND (NVL(r1, -1) >= :rmin OR NVL(o1, -1) >= :omin)
              ORDER BY LEAST(NVL(r0, -1), NVL(r1, -1)) DESC FETCH FIRST 20 ROWS ONLY
```

For every photo, the `scored` block computes four numbers: `r0`/`r1` = best region cosine for phrase 0/1, `o0`/`o1` = best scene-graph object cosine for phrase 0/1.

### Step 2.5: what the SQL computes, photo by photo

**Region side.** The top 3 regions per phrase per photo **[measured]**:

| Photo | Phrase | Top 3 regions |
|---|---|---|
| img-A | “a white truck” | region 9 (proposal 5): cos 0.1115, p 0.0247<br>region 28 (proposal 24): cos 0.0918, p 0.0029<br>region 17 (proposal 13): cos 0.0897, p 0.0023 |
| img-A | “fire” | region 33 (proposal 29): cos 0.1260, p 0.1105<br>region 19 (proposal 15): cos 0.1186, p 0.0520<br>region 1 (tile): cos 0.1121, p 0.0262 |
| img-B | “a white truck” | region 9 (proposal 5): cos 0.1043, p 0.0113<br>region 5 (proposal 1): cos 0.1022, p 0.0090<br>region 0 (whole frame): cos 0.1021, p 0.0089 |
| img-B | “fire” | region 8 (proposal 4): cos 0.1017, p 0.0085<br>region 2 (tile): cos 0.0913, p 0.0027<br>region 33 (proposal 29): cos 0.0886, p 0.0020 |

**Scene-graph side.** Text cosine between each phrase and each stored object phrase (object phrases **[illustrative]**, cosines **[measured]**):

| Photo | object_id | phrase | cos to “a white truck” | cos to “fire” |
|---|---|---|---|---|
| img-A | 1 | white pickup truck, parked | 0.8159 ✔ | 0.1366 |
| img-A | 2 | white pickup truck with roof light bar | 0.7544 ✔ | 0.1727 |
| img-A | 3 | man in green shirt | 0.0641 | 0.0717 |
| img-A | 4 | white sedan | 0.6229 ✔ | 0.2299 |
| img-A | 5 | car engulfed in flames | 0.2793 | 0.4773 |
| img-A | 6 | black smoke plume | 0.1408 | 0.4414 |
| img-A | 7 | two-lane highway | 0.2959 | 0.1094 |
| img-B | 1 | burnt-out dump truck | 0.5362 | 0.3401 |
| img-B | 2 | blue dump body | 0.2053 | 0.2084 |
| img-B | 3 | pile of white ash and debris | 0.3163 | 0.2217 |
| img-B | 4 | spare tyre | 0.2861 | 0.1330 |

Watch the false friend: “white sedan” in img-A scores 0.6229 against “a white truck”, above 0.6. Text similarity treats a white car as close to a white truck. It changes nothing here, because img-A also has real white trucks, but it is exactly the kind of error the VLM verification in step 2.6 exists to catch.

**Putting it together.** A phrase is satisfied when `r ≥ 0.1032` **or** `o ≥ 0.6`. Both phrases must be satisfied. Rank = the weaker region score:

| Photo | r0 | o0 | “white truck” ok? | r1 | o1 | “fire” ok? | rank = LEAST(r0, r1) | Result |
|---|---|---|---|---|---|---|---|---|
| img-A | 0.1115 | 0.8159 | yes | 0.1260 | 0.4773 | yes | 0.1115 | **passes** |
| img-B | 0.1043 | 0.5362 | yes | 0.1017 | 0.3401 | no | 0.1017 | excluded |

img-B fails on “fire”: its best region (region 8) has cosine 0.1017, below 0.1032, and no stored object reads as fire. img-A's region 33, the burning car, clears the bar. Note that the scene-graph side alone would not have found the fire either: “car engulfed in flames” scores 0.4773 against “fire”, under 0.6. The region index carried this question.

**Be honest about the margin.** img-B misses the “fire” cut-off by 0.0015 in cosine (p = 0.0085 against 0.01), and img-A clears the “white truck” cut-off by only 0.0083. The cut-off is a coarse, recall-oriented gate, not the decision. What decides is the ranking (img-A is ahead on its weaker phrase, 0.1115 vs 0.1017) and, above all, verification in the next step. If img-B had slipped through, the VLM would reject it.

### Step 2.6: verify (VLM, looks at the photo again)

Surviving photos: img-A. For each, `answer()` sends the image file and this exact text to the VLM:
```text
Question: "Which photo has a white truck and fire?". Does this image satisfy it? Reply JSON: {"match": "yes|no|unsure", "evidence": "..."}
```
Reply **[illustrative]**:
```json
{"match": "yes", "evidence": "Two white pickup trucks in the foreground on the left; a car is burning on the road ahead."}
```
The verifier never reads `IMAGE_OBJECT` or `IMAGE_RELATION`. It judges the pixels, so a mistake made at ingest cannot confirm itself.

### Step 2.7: answer

**img-A**, with region 9 (`[0, 339, 117, 637]`) and region 33 (`[449, 505, 544, 556]`) as evidence boxes. If no photo had survived step 2.5 or 2.6, the answer would be “no match”.

---

## Part 3: The same question with a relation: “white truck **next to** fire”

The plan gains a relation **[illustrative]**:
```json
[
 {
  "subject": "a white truck",
  "predicate": "next to",
  "object": "fire"
 }
]
```

`build_sql()` adds one `EXISTS` filter to the `WHERE` clause of `scored` (full SQL in `assets/walkthrough.json`):
```sql
EXISTS (
            SELECT 1 FROM image_relation rel
            JOIN image_object s ON s.image_id = rel.image_id AND s.object_id = rel.subject_id
            JOIN image_object o ON o.image_id = rel.image_id AND o.object_id = rel.object_id
            WHERE rel.image_id = i.image_id
              AND 1 - VECTOR_DISTANCE(s.phrase_embedding, VECTOR_EMBEDDING(ALL_MINILM_L12_V2 USING :rs0 AS data), COSINE) >= :omin
              AND 1 - VECTOR_DISTANCE(o.phrase_embedding, VECTOR_EMBEDDING(ALL_MINILM_L12_V2 USING :ro0 AS data), COSINE) >= :omin
              AND 1 - VECTOR_DISTANCE(rel.predicate_embedding, VECTOR_EMBEDDING(ALL_MINILM_L12_V2 USING :rp0 AS data), COSINE) >= :omin)
```

A stored relation satisfies it only if all three of its parts clear `OBJECT_COS` = 0.6. Checking img-A's four relations (relations **[illustrative]**, cosines **[measured]**):

| Stored relation | subject vs “a white truck” | object vs “fire” | predicate vs “next to” | Satisfies? |
|---|---|---|---|---|
| man in green shirt —standing next to→ white pickup truck, parked | 0.0641 | 0.1366 | 0.6070 | no |
| white pickup truck, parked —parked behind→ car engulfed in flames | 0.8159 | 0.4773 | 0.4491 | no |
| black smoke plume —rising from→ car engulfed in flames | 0.1408 | 0.4773 | 0.2941 | no |
| car engulfed in flames —on→ two-lane highway | 0.2793 | 0.1094 | 0.2971 | no |

**No relation qualifies, so img-A would be excluded, even though it is the right answer.** Two things fail. First, “car engulfed in flames” is not close enough to “fire” in plain text similarity. Second, the VLM described the layout as “parked behind”, which is not close to “next to”. Relation matching by text similarity with one global cut-off is brittle. Two remedies, both generic: (1) match a relation's subject and object by either index, so the flame **region** can stand in for the object phrase; (2) derive spatial relations (near, left of, above) from the region boxes instead of the VLM's wording, and keep VLM relations for actions (operating, carrying). The current snippet does neither; this is the next thing to build and measure.

---

## Summary: who touched what

| Step | Who | Reads | Writes / returns |
|---|---|---|---|
| 1.1–1.4 Ingest | OWLv2, SigLIP2, VLM, in-DB MiniLM | the photo | IMAGE, IMAGE_REGION, IMAGE_OBJECT, IMAGE_RELATION rows |
| 2.1 Plan | LLM (text only) | the question | phrases (+ relations) |
| 2.2–2.5 Search | SQL (no model; phrase vectors bound in) | the four tables | ranked image_ids |
| 2.6 Verify | VLM | the photo again + the question | yes / no + evidence |
| 2.7 Answer | application | verified ids + region boxes | answer with evidence, or “no match” |

