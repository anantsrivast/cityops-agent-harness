# Worksite Visual Q&A: Design

How to answer natural-language questions about worksites ("which site has a white
truck and fire?", "any workers without hard hats at site 12 today?", "how many
sites had smoke this week?") when the answers live in photos and camera frames.

> **The one-sentence version:** understand each image **once, when it arrives**,
> store what was found as **structured data next to the vectors**, and at question
> time combine **SQL filters + vector search + a check by a vision-language model**.
> Never rank images by one embedding similarity score and call that the answer.

---

## 0 · Why the obvious approach fails

The obvious approach: embed every image with CLIP, embed the question, return
the nearest image by cosine. We tested it on 8 public Wikimedia Commons images
using `tools/image_probe.py`. `Car_on_Fire` is the only image with a white truck
**and** visible fire. Two other images show burnt-out trucks with **no** fire.

| method | result |
|---|---|
| CLIP B/32, the question as the query, cosine | The two **no-fire** wrecks ranked 1st and 2nd. All 8 scores fell between 0.22 and 0.255, so the ranking is noise. |
| CLIP ViT-L/14-336 (bigger model) | **No better.** A truck that was mostly flames got P(large fire) = 0.14. |
| SigLIP2 + padding, tiles and contrasting prompts | Good at fire vs no fire (0.91/0.88 vs 0.04/0.05). |
| OWLv2 open-vocabulary detector | Clean split: fire scored **0** on every no-fire image. `Car_on_Fire` ranked 2nd overall. |
| **Every embedding model**, "white truck" | **Failed.** CLIP gave P(white truck) ≈ 0.95 to a yellow haul truck and an olive army truck. |

Three lessons drive the design:

1. **Raw cosine scores mean nothing on their own.** CLIP image-to-text cosine
   stays around 0.2–0.35 even for a good match. Only the order matters, and here
   the order was noise.
2. **Embeddings register concepts, not relationships.** They know "white" and
   "truck" are in the picture, but not that the *truck* is white. A burnt wreck
   looks "fire-related" even with no flames. Linking a colour or state to an
   object needs a model that looks at the object: a detector box plus an
   attribute check, or a vision-language model.
3. **"How much" needs location.** Every embedding model called `Car_on_Fire`
   "smoke only", because the plume fills far more of the frame than the flames.
   A detector measures fire by box area, so it avoids this.

---

## 1 · Architecture at a glance

```mermaid
flowchart LR
  subgraph ingest["INGEST (once per image)"]
    img["photo / camera frame<br/>+ site, camera, time, GPS"] --> det["detector<br/>boxes + labels"]
    det --> attr["attribute check per box<br/>colour, type, state"]
    img --> vlm["vision-language model<br/>fixed JSON schema"]
    img --> emb["image embedding<br/>(SigLIP2)"]
    vlm --> cap["caption embedding<br/>(in-DB 384-d model)"]
  end
  subgraph store["ORACLE"]
    t1[("SITE_IMAGE<br/>tags + vectors")]
    t2[("IMAGE_DETECTION<br/>one row per object")]
  end
  attr --> t2
  det --> t2
  vlm --> t1
  emb --> t1
  cap --> t1
  vlm -- "hazard found" --> alert["alert / review queue"]
  subgraph query["QUERY (per question)"]
    q["user question"] --> plan["plan the query<br/>filters + leftover text"]
    plan --> search["search_images<br/>SQL filters + VECTOR_DISTANCE"]
    search --> verify["verify_images<br/>vision-language model on top-k"]
    verify --> ans["answer + evidence<br/>image ids, boxes, times"]
  end
  t1 --> search
  t2 --> search
```

The expensive models run **once per image**, not once per question. That makes
queries cheap and consistent, and lets SQL aggregate over the results ("how many
sites…"), which no similarity search can do.

---

## 2 · Ingest: understand every image once

| step | model (start → mature) | output |
|---|---|---|
| **Detect** | OWLv2 (no training needed) → a YOLO-class detector **fine-tuned on your own labelled site photos** for a fixed set of labels | boxes: label, confidence, area fraction |
| **Attributes** | crop each box → colour classifier, or the vision-language model on the crop | `color=white`, `vehicle_type=pickup`, `state=burning` |
| **Describe** | vision-language model (Claude, or a local one via Ollama) filling a **fixed JSON schema** | `fire_severity`, `smoke`, `ppe_violations`, `activity`, caption |
| **Embed** | SigLIP2 for the image; the in-database ONNX text model (`embed.py`) for the caption | vectors for open-ended search |

Fixed schema, not free text. Example:

```json
{
  "fire_severity": "none | smoke | small | large",
  "vehicles": [{"type": "pickup", "color": "white", "box_id": 3}],
  "workers": 4,
  "ppe_violations": [{"worker_box_id": 7, "missing": ["hard_hat"]}],
  "activity": "excavation",
  "caption": "Two white pickups parked on a road; a car burns further down with a large smoke plume."
}
```

Start with a **fixed label list** (fire, smoke, truck, excavator, crane, worker,
hard hat, hi-vis, barrier, …). A detector fine-tuned on a few hundred of *your*
labelled site photos will beat any general model on these labels. It is also
the single biggest accuracy gain available.

---

## 3 · Storage: structured data next to the vectors

This is the same hybrid SQL + vector pattern as `CITY_INSPECTION_FINDING` in
notebook 01: relational filters and `VECTOR_DISTANCE` in one query.

```sql
CREATE TABLE SITE_IMAGE (
  image_id          VARCHAR2(64) PRIMARY KEY,
  site_id           VARCHAR2(64) NOT NULL,
  camera_id         VARCHAR2(64),
  captured_at       TIMESTAMP NOT NULL,
  uri               VARCHAR2(1000) NOT NULL,
  fire_severity     VARCHAR2(8),        -- none | smoke | small | large
  smoke             NUMBER(1),
  ppe_violations    NUMBER,
  caption           CLOB,
  analysis          JSON,               -- full schema output
  image_embedding   VECTOR(1152),       -- SigLIP2 so400m
  caption_embedding VECTOR(384),        -- in-DB ONNX model
  pipeline_version  VARCHAR2(32)        -- which models produced this row
);

CREATE TABLE IMAGE_DETECTION (
  image_id    VARCHAR2(64) REFERENCES SITE_IMAGE,
  label       VARCHAR2(32),             -- truck, fire, worker, ...
  color       VARCHAR2(16),
  attributes  JSON,
  confidence  NUMBER,
  bbox        JSON,                     -- [x0, y0, x1, y1]
  area_frac   NUMBER
);
```

"White truck and fire" becomes a **join**, the exact link embeddings can't make:

```sql
SELECT i.image_id, i.site_id, i.captured_at
FROM   SITE_IMAGE i
WHERE  i.fire_severity IN ('small', 'large')
AND    EXISTS (SELECT 1 FROM IMAGE_DETECTION d
               WHERE d.image_id = i.image_id
               AND   d.label = 'truck' AND d.color = 'white'
               AND   d.confidence >= :truck_threshold)
ORDER  BY i.captured_at DESC;
```

Store `pipeline_version` on every row, so images can be **re-processed** when
a better model or a new attribute arrives.

---

## 4 · Query time: an agent with three tools

1. **Plan the query.** An LLM turns the question into structured filters plus
   leftover free text, against the known schema:
   `"white truck and fire at site 7 this week"` →
   `{detections: [{label: truck, color: white}], fire_severity: [small, large], site_id: 7, since: -7d, leftover: ""}`.
2. **`search_images(filters, leftover, k)`.** One SQL query: tag and detection
   filters, then `ORDER BY VECTOR_DISTANCE(caption_embedding, :q)` on the
   leftover text when there is any.
3. **`verify_images(image_ids, question)`.** Sends the top-k images and the
   user's **exact question** to a vision-language model. It returns
   `{match: yes|no|unsure, evidence, box}` per image. This catches what the tags
   didn't anticipate, and it handles comparisons.
4. **Answer with evidence.** Image ids, crops and timestamps, plus a confidence
   level. Say "no match" instead of returning the nearest image.

| question type | example | handled by |
|---|---|---|
| filter / lookup | "white truck and fire" | SQL on detections and tags → verify |
| count / trend | "sites with smoke this week" | **SQL only**; no model at query time |
| comparison | "which one has more fire?" | detector `area_frac`, or the vision-language model comparing them side by side |
| open-ended / new | "anything unusual near the crane?" | caption + image vector search → verify |
| time | "when did smoke start at site 7?" | time series over `SITE_IMAGE` tags |

```mermaid
flowchart TD
  q["question"] --> p{"does the schema<br/>cover it?"}
  p -- "fully" --> sql["SQL on tags + detections"]
  p -- "partly" --> hyb["SQL filters + vector search<br/>on leftover text"]
  p -- "not at all" --> vec["vector search only<br/>(caption + image)"]
  sql --> v["verify top-k with the<br/>vision-language model"]
  hyb --> v
  vec --> v
  v --> a["answer + evidence"]
  hyb -. "log the gap" .-> gap[("schema-gap log")]
  vec -. "log the gap" .-> gap
```

---

## 5 · Close the loop

- **Schema-gap log.** Every question answered through the open-ended or verify
  path, because the tags didn't cover it, gets logged with the attribute it
  needed. When an attribute keeps coming up ("cranes operating near power
  lines"), add it to the ingest schema and re-process images. This is the same
  "promote what repeats" idea as `HARNESS_WORKFLOW` in notebook 01.
- **Alert at ingest.** Fire, smoke and missing PPE should raise an alert or
  join a review queue **when the image arrives**. Questions are for
  investigating, not for detecting. Nobody should find a fire by asking about it.
- **Human feedback.** A reviewer confirming or rejecting an alert or answer is
  a labelled example. Feed it back into detector fine-tuning and the
  per-label thresholds.

---

## 6 · Evaluation: this decides which models to use

Model choice is an empirical question. Our 8-image test overturned the
"use a bigger CLIP" intuition.

| what | how | metric |
|---|---|---|
| detection | ~200 of your site photos with true labels | precision / recall **per label**; pick each label's confidence threshold here |
| attributes | crops with a known colour or type | accuracy per attribute |
| retrieval | ~50 question → correct-image sets | recall@k |
| verify | the same, after verify | precision; how often it says "unsure" |
| end to end | question → answer | answer accuracy, latency, cost per question |

Run them as Langfuse experiments with the existing evals harness
(`src/cityops_harness/evals.py`, notebook 04 pattern).

---

## 7 · Decisions that shape the build

| question | why it matters |
|---|---|
| Inspector phone photos, or fixed cameras / video? Volume per day? | Video means sampling frames and tracking changes. Volume sets ingest cost and whether a cloud vision-language model is affordable on every image. |
| Can images leave the network? | Cloud vision-language model (Claude) vs local (Ollama: `qwen2.5vl`, `llava`). Local is cheaper per image, but less accurate on fine details. |
| Is labelled data available? | Decides whether to start with OWLv2 (no training) or go straight to a fine-tuned detector. |
| Latency target; is alerting in scope? | Verify adds a vision-language model call per candidate at query time. Alerting makes ingest latency matter. |

---

## Appendix: reproducing the experiment

```bash
pip install -e '.[vision]'
python tools/image_probe.py fire.jpg smoke.jpg --models clip-b32,clip-l14,siglip2,owlv2
```

The script prints one table per method. Compare the probability and detection
columns across images, not the raw cosine.
