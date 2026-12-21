"""Compute every measured number for the worked-example walkthrough.

    python docs/customer/make_walkthrough_data.py IMAGE_DIR

Runs the snippet code on the two Figure 1 photos and writes
assets/walkthrough.json. The scene graphs and the plan are written by hand
(no VLM or LLM is called) and are marked "illustrative" in the output.
"""

import json
import sys
import types
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).parent
SNIP = HERE / "snippets"
image_dir = Path(sys.argv[1])

ns = {"TEXT_MODEL": "ALL_MINILM_L12_V2"}
exec((SNIP / "regions.py").read_text(), ns)
exec((SNIP / "query.py").read_text(), ns)

# Same model the database loads as ALL_MINILM_L12_V2 (mean pooling, normalised).
mini_tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L12-v2")
mini = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L12-v2").eval()


@torch.no_grad()
def text_vec(texts):
    x = mini_tok(texts, padding=True, truncation=True, return_tensors="pt")
    h = mini(**x).last_hidden_state
    m = x["attention_mask"].unsqueeze(-1).float()
    return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)


def head(v, n=4):
    return [round(float(t), 4) for t in v[:n]]


# ---- Illustrative inputs (what a VLM / LLM would produce; written by hand) ----
SCENE_GRAPHS = {
    "Car_on_Fire.jpg": {
        "objects": [
            {"id": 1, "phrase": "white pickup truck, parked", "attributes": {"color": "white", "type": "pickup", "state": "parked"}},
            {"id": 2, "phrase": "white pickup truck with roof light bar", "attributes": {"color": "white", "type": "pickup"}},
            {"id": 3, "phrase": "man in green shirt", "attributes": {"pose": "standing"}},
            {"id": 4, "phrase": "white sedan", "attributes": {"color": "white"}},
            {"id": 5, "phrase": "car engulfed in flames", "attributes": {"state": "burning"}},
            {"id": 6, "phrase": "black smoke plume", "attributes": {"color": "black"}},
            {"id": 7, "phrase": "two-lane highway", "attributes": {}},
        ],
        "relations": [
            {"subject": 3, "predicate": "standing next to", "object": 1},
            {"subject": 1, "predicate": "parked behind", "object": 5},
            {"subject": 6, "predicate": "rising from", "object": 5},
            {"subject": 5, "predicate": "on", "object": 7},
        ],
        "caption": "Two white pickup trucks are stopped on a forest highway while a car burns further down the road under a large smoke plume.",
    },
    "obersendling_10.jpg": {
        "objects": [
            {"id": 1, "phrase": "burnt-out dump truck", "attributes": {"state": "burnt", "color": "rust"}},
            {"id": 2, "phrase": "blue dump body", "attributes": {"color": "blue"}},
            {"id": 3, "phrase": "pile of white ash and debris", "attributes": {"color": "white"}},
            {"id": 4, "phrase": "spare tyre", "attributes": {}},
        ],
        "relations": [
            {"subject": 2, "predicate": "mounted on", "object": 1},
            {"subject": 3, "predicate": "lying in front of", "object": 1},
            {"subject": 4, "predicate": "leaning against", "object": 1},
        ],
        "caption": "A burnt-out dump truck with a blue body stands on a gravel lot beside debris.",
    },
}
PLAN = {"must": ["a white truck", "fire"], "must_not": [], "relations": [],
        "metadata": {}, "since_days": None, "op": "find"}
PLAN_REL = dict(PLAN, relations=[{"subject": "a white truck", "predicate": "next to", "object": "fire"}])

out = {"photos": [], "plan": PLAN, "plan_relation": PLAN_REL}
phrases = PLAN["must"]
P_sig = ns["embed_phrases"](phrases)
P_txt = text_vec(phrases)
out["phrase_vectors"] = {ph: {"siglip_head": head(P_sig[i]), "minilm_head": head(P_txt[i])}
                         for i, ph in enumerate(phrases)}
out["region_cos_min"] = round(ns["region_cos_min"](), 4)
out["logit_scale"] = round(float(ns["sig"].logit_scale.exp()), 3)
out["logit_bias"] = round(float(ns["sig"].logit_bias), 3)
out["object_cos"] = ns["OBJECT_COS"]
out["region_p"] = ns["REGION_P"]

owl, owl_proc = ns["owl"], ns["owl_proc"]
for name in ("Car_on_Fire.jpg", "obersendling_10.jpg"):
    img = Image.open(image_dir / name).convert("RGB")
    W, H = img.size

    # Funnel statistics: replay propose_regions' loop and count each outcome.
    with torch.no_grad():
        o = owl(**owl_proc(text=[["object"]], images=img, return_tensors="pt"))
    side = max(W, H)
    order = o.objectness_logits[0].argsort(descending=True).tolist()
    kept, small, dup, examined = [], 0, 0, 0
    for i in order:
        examined += 1
        cx, cy, w, h = (o.pred_boxes[0, i] * side).tolist()
        b = [max(0, cx - w / 2), max(0, cy - h / 2), min(W, cx + w / 2), min(H, cy + h / 2)]
        if (b[2] - b[0]) * (b[3] - b[1]) < 0.002 * W * H:
            small += 1; continue
        if any(ns["_iou"](b, k) > 0.5 for k in kept):
            dup += 1; continue
        kept.append(b)
        if len(kept) == 30:
            break
    obj_prob = torch.sigmoid(o.objectness_logits[0])

    boxes = ns["propose_regions"](img)
    R = ns["embed_regions"](img, boxes)
    cos = (R @ P_sig.T)
    prob = ns["phrase_probability"](cos).detach()
    regions = []
    for rid, b in enumerate(boxes):
        regions.append({
            "region_id": rid, "bbox": b,
            "kind": "whole frame" if rid == 0 else ("tile" if rid < 5 else f"proposal {rid - 4}"),
            "area_frac": round((b[2] - b[0]) * (b[3] - b[1]) / (W * H), 4),
            "embedding_head": head(R[rid]),
            "cos": {ph: round(float(cos[rid, j]), 4) for j, ph in enumerate(phrases)},
            "p": {ph: round(float(prob[rid, j]), 4) for j, ph in enumerate(phrases)},
        })

    g = SCENE_GRAPHS[name]
    O = text_vec([ob["phrase"] for ob in g["objects"]])
    objects = []
    for k, ob in enumerate(g["objects"]):
        objects.append(dict(ob, embedding_head=head(O[k]),
                            cos={ph: round(float(O[k] @ P_txt[j]), 4) for j, ph in enumerate(phrases)}))
    preds = text_vec([r["predicate"] for r in g["relations"]])
    nxt = text_vec(["next to"])[0]
    relations = [dict(r, predicate_embedding_head=head(preds[k]),
                      cos_to_next_to=round(float(preds[k] @ nxt), 4))
                 for k, r in enumerate(g["relations"])]

    out["photos"].append({
        "file": name, "width": W, "height": H,
        "funnel": {"candidates": len(order), "examined": examined, "skipped_small": small,
                   "skipped_overlap": dup, "kept": len(kept),
                   "objectness_of_last_kept": round(float(obj_prob[order[examined - 1]]), 4)},
        "regions": regions, "scene_graph": {"caption": g["caption"], "objects": objects,
                                            "relations": relations},
    })

sql, binds = ns["build_sql"](PLAN, 20)
sql_rel, binds_rel = ns["build_sql"](PLAN_REL, 20)
clean = lambda b: {k: (f"<vector of {len(v)} floats>" if hasattr(v, "typecode") else v) for k, v in b.items()}
out["sql"] = {"plain": sql, "plain_binds": clean(binds), "relation": sql_rel, "relation_binds": clean(binds_rel)}

(HERE / "assets" / "walkthrough.json").write_text(json.dumps(out, indent=1))
print("wrote assets/walkthrough.json")
