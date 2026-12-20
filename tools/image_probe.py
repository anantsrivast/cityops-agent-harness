"""Compare ways of asking "which image has a white truck and a fire?".

Usage:
    pip install -e '.[vision]'
    python tools/image_probe.py fire.jpg smoke.jpg [more.jpg ...]
    python tools/image_probe.py *.jpg --models clip-b32,clip-l14,siglip2,owlv2

Approaches (one table row per image each):
  baseline  CLIP B/32, default preprocessing (resize + CENTER CROP), the raw
            question as the query, raw cosine. Reproduces the original setup.
  <model>   Same embedding model, but:
              - image padded to a square (nothing cropped away) plus a 2x2
                tile grid, scores max-pooled over the crops, so a small
                fire in a corner still counts;
              - the question split into attributes, each scored as zero-shot
                classification against contrasting prompts (softmax over
                prompts), instead of one raw cosine.
  owlv2     Open-vocabulary detector: best box score per query and the
            share of the frame covered by fire boxes (a rough severity).

The raw cosine is only meaningful as a ranking. The probability columns are
what you should compare across images.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

try:
    import pandas as pd
    import torch
    from PIL import Image, ImageOps
    from transformers import (
        AutoModel,
        AutoProcessor,
        Owlv2ForObjectDetection,
        Owlv2Processor,
    )
except ImportError as exc:  # pragma: no cover - guidance for a missing extra
    sys.exit(f"{exc}\nInstall the vision extra first:  pip install -e '.[vision]'")

ORIGINAL_QUERY = "which one has a white truck and fire"

# Each attribute is a small zero-shot classification problem. The first label
# is the "positive" class we report.
FIRE_PROMPTS = {
    "large_fire": "a photo of a large fire with bright orange flames",
    "smoke_only": "a photo of light smoke, no flames",
    "no_fire": "a photo with no fire and no smoke",
}
TRUCK_PROMPTS = {
    "white_truck": "a photo of a white truck",
    "no_white_truck": "a photo with no white truck",
}

EMBED_MODELS = {
    "clip-b32": "openai/clip-vit-base-patch32",
    "clip-l14": "openai/clip-vit-large-patch14-336",
    "siglip2": "google/siglip2-so400m-patch14-384",
}
OWL_MODEL = "google/owlv2-base-patch16-ensemble"
OWL_QUERIES = ["fire", "flames", "smoke", "white truck"]
OWL_THRESHOLD = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def pad_square(img: Image.Image, fill=(0, 0, 0)) -> Image.Image:
    """Letterbox to a square so the processor's centre crop removes nothing."""
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=fill)


def crops(img: Image.Image) -> list[Image.Image]:
    """Full padded frame + a 2x2 grid (each tile padded to square)."""
    w, h = img.size
    out = [pad_square(img)]
    for top in (0, h // 2):
        for left in (0, w // 2):
            tile = img.crop((left, top, left + w // 2, top + h // 2))
            out.append(pad_square(tile))
    return out


def _as_tensor(out) -> torch.Tensor:
    """transformers<5 returns the projected embedding; >=5 wraps it in
    an output object whose pooler_output holds the projected embedding."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


# --------------------------------------------------------------------------- #
# Dual-encoder (CLIP / SigLIP) scoring
# --------------------------------------------------------------------------- #
@dataclass
class DualEncoder:
    name: str
    model: object
    processor: object
    is_siglip: bool

    @classmethod
    def load(cls, key: str) -> "DualEncoder":
        repo = EMBED_MODELS[key]
        print(f"loading {key} ({repo}) on {DEVICE} ...", file=sys.stderr)
        model = AutoModel.from_pretrained(repo).to(DEVICE).eval()
        processor = AutoProcessor.from_pretrained(repo)
        return cls(key, model, processor, is_siglip="siglip" in repo)

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt").to(DEVICE)
        feats = _as_tensor(self.model.get_image_features(**inputs))
        return torch.nn.functional.normalize(feats, dim=-1)

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> torch.Tensor:
        # SigLIP was trained with max_length=64 padding; CLIP just pads to batch.
        kwargs = (
            {"padding": "max_length", "max_length": 64}
            if self.is_siglip
            else {"padding": True}
        )
        inputs = self.processor(text=texts, return_tensors="pt", **kwargs).to(DEVICE)
        feats = _as_tensor(self.model.get_text_features(**inputs))
        return torch.nn.functional.normalize(feats, dim=-1)

    @property
    def scale(self) -> float:
        return float(self.model.logit_scale.detach().exp())

    def classify(self, img_crops: torch.Tensor, prompts: dict[str, str]) -> dict:
        """Softmax over prompts per crop, then pool over crops.

        Positive classes take the max over crops (fire in any tile counts).
        "no_*" classes take the min: the image has no fire only if no crop
        has fire. Pooling cosines before the softmax would let an empty tile
        of sky win the "no fire" prompt for every image.
        """
        text = self.embed_texts(list(prompts.values()))
        probs = torch.softmax((img_crops @ text.T) * self.scale, dim=-1)  # (crops, prompts)
        out = {}
        for i, key in enumerate(prompts):
            col = probs[:, i]
            out[key] = float(col.min() if key.startswith("no_") else col.max())
        return out


def baseline_row(enc: DualEncoder, img: Image.Image) -> dict:
    """The original setup: default centre crop, raw question, raw cosine."""
    img_vec = enc.embed_images([img])
    txt_vec = enc.embed_texts([ORIGINAL_QUERY])
    return {"cosine(question)": float(img_vec @ txt_vec.T)}


def improved_row(enc: DualEncoder, img: Image.Image) -> dict:
    vecs = enc.embed_images(crops(img))
    fire = enc.classify(vecs, FIRE_PROMPTS)
    truck = enc.classify(vecs, TRUCK_PROMPTS)
    return {
        "P(white_truck)": truck["white_truck"],
        "P(large_fire)": fire["large_fire"],
        "P(smoke_only)": fire["smoke_only"],
        "P(no_fire)": fire["no_fire"],
        # Both attributes must hold, so multiply rather than average.
        "score(truck AND fire)": truck["white_truck"] * fire["large_fire"],
    }


# --------------------------------------------------------------------------- #
# OWLv2 detection
# --------------------------------------------------------------------------- #
class Owl:
    def __init__(self) -> None:
        print(f"loading owlv2 ({OWL_MODEL}) on {DEVICE} ...", file=sys.stderr)
        self.processor = Owlv2Processor.from_pretrained(OWL_MODEL)
        self.model = Owlv2ForObjectDetection.from_pretrained(OWL_MODEL).to(DEVICE).eval()

    @torch.no_grad()
    def row(self, img: Image.Image) -> dict:
        inputs = self.processor(
            text=[OWL_QUERIES], images=img, return_tensors="pt"
        ).to(DEVICE)
        outputs = self.model(**inputs)
        # OWLv2 pads the image to a square internally, so boxes come back in
        # padded-square coordinates.
        side = max(img.size)
        # Renamed in newer transformers; same arguments for our use.
        post = getattr(self.processor, "post_process_grounded_object_detection", None) \
            or self.processor.post_process_object_detection
        res = post(
            outputs,
            threshold=OWL_THRESHOLD,
            target_sizes=torch.tensor([[side, side]], device=DEVICE),
        )[0]

        best = {q: 0.0 for q in OWL_QUERIES}
        fire_area = 0.0
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            q = OWL_QUERIES[int(label)]
            best[q] = max(best[q], float(score))
            if q in ("fire", "flames"):
                x0, y0, x1, y1 = box.tolist()
                fire_area += max(0.0, x1 - x0) * max(0.0, y1 - y0)
        frame = img.size[0] * img.size[1]
        row = {f"det({q})": v for q, v in best.items()}
        row["fire_area_frac"] = min(1.0, fire_area / frame)  # overlaps can double count
        row["score(truck AND fire)"] = best["white truck"] * max(best["fire"], best["flames"])
        return row


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files to compare")
    ap.add_argument(
        "--models",
        default="clip-b32,siglip2,owlv2",
        help=f"comma list from {sorted(EMBED_MODELS) + ['owlv2']}",
    )
    args = ap.parse_args()
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in wanted if m not in EMBED_MODELS and m != "owlv2"]
    if unknown:
        ap.error(f"unknown model(s): {unknown}")

    images = {path: Image.open(path).convert("RGB") for path in args.images}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", 40)
    pd.set_option("display.float_format", "{:.3f}".format)

    # Baseline always uses CLIP B/32 to reproduce the original observation.
    b32 = DualEncoder.load("clip-b32")
    print("\n=== baseline: CLIP B/32, centre crop, raw question, cosine ===")
    print(pd.DataFrame({p: baseline_row(b32, im) for p, im in images.items()}).T)

    for key in wanted:
        if key == "owlv2":
            owl = Owl()
            title = "owlv2: open-vocabulary detection (box confidence)"
            table = {p: owl.row(im) for p, im in images.items()}
        else:
            enc = b32 if key == "clip-b32" else DualEncoder.load(key)
            title = f"{key}: padded + 2x2 tiles, attribute prompts, softmax"
            table = {p: improved_row(enc, im) for p, im in images.items()}
        df = pd.DataFrame(table).T.sort_values("score(truck AND fire)", ascending=False)
        print(f"\n=== {title} ===")
        print(df)


if __name__ == "__main__":
    main()
