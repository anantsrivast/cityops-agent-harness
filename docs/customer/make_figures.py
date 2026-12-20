"""Generate the figures for the customer design note.

    python docs/customer/make_figures.py [IMAGE_DIR]

IMAGE_DIR holds the Wikimedia Commons test photos (Car_on_Fire.jpg,
obersendling_10.jpg); without it only the architecture diagram is drawn.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ASSETS = Path(__file__).parent / "assets"
INK, MUTED = "#1f2937", "#6b7280"
FILL = {"ingest": "#e0ecff", "store": "#fde9c8", "query": "#dcf5e3", "alert": "#fde2e2"}


def box(ax, x, y, w, h, text, kind, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8,
            color=INK, weight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, a, b, style="-|>", color=INK, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10,
                                 color=color, lw=0.9, ls=ls, shrinkA=0, shrinkB=0))


def architecture():
    fig, ax = plt.subplots(figsize=(7.6, 3.5), dpi=200)
    ax.set_xlim(0, 11.6); ax.set_ylim(0.3, 5.3); ax.axis("off")

    xi, xs, xq = 0.1, 4.25, 7.85
    wi, ws, wq, h, gap = 3.45, 2.9, 3.6, 0.62, 0.82
    for title, x in (("1  INGEST · once per image", xi), ("2  STORE · Oracle", xs),
                     ("3  QUERY · any question", xq)):
        ax.text(x, 5.05, title, fontsize=8.5, weight="bold", color=INK)

    ys = [4.2 - i * gap for i in range(5)]
    ingest = ["Image + metadata",
              "Propose regions\n(class-agnostic, no labels)",
              "Embed each region crop\n(image-text model)",
              "Scene graph: objects, attributes,\nrelations (VLM)",
              "Embed each object phrase"]
    for i, t in enumerate(ingest):
        box(ax, xi, ys[i], wi, h, t, "ingest")
        if i:
            arrow(ax, (xi + wi / 2, ys[i - 1]), (xi + wi / 2, ys[i] + h))

    box(ax, xs, 2.95, ws, 1.0, "IMAGE_REGION\none vector per region", "store", bold=True)
    box(ax, xs, 1.25, ws, 1.25, "IMAGE_OBJECT\nIMAGE_RELATION\nfree-form phrases", "store", bold=True)
    arrow(ax, (xi + wi, ys[2] + h / 2), (xs, 3.45))
    arrow(ax, (xi + wi, ys[4] + h / 2), (xs, 1.85))

    query = ["Question in plain language",
             "Plan: one phrase per object\n(must / must-not / relations)",
             "Match every phrase to a region\nor object in the same image",
             "Verify top results against\nthe exact question (VLM)",
             "Answer + evidence\nor “no match”"]
    for i, t in enumerate(query):
        box(ax, xq, ys[i], wq, h, t, "query")
        if i:
            arrow(ax, (xq + wq / 2, ys[i - 1]), (xq + wq / 2, ys[i] + h))
    for y in (3.45, 1.87):
        arrow(ax, (xs + ws, y), (xq, ys[2] + h / 2))

    fig.savefig(ASSETS / "architecture.png", bbox_inches="tight", facecolor="white")


def evidence(image_dir: Path):
    from PIL import Image

    panels = [
        ("Car_on_Fire.jpg", "Matches “white truck and fire”\nCLIP cosine 0.247 — ranked 3rd", "#15803d"),
        ("obersendling_10.jpg", "Does not match (no fire)\nCLIP cosine 0.255 — ranked 1st", "#b91c1c"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=200)
    for ax, (name, caption, color) in zip(axes, panels):
        img = Image.open(image_dir / name).convert("RGB")
        img = img.crop((0, 0, img.width, int(img.width * 0.66)))  # same aspect for both
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(color); s.set_linewidth(2.5)
        ax.set_title(caption, fontsize=8.5, color=color, pad=4)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(ASSETS / "evidence.png", bbox_inches="tight", facecolor="white")


def worked_example(image_dir: Path):
    """Measure the section-3 example with the exact code from snippets/regions.py."""
    import json
    from PIL import Image
    photos = [("Car_on_Fire.jpg", "Photo A: white pickups + car on fire"),
              ("obersendling_10.jpg", "Photo B: burnt-out truck, no fire")]
    phrases = ["a white truck", "fire", "a blue dump truck"]
    cached = ASSETS / "worked_example.json"
    if "--worked-redraw" in sys.argv and cached.exists():
        result = json.loads(cached.read_text())
        imgs = [Image.open(image_dir / p["file"]).convert("RGB") for p in result["photos"]]
        return _draw_worked(result, imgs)
    ns = {}
    exec((Path(__file__).parent / "snippets" / "regions.py").read_text(), ns)
    P = ns["embed_phrases"](phrases)
    result, imgs = {"phrases": phrases, "photos": []}, []
    for name, label in photos:
        img = Image.open(image_dir / name).convert("RGB")
        boxes = ns["propose_regions"](img)
        prob = ns["phrase_probability"](ns["embed_regions"](img, boxes) @ P.T).detach()
        best = prob.argmax(dim=0)
        result["photos"].append({
            "file": name, "label": label, "n_regions": len(boxes),
            "best": {ph: {"p": round(float(prob[best[j], j]), 3), "box": boxes[int(best[j])],
                          "region_id": int(best[j])} for j, ph in enumerate(phrases)}})
        imgs.append(img)
    (ASSETS / "worked_example.json").write_text(json.dumps(result, indent=1))
    _draw_worked(result, imgs)


def _draw_worked(result, imgs):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=200)
    colors = {"a white truck": "#2563eb", "fire": "#dc2626"}
    for ax, img, ph in zip(axes, imgs, result["photos"]):
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(ph["label"], fontsize=8.5, color=INK, pad=4)
        for phrase, c in colors.items():
            b, pr = ph["best"][phrase]["box"], ph["best"][phrase]["p"]
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1.8))
            ax.text(b[0], b[1] - 6, f"“{phrase.replace('a ', '')}” {pr:.3f}", fontsize=6.5,
                    color="white", va="bottom", bbox=dict(fc=c, ec="none", pad=1.2))
    fig.tight_layout(w_pad=1.0)
    fig.savefig(ASSETS / "worked_example.png", bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    architecture()
    if len(sys.argv) > 1:
        evidence(Path(sys.argv[1]))
    if "--worked" in sys.argv or "--worked-redraw" in sys.argv:
        worked_example(Path(sys.argv[1]))   # slow: runs the region models (~5 min on CPU)
    print("figures written to", ASSETS)
