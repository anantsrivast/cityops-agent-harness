import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, Owlv2ForObjectDetection, Owlv2Processor

# Class-agnostic proposals: OWLv2's objectness head scores "is this an object?"
# with no label list. Any phrase is matched against the regions later.
owl_proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
owl = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").eval()
sig_proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch14-384")
sig = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").eval()

def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)

@torch.no_grad()
def propose_regions(img: Image.Image, top_n: int = 30, min_frac: float = 0.002) -> list[list[int]]:
    out = owl(**owl_proc(text=[["object"]], images=img, return_tensors="pt"))
    side = max(img.size)                                    # boxes are relative to the padded square
    order = out.objectness_logits[0].argsort(descending=True)
    W, H, boxes = img.width, img.height, []
    for i in order.tolist():
        cx, cy, w, h = (out.pred_boxes[0, i] * side).tolist()
        b = [max(0, cx - w/2), max(0, cy - h/2), min(W, cx + w/2), min(H, cy + h/2)]
        if (b[2]-b[0]) * (b[3]-b[1]) < min_frac * W * H or any(_iou(b, k) > 0.5 for k in boxes):
            continue                                        # too small, or duplicate (NMS)
        boxes.append(b)
        if len(boxes) == top_n:
            break
    tiles = [[x, y, x + W/2, y + H/2] for x in (0, W/2) for y in (0, H/2)]
    return [[round(v) for v in b] for b in [[0, 0, W, H]] + tiles + boxes]

@torch.no_grad()
def embed_regions(img: Image.Image, boxes) -> torch.Tensor:
    crops = [img.crop(b) for b in boxes]
    out = sig.get_image_features(**sig_proc(images=crops, return_tensors="pt"))
    out = out if torch.is_tensor(out) else out.pooler_output
    return torch.nn.functional.normalize(out, dim=-1)

@torch.no_grad()
def embed_phrases(phrases: list[str]) -> torch.Tensor:
    x = sig_proc(text=phrases, padding="max_length", max_length=64, return_tensors="pt")
    out = sig.get_text_features(**x)
    out = out if torch.is_tensor(out) else out.pooler_output
    return torch.nn.functional.normalize(out, dim=-1)

def phrase_probability(cos: torch.Tensor) -> torch.Tensor:
    """SigLIP is trained with a sigmoid, so this is a calibrated-ish probability:
    one global threshold serves every phrase, no per-label tuning."""
    return torch.sigmoid(cos * sig.logit_scale.exp() + sig.logit_bias)
