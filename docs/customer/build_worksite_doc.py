"""Build the customer design note as a Word document.

    python docs/customer/make_figures.py /path/to/test/images   # once, for the figures
    python docs/customer/build_worksite_doc.py

Code blocks are read from docs/customer/snippets/, so the document always shows
the code that was run.
"""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
SNIP, ASSETS = HERE / "snippets", HERE / "assets"
OUT = HERE / "Worksite-Visual-QA-Design.docx"
INK, ACCENT, MUTED = RGBColor(0x1F, 0x29, 0x37), RGBColor(0x1D, 0x4E, 0xD8), RGBColor(0x6B, 0x72, 0x80)

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)          # A4
sec.left_margin = sec.right_margin = Cm(2.0)
sec.top_margin = sec.bottom_margin = Cm(1.8)

base = doc.styles["Normal"]
base.font.name, base.font.size, base.font.color.rgb = "Calibri", Pt(10), INK
base.paragraph_format.space_after = Pt(5)
base.paragraph_format.line_spacing = 1.12
for name, size in (("Heading 1", 15), ("Heading 2", 11.5)):
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.color.rgb, st.font.bold = "Calibri", Pt(size), ACCENT, True
    st.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 9)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.keep_with_next = True


def shade(el, fill):
    pr = el.get_or_add_pPr() if hasattr(el, "get_or_add_pPr") else el.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    pr.append(shd)


def para(text="", bold_lead=None, style=None, italic=False, size=None, color=None, after=None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        r = p.add_run(bold_lead); r.bold = True
    _rich(p, text, italic=italic, size=size, color=color)
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def _rich(p, text, italic=False, size=None, color=None):
    """`code` spans in backticks render in monospace."""
    for i, chunk in enumerate(text.split("`")):
        if not chunk:
            continue
        r = p.add_run(chunk)
        r.italic = italic
        if i % 2:
            r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color


def bullets(items):
    for lead, text in items:
        p = para(text, bold_lead=lead, style="List Bullet", after=3)
        p.paragraph_format.left_indent = Cm(0.6)


def code(filename, start=None, end=None):
    lines = (SNIP / filename).read_text().rstrip("\n").splitlines()[start:end]
    doc.paragraphs[-1].paragraph_format.keep_with_next = True   # intro stays with its code
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(2), Pt(8)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.left_indent = Cm(0.15)
    p.paragraph_format.keep_together = len(lines) <= 30   # short blocks stay whole
    shade(p._p, "F3F4F6")
    for i, line in enumerate(lines):
        r = p.add_run(line)
        r.font.name, r.font.size = "Consolas", Pt(7.0)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        if i < len(lines) - 1:
            r.add_break()


def table(header, rows, widths, highlight_last=False):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Cm(w)
    for row_cells, values, is_head in [(t.rows[0].cells, header, True)] + \
            [(t.add_row().cells, r, False) for r in rows]:
        for cell, val, w in zip(row_cells, values, widths):
            cell.width = Cm(w)
            cell.paragraphs[0].paragraph_format.space_after = Pt(1)
            _rich(cell.paragraphs[0], val, size=9)
            if is_head:
                shade(cell._tc, "1D4ED8")
                for r in cell.paragraphs[0].runs:
                    r.bold = True; r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    hdr = OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(hdr)  # repeat header
    for row in t.rows:                                   # never split a row across pages
        trPr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
    if highlight_last:
        for cell in t.rows[-1].cells:
            shade(cell._tc, "DCF5E3")
            for r in cell.paragraphs[0].runs:
                r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(path, caption, width_cm=17.0):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    para(caption, italic=True, size=9, color=MUTED, after=8).alignment = WD_ALIGN_PARAGRAPH.CENTER


def hyperlink(p, text, url):
    """External link run (works for a relative file path shared alongside this document)."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    r_id = p.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink"); link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color"); color.set(qn("w:val"), "1D4ED8"); rpr.append(color)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    run.append(rpr); t = OxmlElement("w:t"); t.text = text; run.append(t)
    link.append(run); p._p.append(link)


# --------------------------------------------------------------------------- #
import json
RESULTS = json.loads((HERE / "assets" / "results.json").read_text())

title = doc.add_paragraph()
r = title.add_run("Answering Any Question About Worksite Images")
r.bold, r.font.size, r.font.color.rgb = True, Pt(22), INK
title.paragraph_format.space_after = Pt(0)
para("Design note: why embedding search alone fails, and a generic architecture that works",
     size=12, color=MUTED, after=10)

para("Users want to ask about anything visible in site photos and camera frames: objects, "
     "their attributes (colour, state, condition) and how they relate to each other. Nobody "
     "can list those questions in advance. This note explains why embedding search alone "
     "gives wrong answers, describes a design with no built-in vocabulary, and lists the "
     "build steps with code.")

# 1 -------------------------------------------------------------------------- #
doc.add_heading("1. The problem with embedding-only search", level=1)
para("The obvious design: embed every image with an image-text model such as CLIP, embed the "
     "question, and return the nearest image. We tested it on public worksite photos with "
     "the question “white truck and fire”. Only one image matches.")
figure(ASSETS / "evidence.png",
       "Figure 1. Whole-image CLIP ranked a burnt-out truck above the matching image. "
       "All scores fell between 0.22 and 0.255.", width_cm=14.5)
table(["Approach", "Matching image", "What went wrong"],
      [["CLIP ViT-B/32, whole image", "ranked 3rd of 8", "Two images without fire ranked 1st and 2nd"],
       ["CLIP ViT-L/14, larger model ¹", "ranked 4th of 8", "A yellow truck scored P(white truck) = 0.90"],
       ["SigLIP2, stronger model ¹", "ranked 3rd of 8", "“White” still not attached to the truck"],
       ["This design: region index (§4)", RESULTS["headline"]["rank"], RESULTS["headline"]["note"]]],
      [5.6, 3.4, 8.0], highlight_last=True)
para("¹ With prompt engineering and image tiling applied.", size=8.5, color=MUTED, after=6)
para("The cause is structural: **one vector per image**. A bigger model doesn't change that:".replace("**", ""), after=3)
bullets([
    ("Attributes and relations float free. ", "The vector records that “white” and “truck” "
     "are present, not that the truck is white, or what is next to what."),
    ("Small things get diluted. ", "An object covering 3% of the frame barely moves the "
     "whole-image vector, and the model's centre crop can cut it out entirely."),
    ("Scores only rank. ", "Cosine stays around 0.2–0.35 even for good matches, so no "
     "threshold means “yes”. Every query returns its nearest images, matching or not."),
])

# 2 -------------------------------------------------------------------------- #
doc.add_heading("2. The approach: index objects, not images", level=1)
para("Store one record per region and per object, so every attribute stays attached to its "
     "object. A question becomes a set of phrases, and an image matches only when **every** "
     "phrase matches something in it. Nothing in the code, schema or prompts names a "
     "particular object.".replace("**", ""), bold_lead="Principle: ")
figure(ASSETS / "architecture.png", "Figure 2. Architecture.", width_cm=16.5)
bullets([
    ("Region index (no labels). ", "A class-agnostic proposer boxes everything that looks "
     "like an object. Each crop is embedded, so any phrase can later be matched against "
     "any region, including things no one thought to label."),
    ("Scene graph (open vocabulary). ", "A vision-language model (VLM) lists the objects it "
     "sees as free-form phrases, with attributes and relations between them. Phrases are "
     "embedded, so “lorry” finds “truck”."),
    ("Compose, then verify. ", "An LLM splits the question into one phrase per object, plus "
     "any relations. SQL keeps images where every phrase matches a region or an object and "
     "every relation exists, ranks them by the weakest match, and a VLM checks the top "
     "results against the exact question."),
])
para("The two indexes divide the work:", after=3)
table(["", "Region index (visual)", "Scene graph (text, from the VLM)"],
      [["Good at", "Things nobody named; appearance; small objects",
        "Relations; states (“parked”, “without a hard hat”); counts; synonyms"],
       ["Used for", "Matching a phrase", "Matching a phrase, relation checks, counting"]],
      [2.4, 6.6, 8.0])
para("Either index can satisfy a phrase. Relations and counts come only from the scene "
     "graph. §3 follows one question through both.", after=6)
table(["Question", "Plan the LLM produces"],
      [["“white truck and fire”", "must: [white truck, fire]"],
       ["“blue dump truck parked near cable reels”", "must: [blue dump truck, cable reels]"],
       ["“scaffolding at site 12, no safety netting”", "must: [scaffolding] · must_not: [safety netting] · metadata: {site: 12}"],
       ["“worker standing on scaffolding”", "must: [worker, scaffolding] · relations: [worker — standing on — scaffolding]"],
       ["“how many images showed a crane this month?”", "must: [crane] · since_days: 30 · op: count"]],
      [7.0, 10.0])

# 3 -------------------------------------------------------------------------- #
WX = json.loads((HERE / "assets" / "worked_example.json").read_text())
A, B = WX["photos"]
pa = {k: v["p"] for k, v in A["best"].items()}
pb = {k: v["p"] for k, v in B["best"].items()}
sa, sb = min(pa["a white truck"], pa["fire"]), min(pb["a white truck"], pb["fire"])
CUT = 0.01

doc.add_heading("3. Worked example: “white truck and fire”", level=1)
_p = para("Step by step, with every table row and the exact SQL: ", after=6)
hyperlink(_p, "Worked-Example-Walkthrough.docx", "Worked-Example-Walkthrough.docx")
para("Take the two photos from Figure 1 and follow the question through the system. Every "
     "number in this section was measured with the code in §4, except where it is marked "
     "illustrative.")

doc.add_heading("Ingest: done once, before anyone asks", level=2)
n_prop = A["n_regions"] - 5
fire_rank = A["best"]["fire"]["region_id"] - 4          # ids 0-4 are the frame and tiles
para(f"Each photo is cut into {A['n_regions']} regions: the whole frame, four tiles, and the "
     f"{n_prop} boxes the proposer rates most object-like (§4, step 2). It knows no words such as "
     "“truck” or “fire”. Every crop gets its own vector. The flames in photo A are now a picture "
     "of flames, no longer a few percent of a road scene.")
para(f"One caution: the flames were proposal {fire_rank} of the {n_prop} kept. With a cap of 20 "
     "they would never have been indexed. A fixed count is the design's most fragile setting; "
     "prefer keeping every box above an objectness threshold, capped (say at 100), with the cap "
     "chosen on your own evaluation photos.", size=9.5, color=MUTED)
figure(ASSETS / "worked_example.png",
       "Figure 3. Of all the regions in each photo, the ones that best match each phrase, "
       "with their probabilities.", width_cm=14.5)

doc.add_heading("Plan, then score", level=2)
para("The LLM turns the question into one phrase per object: "
     "`{\"must\": [\"white truck\", \"fire\"]}`. Each photo keeps its best-matching region per "
     "phrase. The photo's score is its weaker phrase, because it has to contain both.")
verdict = lambda x: "passes" if x >= CUT else "excluded"
table(["", "“white truck”", "“fire”", "Photo score (weaker)", f"At REGION_P = {CUT}"],
      [["Photo A (car fire)", f"{pa['a white truck']:.3f}", f"{pa['fire']:.3f}", f"{sa:.3f}", verdict(sa)],
       ["Photo B (burnt truck)", f"{pb['a white truck']:.3f}", f"{pb['fire']:.3f}", f"{sb:.3f}", verdict(sb)]],
      [3.6, 2.8, 2.6, 3.6, 3.4])
para(f"Whole-image CLIP ranked photo B first. Here “fire” is compared with the flame crop "
     f"alone, and photo B has no flames anywhere, so its best “fire” region scores "
     f"{pb['fire']:.3f} against {pa['fire']:.3f} for photo A. The absolute values are small; "
     "what matters is that each one is decided by the right part of the right photo.")

doc.add_heading("Scene graph and relations (illustrative: VLM not run)", level=2)
para("For photo A, the VLM would store objects such as `1: white pickup truck`, "
     "`2: car engulfed in flames` and `3: black smoke plume`, and relations such as "
     "`1 —behind→ 2`. Asking “white truck **next to** fire” adds a relation to the plan. Photo A "
     "passes only if a stored relation matches truck, a verb close to “next to” and fire. "
     "Either index can satisfy a phrase, but only the scene graph can satisfy a relation."
     .replace("**", ""))

doc.add_heading("Verify and answer", level=2)
para("The surviving photo and the exact question go to the VLM, which replies "
     "`{\"match\": \"yes\", \"evidence\": \"white pickups on the left, a burning car ahead\"}`. "
     "The answer is photo A, shown with the boxes from Figure 3. If nothing had survived, the "
     "answer would be “no match”, not the nearest photo.")

para("Who does what:", after=3)
table(["When", "Who", "Looks at", "Does"],
      [["Ingest", "VLM", "The photo", "Writes objects, attributes and relations"],
       ["Query: plan", "LLM, text only", "The question", "Phrases and relations"],
       ["Query: search", "SQL, no model", "Stored vectors and relations", "Filters and ranks photos"],
       ["Query: verify", "VLM", "The photo again + the exact question", "Yes/no with evidence"]],
      [3.0, 3.0, 5.0, 6.0])
para("Stored relations are used by the search, not by the verifier. Verification deliberately "
     "ignores the stored scene graph and looks at the pixels again, so a mistake made at ingest "
     "cannot confirm itself.", after=6)

doc.add_heading("Same code, different question", level=2)
bd_a, bd_b = pa["a blue dump truck"], pb["a blue dump truck"]
para(f"Ask “blue dump truck” of the same two photos and nothing changes but the phrase: photo B "
     f"scores {bd_b:.3f}, photo A {bd_a:.3f}, and the ranking flips. No new column, label list "
     "or threshold.")

# 4 -------------------------------------------------------------------------- #
doc.add_heading("4. Implementation steps", level=1)
para("Code targets Oracle Database 23ai (`VECTOR` type, in-database ONNX text embeddings) and "
     "open Hugging Face models. The VLM is any vendor's model through LiteLLM. Only step 2 "
     "was run (§5). The scene graph, relations, SQL and VLM calls are a reference "
     "implementation, not yet measured.",
     size=9.5, color=MUTED)

doc.add_heading("Step 1: Schema (domain-neutral)", level=2)
code("schema.sql")

doc.add_heading("Step 2: Region proposals and crop embeddings", level=2)
para("How a photo becomes regions, with no label list:", after=3)
bullets([
    ("3,600 candidates. ", "OWLv2 resizes the padded photo to 960×960 and splits it into a 60×60 "
     "grid of 16-pixel patches. Each patch predicts one box and an objectness score: “does this "
     "box hold an object?” (trained without categories; the text prompt is a required dummy)."),
    ("Keep the best 30. ", "Sort by objectness; skip boxes under 0.2% of the frame and boxes "
     "overlapping an already-kept box by more than 50% (non-maximum suppression); stop at 30."),
    ("Add 5 fixed regions. ", "The whole frame, for scene-level phrases (“highway”, “smoke in the "
     "distance”), and four quarter tiles, for mid-size areas the proposer splits up."),
])
para("Each region is cropped and embedded with SigLIP2, which returns a sigmoid probability, so "
     "one global, low threshold serves every phrase (see §5 for why it must be low).")
code("regions.py")

doc.add_heading("Step 3: Open-vocabulary scene graph", level=2)
para("The prompt asks for objects, attributes and relations without naming any. Switching "
     "vendor (cloud or local) is a one-line change to `VLM_MODEL`.")
code("describe.py")

doc.add_heading("Step 4: Store", level=2)
code("store.py")

doc.add_heading("Step 5: Plan, search, verify", level=2)
para("One SQL template serves every question: one best-region and one best-object score per "
     "phrase, a filter that requires every `must` phrase, an `EXISTS` check per relation "
     "(subject, object and verb all matched by meaning), and a ranking by the weakest phrase. "
     "Counts sum scene-graph objects. At large scale, first pre-select candidates per phrase "
     "with the vector indexes.")
code("query.py")

doc.add_heading("Step 6: Standing queries and learning", level=2)
bullets([
    ("Standing queries. ", "Any saved question can run against each new image as it "
     "arrives, so alerts are configured by users, not coded."),
    ("Re-index, don't redesign. ", "A better region proposer, embedding model or VLM means "
     "re-processing images (`pipeline_version`), never a schema change."),
])

doc.add_heading("Step 7: Evaluate and set the two thresholds", level=2)
para("Label about 200 of your own images and write about 50 question/answer sets that cover "
     "the questions users really ask. Measure recall@k before verification and precision after "
     "it. Set `REGION_P` and `OBJECT_COS` once, globally, as low as recall needs. Never per "
     "object type: that would bring the fixed vocabulary back.")

# 5 -------------------------------------------------------------------------- #
doc.add_heading("5. Results on the test images", level=1)
para(RESULTS["intro"], after=4)
table(["Question", "Expected", "Returned (region index only)", ""],
      [[r["q"], r["expected"], r["returned"], r["verdict"]] for r in RESULTS["rows"]],
      [3.9, 3.3, 9.0, 0.8])
para(RESULTS["takeaway"], after=6)

# 6 -------------------------------------------------------------------------- #
doc.add_heading("6. Decisions to make", level=1)
table(["Decision", "Why it matters"],
      [["Photos or video? Volume per day?", "Sets ingest cost and whether a cloud VLM call per image is affordable"],
       ["Can images leave your network?", "Cloud VLM (more accurate) vs a locally hosted model (cheaper, private)"],
       ["Which questions matter most?", "They become the evaluation set that fixes the thresholds"],
       ["Answer latency target?", "Verification adds VLM calls per question; skip it for counts"]],
      [6.0, 11.0])

_spacer = doc.paragraphs[-1]._p; _spacer.getparent().remove(_spacer)   # no gap before credits
para("Image credits (Wikimedia Commons): “Car on Fire” (CC BY-SA 2.5); “Brandstiftung "
     "Baumaschinen u Material Obersendling 2022 (München)” 01, 10, 12, 19 (CC BY-SA 4.0); "
     "“Burning truck” (public domain); “Burning truck bishkek protests”, “Burning automobile 02” "
     "(CC BY-SA 3.0); “Vehicle in Flames” (CC BY 2.0); “Veoki põleng Tartu maanteel” (CC BY-SA 4.0).",
     size=7, color=MUTED)

doc.save(OUT)
print("wrote", OUT)
