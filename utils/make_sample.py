#sets how many examples to show the dentist from each category
#tools to read the tables and put the x-rays in the page
import base64
import sys
import html
from io import BytesIO

import pyarrow.parquet as pq
from PIL import Image

#2 examples per category unless we give it antoher number
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
OUT = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\icyic\MMOral_Bench_Sample.html"

CLOSED = r"C:\Users\icyic\dental\data\closed_ended.parquet"
OPEN = r"C:\Users\icyic\dental\data\open_ended.parquet"

#saves the smaller image so questions using the same x-ray can reuse it
DIM_ORDER = ["Teeth", "Patho", "HisT", "Jaw", "SumRec", "Report"]
DIM_LABEL = {
    "Teeth": "Teeth — tooth conditions, FDI numbering, tooth-specific findings",
    "Patho": "Patho — caries, periapical lesions, abscesses, abnormal findings",
    "HisT": "HisT — history of treatment: crowns, fillings, implants, root canals",
    "Jaw": "Jaw — bone loss, mandibular canals, maxillary sinuses",
    "SumRec": "SumRec — clinical summary & treatment recommendation",
    "Report": "Report — full structured medical report (open-ended only)",
}

IMG_CACHE = {}


#shrinks the x-ray once and puts the jpeg right in the page
def img_data_uri(b64_string, key):
    if key in IMG_CACHE:
        return IMG_CACHE[key]
    try:
        raw = base64.b64decode(b64_string)
        image_file = BytesIO(raw)
        image = Image.open(image_file).convert("RGB")
        image.thumbnail((1100, 1100))
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=80, optimize=True)
        jpeg = buf.getvalue()
        encoded = base64.b64encode(jpeg).decode()
        uri = "data:image/jpeg;base64," + encoded
    except Exception as e:
        uri = ""
        print(f"  [warn] image decode failed for {key}: {e}")
    IMG_CACHE[key] = uri
    return uri


#reads the images separately since they take up most of the space
def load(path):
    parquet_file = pq.ParquetFile(path)
    names = parquet_file.schema_arrow.names
    non_img = []
    for column in names:
        if column != "image":
            non_img.append(column)
    table = parquet_file.read(columns=non_img)
    df = table.to_pandas().reset_index(drop=True)
    images = parquet_file.read(columns=["image"])
    img_col = images.column("image")
    return df, img_col


#splits "teeth, patho" into 2 tags
def tags(cat):
    result = []
    for word in str(cat).split(","):
        tag = word.strip()
        if tag:
            result.append(tag)
    return result


#picks single category questions first, skips repeats
def pick(df, dim, used, n):
    #fewer tags come first. use the question number to break ties
    ranked = []
    for i in range(len(df)):
        row = df.iloc[i]
        categories = tags(row["category"])
        if dim in categories and i not in used:
            ranked.append((len(categories), int(row["index"]), i))
    ranked.sort()
    chosen = []
    for category_count, question_number, position in ranked[:n]:
        chosen.append(position)
    used.update(chosen)
    return chosen


#keeps a "<" in the question from messing up the html
def esc(x):
    return html.escape(str(x))


def render_answer(x):
    import re
    out = esc(x)
    out = re.sub(r"^#{1,6}\s*(.+)$", r"<b>\1</b>", out, flags=re.M)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = out.replace("\n", "<br>")
    return out


#check mark goes next to the option teh key says is right
def closed_card(df, img_col, pos):
    row = df.iloc[pos]
    uri = img_data_uri(img_col[pos].as_py(), row["file_name"])
    opts = [row["option1"], row["option2"], row["option3"], row["option4"]]
    correct_idx = "ABCD".index(str(row["answer"]).strip())
    option_lines = []
    for i, option_text in enumerate(opts):
        letter = "ABCD"[i]
        if i == correct_idx:
            option_lines.append(
                f'<li class="correct"><b>{letter}.</b> {esc(option_text)} '
                f'<span class="tick">✓ correct</span></li>')
        else:
            option_lines.append(f'<li><b>{letter}.</b> {esc(option_text)}</li>')
    return f"""
    <div class="card">
      <div class="tagrow"><span class="badge">{esc(row['category'])}</span>
        <span class="meta">closed · MCQ · image {esc(row['file_name'])}</span></div>
      <img src="{uri}" alt="panoramic X-ray"/>
      <p class="q">{esc(row['question'])}</p>
      <ul class="opts">{''.join(option_lines)}</ul>
    </div>"""


#shows the written answer under the x-ray and question
def open_card(df, img_col, pos):
    row = df.iloc[pos]
    uri = img_data_uri(img_col[pos].as_py(), row["image_name"])
    return f"""
    <div class="card">
      <div class="tagrow"><span class="badge">{esc(row['category'])}</span>
        <span class="meta">open · free-text · image {esc(row['image_name'])}</span></div>
      <img src="{uri}" alt="panoramic X-ray"/>
      <p class="q">{esc(row['question'])}</p>
      <div class="ref"><span class="reflabel">Reference answer</span>{render_answer(row['answer'])}</div>
    </div>"""


#groups the examples under their category names
def section(title, blurb, df, img_col, card_fn, dims):
    used = set()
    parts = [f"<h2>{title}</h2><p class='blurb'>{blurb}</p>"]
    for dim in dims:
        chosen = pick(df, dim, used, N)
        if not chosen:
            continue
        parts.append(f"<h3>{esc(DIM_LABEL[dim])}</h3>")
        for pos in chosen:
            parts.append(card_fn(df, img_col, pos))
    return "\n".join(parts)


def page_style_helper():
    #the look of the page: fonts, cards and the green tick on the right answer
    style = """
  body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
    max-width: 860px; margin: 0 auto; padding: 32px 24px; color: #1a1a1a; line-height: 1.5; }
  h1 { font-size: 26px; margin-bottom: 4px; }
  h2 { margin-top: 40px; border-bottom: 2px solid #0b8; padding-bottom: 6px; color: #076; }
  h3 { margin-top: 28px; color: #333; font-size: 15px; background:#f2f7f6; padding:6px 10px; border-radius:6px; }
  .lead { color:#444; }
  .dimtable { border-collapse: collapse; width:100%; margin:16px 0; font-size:13px; }
  .dimtable td { border:1px solid #ddd; padding:6px 10px; }
  .card { border:1px solid #e2e2e2; border-radius:10px; padding:16px; margin:16px 0;
    box-shadow:0 1px 3px rgba(0,0,0,.05); page-break-inside: avoid; }
  .card img { width:100%; border-radius:6px; background:#000; }
  .tagrow { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
  .badge { background:#0b8; color:#fff; font-size:11px; font-weight:600; padding:3px 9px; border-radius:20px; }
  .meta { color:#999; font-size:11px; }
  .q { font-weight:600; font-size:15px; margin:12px 0 8px; }
  ul.opts { list-style:none; padding:0; margin:0; }
  ul.opts li { padding:7px 12px; border:1px solid #eee; border-radius:6px; margin:5px 0; }
  ul.opts li.correct { background:#eafaf3; border-color:#0b8; }
  .tick { color:#0a7; font-size:12px; font-weight:600; margin-left:6px; }
  .ref { background:#f7f9fc; border-left:3px solid #6a9; padding:10px 14px; border-radius:6px; font-size:14px; }
  .reflabel { display:block; font-size:11px; text-transform:uppercase; letter-spacing:.5px; color:#789; margin-bottom:4px; }
  .blurb { color:#555; }
  footer { margin-top:48px; padding-top:16px; border-top:1px solid #eee; color:#999; font-size:12px; }
"""
    return style


def dimension_rows_helper():
    #one table row for each category, using the part after the dash
    rows = ""
    for dim in DIM_ORDER:
        label = DIM_LABEL[dim]
        description = label.split(" — ", 1)[1]
        rows += f"<tr><td><b>{dim}</b></td><td>{esc(description)}</td></tr>"
    return rows


def build_page_helper(closed_html, open_html):
    style = page_style_helper()
    dimension_rows = dimension_rows_helper()

    #puts the intro and both sets of exmaples on one page
    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<title>MMOral-Bench — sample</title>
<style>{style}</style></head><body>

<h1>MMOral-Bench — a sample</h1>
<p class="lead">A quick look at the dental-radiology AI benchmark I'm working with, so you can see the kind of questions it asks.</p>

<p><b>What this is.</b> MMOral-Bench (from a 2025 paper, arXiv:2509.09254) is the first
benchmark for reading <b>panoramic X-rays (OPGs)</b>. It pairs 100 films with ~1,000
questions in two formats — <b>closed-ended</b> multiple-choice and <b>open-ended</b>
free-text — each tagged to one or more of five clinical dimensions. My project measures
how well frontier AI vision models actually answer these, and whether the benchmark's
scores are trustworthy. I'd value your read on whether the questions and reference
answers are clinically sound.</p>

<p><b>The five dimensions</b> (a question may carry more than one):</p>
<table class="dimtable">
{dimension_rows}
</table>

<p style="color:#555;font-size:13px;">Below: {N} example(s) per dimension for each format.
The correct MCQ option is marked; open-ended items show the benchmark's reference answer.
X-rays are shown at reduced resolution to keep this file small.</p>

{closed_html}
{open_html}

<footer>Generated from the MMOral-Bench released set (491 closed + 578 open QA).
Sample for discussion; questions and reference answers are the benchmark authors', not mine.</footer>
</body></html>"""
    return doc


#report only shows up in free text so side has 6 categories
def main():
    print("loading closed…")
    cdf, cimg = load(CLOSED)
    print("loading open…")
    odf, oimg = load(OPEN)

    closed_html = section(
        "Part 1 · Closed-ended (multiple choice)",
        "Four options (A–D), scored by plain accuracy. The clinically correct "
        "option is marked. These are the questions whose scoring we found to be "
        "gameable by answer-position bias.",
        cdf, cimg, closed_card, ["Teeth", "Patho", "HisT", "Jaw", "SumRec"])

    open_html = section(
        "Part 2 · Open-ended (free text)",
        "The model writes a free-text answer, graded against a reference answer "
        "on correctness, completeness, relevance, and clarity.",
        odf, oimg, open_card, DIM_ORDER)

    doc = build_page_helper(closed_html, open_html)

    #prints the size in mb to see if the page is small enough to email
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(doc)
    size_mb = len(doc.encode("utf-8")) / 1e6
    print(f"\nwrote {OUT}  ({size_mb:.1f} MB, {len(IMG_CACHE)} images)")


if __name__ == "__main__":
    main()
