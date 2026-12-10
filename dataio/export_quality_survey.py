#keeps all the questions about one x-ray right under it
#limits the image width to 1600 so the survey file doesnt get too big
import argparse
import base64
import html
import io
import os
import re

import pandas as pd
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACCESS_KEY = "613d029b-3294-425c-8238-c7941365c59f"
MAX_W = 1600


def p(*parts):
    return os.path.join(REPO, *parts)


#shrinks wide x-rays and puts the image right in the page
def img_uri(b64):
    #remove the image label before decoding the picture
    cleaned = re.sub(r"^data:image/\w+;base64,", "", str(b64))
    raw = base64.b64decode(cleaned)
    image_file = io.BytesIO(raw)
    image = Image.open(image_file).convert("RGB")
    if image.width > MAX_W:
        new_height = round(image.height * MAX_W / image.width)
        image = image.resize((MAX_W, new_height), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=88, optimize=True)
    jpeg = buf.getvalue()
    encoded = base64.b64encode(jpeg).decode()
    return "data:image/jpeg;base64," + encoded


#changes the button color so it's clear which answer was picked
CSS = """
*{box-sizing:border-box} body{font:16px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;
margin:0;background:#f4f5f7;color:#111}
header{position:sticky;top:0;background:#12263f;color:#fff;padding:14px 20px;z-index:20;
box-shadow:0 2px 10px rgba(0,0,0,.2)}
header h1{margin:0;font-size:17px;font-weight:600}
header .sub{opacity:.85;font-size:13px;margin-top:3px}
#bar{height:5px;background:#2b4a6f;margin-top:10px;border-radius:3px;overflow:hidden}
#bar>div{height:100%;width:0;background:#4ade80;transition:width .25s}
main{max-width:1180px;margin:0 auto;padding:20px}
.intro{background:#fff;border-radius:10px;padding:18px 22px;margin-bottom:22px}
.intro li{margin:5px 0}
.card{background:#fff;border-radius:10px;margin-bottom:26px;overflow:hidden;
box-shadow:0 1px 4px rgba(0,0,0,.09)}
.card>.hd{padding:11px 18px;background:#eef1f5;font-weight:600;font-size:14px}
.xr{width:100%;display:block;cursor:zoom-in;background:#000}
.xr.zoom{cursor:zoom-out;max-width:none;width:auto}
.zoomwrap{overflow:auto;max-height:82vh;background:#000}
.q{padding:14px 18px;border-top:1px solid #e6e9ee}
.qt{font-weight:600;margin-bottom:5px}
.opts{font-size:14.5px;color:#333;margin:5px 0 8px}
.key{background:#fff8e1;border-left:3px solid #f6c343;padding:7px 11px;margin:8px 0;
font-size:14.5px;border-radius:0 5px 5px 0}
.btns{display:flex;gap:9px;flex-wrap:wrap;margin-top:9px}
button.v{border:1.5px solid #c8ccd4;background:#fff;border-radius:7px;padding:8px 15px;
font-size:14.5px;cursor:pointer}
button.v:hover{border-color:#8a93a2}
button.v.on[data-v=correct]{background:#16a34a;border-color:#16a34a;color:#fff}
button.v.on[data-v=incorrect]{background:#dc2626;border-color:#dc2626;color:#fff}
button.v.on[data-v=unsure]{background:#d97706;border-color:#d97706;color:#fff}
.cmt{margin-top:8px;width:100%;border:1px solid #d6dae1;border-radius:6px;padding:7px 9px;
font:inherit;font-size:14px}
.note{padding:12px 18px;background:#fafbfc;border-top:1px solid #e6e9ee}
#foot{background:#fff;border-radius:10px;padding:20px;margin:26px 0 60px}
input[type=text]{border:1px solid #d6dae1;border-radius:6px;padding:9px;font:inherit;width:290px}
#send{background:#12263f;color:#fff;border:0;border-radius:8px;padding:12px 26px;
font-size:16px;cursor:pointer;margin-top:12px}
#send:disabled{opacity:.5;cursor:not-allowed}
#msg{margin-top:11px;font-weight:600}
"""

#saves as the dentist goes. send also downloads a backup of the answers
JS = """
const LOAD=Date.now(), TOKEN=(new URLSearchParams(location.search)).get('token')||'default';
const LS='dentalq_'+SURVEY+'_'+TOKEN;
let ans={}, cmt={}, notes={}, at={};
function pick(id,v,el){
  ans[id]=v; at[id]=at[id]||Math.round((Date.now()-LOAD)/1000);
  el.parentNode.querySelectorAll('button.v').forEach(b=>b.classList.remove('on'));
  el.classList.add('on'); save(); prog();
}
function setC(id,v){ cmt[id]=v; save(); }
function setN(im,v){ notes[im]=v; save(); }
function prog(){
  const n=Object.keys(ans).length;
  document.querySelector('#bar>div').style.width=(100*n/TOTAL)+'%';
  document.getElementById('cnt').textContent=n+' of '+TOTAL+' answered';
  document.getElementById('send').disabled = n===0;
}
function save(){ try{ localStorage.setItem(LS,JSON.stringify({ans,cmt,notes,at,
  name:document.getElementById('dname').value})); }catch(e){} }
function restore(){
  try{ const s=JSON.parse(localStorage.getItem(LS)||'null'); if(!s) return;
    ans=s.ans||{}; cmt=s.cmt||{}; notes=s.notes||{}; at=s.at||{};
    if(s.name) document.getElementById('dname').value=s.name;
    for(const id in ans){ const b=document.querySelector('[data-id="'+id+'"][data-v="'+ans[id]+'"]');
      if(b) b.classList.add('on'); }
    for(const id in cmt){ const t=document.getElementById('c_'+id); if(t) t.value=cmt[id]; }
    for(const im in notes){ const t=document.getElementById('n_'+im); if(t) t.value=notes[im]; }
  }catch(e){}
}
function payload(){
  return {survey:'quality_v1', batch:SURVEY, token:TOKEN,
    dentist_name:document.getElementById('dname').value.trim(),
    submitted_at:new Date().toISOString(), n_answered:Object.keys(ans).length, n_total:TOTAL,
    responses:Object.keys(ans).map(id=>({item_id:id, verdict:ans[id],
      comment:cmt[id]||'', seconds:at[id]||null})),
    image_notes:notes};
}
function dl(o){ const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,2)],{type:'application/json'}));
  a.download='quality_'+SURVEY+'_submission_'+TOKEN+'.json'; a.click(); }
async function send(){
  const o=payload(); dl(o);
  document.getElementById('msg').textContent='Saving…';
  try{
    const r=await fetch('https://api.web3forms.com/submit',{method:'POST',
      headers:{'Content-Type':'application/json',Accept:'application/json'},
      body:JSON.stringify({access_key:ACCESS_KEY,
        subject:'Question-quality survey '+SURVEY+' — '+TOKEN, from_name:'Dental survey',
        message:JSON.stringify(o)})});
    document.getElementById('msg').textContent = r.ok
      ? 'Sent, thank you. A copy also downloaded to your device.'
      : 'Could not send. The downloaded file is the backup, please email it.';
  }catch(e){
    document.getElementById('msg').textContent='Could not send. Please email the downloaded file.';
  }
}
function zoom(el){ el.classList.toggle('zoom'); }
window.addEventListener('load',()=>{restore();prog();});
"""


#just shows whats in the list. if the letter's wrong here it stays worng
def render_question(row):
    item_id = row.item_id
    if row.task_type == "closed":
        options_html = ""
        for letter in "ABCD":
            text = str(row[letter])
            safe_text = html.escape(text)
            options_html += f"<div>{letter}) {safe_text}</div>"
        body = (f"<div class='opts'>{options_html}</div>"
                f"<div class='key'><b>Recorded answer:</b> {row.keyed_answer}) "
                f"{html.escape(str(row.keyed_text))}</div>")
    else:
        body = (f"<div class='key'><b>Recorded answer:</b> "
                f"{html.escape(str(row.reference))}</div>")
    return f"""
    <div class="q">
      <div class="qt">{html.escape(str(row.question))}</div>
      {body}
      <div class="btns">
        <button class="v" data-id="{item_id}" data-v="correct" onclick="pick('{item_id}','correct',this)">Correct</button>
        <button class="v" data-id="{item_id}" data-v="incorrect" onclick="pick('{item_id}','incorrect',this)">Incorrect</button>
        <button class="v" data-id="{item_id}" data-v="unsure" onclick="pick('{item_id}','unsure',this)">Not enough information to be sure</button>
      </div>
      <input class="cmt" id="c_{item_id}" placeholder="Comment (optional)" oninput="setC('{item_id}',this.value)">
    </div>"""


#lets the dentist zoom in and leave notes for that x-ray
def render_card(image_id, image_uri, image_number, image_total, question_blocks):
    return f"""
  <div class="card">
    <div class="hd">Radiograph {image_number} of {image_total}</div>
    <div class="zoomwrap"><img class="xr" src="{image_uri}" onclick="zoom(this)" alt="panoramic radiograph"></div>
    {''.join(question_blocks)}
    <div class="note"><input class="cmt" id="n_{image_id}" placeholder="Any general comment on this radiograph (optional)" oninput="setN('{image_id}',this.value)"></div>
  </div>"""


def render_cards_helper(rows, images):
    #keep the images in the order they first appear
    image_ids = list(dict.fromkeys(rows.image))
    image_total = rows.image.nunique()

    cards = []
    for image_number, image_id in enumerate(image_ids, start=1):
        #put every question about this x-ray under it
        image_rows = rows[rows.image == image_id]
        question_blocks = []
        for _, row in image_rows.iterrows():
            question_blocks.append(render_question(row))
        card = render_card(image_id, images[image_id], image_number,
                           image_total, question_blocks)
        cards.append(card)
    return cards


#groups the questions by image before making the page
def render(batch, rows, images):
    cards = render_cards_helper(rows, images)

    #join the cards into one block for the page
    cards_html = ""
    for card in cards:
        cards_html += card

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dental question review — part {batch}</title><style>{CSS}</style></head><body>
<header>
  <h1>Dental question review — part {batch}</h1>
  <div class="sub" id="cnt">0 of {len(rows)} answered</div>
  <div id="bar"><div></div></div>
</header>
<main>
  <div class="intro">
    <p>Thank you. Below are {rows.image.nunique()} panoramic radiographs. Under each one are the
    questions asked about it, together with the answer currently recorded as correct.</p>
    <p><b>For each question, please tell us whether that recorded answer is right.</b></p>
    <ul>
      <li><b>Correct</b> — the recorded answer is right.</li>
      <li><b>Incorrect</b> — the recorded answer is wrong.</li>
      <li><b>Not enough information to be sure</b> — you cannot tell from this radiograph, or the
          question could reasonably be answered more than one way. This is a useful answer, not a
          failure: it tells us the question cannot be scored reliably, which is exactly what we
          are trying to find out.</li>
    </ul>
    <p>Click a radiograph to enlarge it. Comments are optional everywhere, but valuable wherever
    something looks off. Your work saves automatically, so you can close this and come back.</p>
    <p><b>One thing to keep in mind:</b> seeing the recorded answer first makes it easy to agree
    with it. Please judge the radiograph on its own terms before deciding.</p>
    <p style="margin-bottom:0">Your name: <input type="text" id="dname" placeholder="name"
       oninput="save()"></p>
  </div>
  {cards_html}
  <div id="foot">
    <p>When you are finished, or if you want to stop and send what you have so far:</p>
    <button id="send" onclick="send()" disabled>Send my answers</button>
    <div id="msg"></div>
    <p style="font-size:14px;color:#555;margin-top:14px">A copy is also downloaded to your device
    as a backup. Partial answers are welcome.</p>
  </div>
</main>
<script>const SURVEY={batch}, TOTAL={len(rows)}, ACCESS_KEY="{ACCESS_KEY}";{JS}</script>
</body></html>"""


#reads the saved list without losing the imge ids
def load_manifest():
    man = pd.read_csv(p("results/dentist_audit/quality_manifest.csv"),
                      dtype={"image": str}, keep_default_na=False)
    man["image"] = man.image.str.zfill(6)
    return man


#checks the mcq file first, then looks for missing images in free text
def build_image_pool():
    closed = pd.read_parquet(p("data/closed_ended.parquet"))
    open_df = pd.read_parquet(p("data/open_ended.parquet"))
    pool = {}
    for _, row in closed.drop_duplicates("file_name").iterrows():
        pool[str(row["file_name"]).split(".")[0]] = row["image"]
    for _, row in open_df.drop_duplicates("image_name").iterrows():
        pool.setdefault(str(row["image_name"]).split(".")[0], row["image"])
    return pool


#checks the finished page for "nan" before sending it out
def write_survey(survey_num, man, pool):
    rows = man[man.survey == survey_num].reset_index(drop=True)
    #only convert each x-ray once
    imgs = {}
    for image_id in dict.fromkeys(rows.image):
        imgs[image_id] = img_uri(pool[image_id])
    out = p("survey", f"quality_{survey_num}.html")
    page = render(survey_num, rows, imgs)
    stray = re.findall(r">\s*nan\s*<|>\s*[A-D]\)\s*nan", page)
    if stray:
        raise SystemExit(f"survey {survey_num}: {len(stray)} 'nan' cells in the rendered page. "
                         f"A real option or reference was lost (see §3.7); refusing to write.")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    size_mb = os.path.getsize(out) / 1e6
    print(f"survey {survey_num}: {rows.image.nunique()} images, {len(rows)} questions -> {out}  ({size_mb:.1f} MB)")


#can build just the requested survey numbers or all of them
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surveys", default="all", help="e.g. '1' or '1,2' or 'all'")
    args = ap.parse_args()

    man = load_manifest()
    pool = build_image_pool()

    if args.surveys == "all":
        todo = sorted(man.survey.unique())
    else:
        todo = []
        for number in args.surveys.split(","):
            todo.append(int(number))
    os.makedirs(p("survey"), exist_ok=True)
    for survey_num in todo:
        write_survey(survey_num, man, pool)


if __name__ == "__main__":
    main()
