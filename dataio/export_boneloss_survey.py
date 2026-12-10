#hides the key and model answers so they don't affect what the dentist picks
#sets where to get the x-rays and save the survey
import os
import re
import json
import base64
import pandas as pd

MANIFEST = "results/dentist_audit/boneloss_manifest.csv"
OPEN = "data/open_ended.parquet"
OUT = "survey/boneloss_survey.html"

QUESTION = ("Assess the alveolar bone level in this panoramic radiograph. "
            "Judging from the image alone, is there radiographic evidence of alveolar bone loss?")
RATINGS = [
    ("1", "No pathologic bone loss (crestal bone within normal limits)"),
    ("2", "Mild generalized horizontal bone loss"),
    ("3", "Localized bone loss (note the site/tooth below)"),
    ("4", "Moderate-to-severe bone loss"),
    ("5", "Cannot assess (image quality / positioning)"),
]

#sets how the questions and buttons look
CSS = """
*{box-sizing:border-box} body{font-family:system-ui,Arial,sans-serif;max-width:1040px;margin:0 auto;
padding:20px;color:#111;line-height:1.5} h1{font-size:1.4rem} .intro{background:#f4f7fb;border:1px solid #d6e0ef;
border-radius:8px;padding:14px 18px;margin:16px 0} .card{border:1px solid #ccc;border-radius:10px;padding:16px;
margin:22px 0;box-shadow:0 1px 3px rgba(0,0,0,.06)} .card h3{margin:0 0 8px} img{width:100%;height:auto;border:1px solid #333;
border-radius:4px;background:#000} .q{font-weight:600;margin:12px 0 6px} label.opt{display:block;padding:6px 8px;border-radius:6px;
cursor:pointer} label.opt:hover{background:#eef3fb} .row{display:flex;gap:24px;flex-wrap:wrap;align-items:center;margin-top:8px}
textarea{width:100%;min-height:42px;margin-top:6px;font-family:inherit;padding:6px} .bar{position:sticky;top:0;background:#fff;
border-bottom:2px solid #d6e0ef;padding:10px 0;margin-bottom:10px;z-index:5;display:flex;gap:16px;align-items:center}
button{background:#1a56db;color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:1rem;cursor:pointer}
button:disabled{background:#9db4e8;cursor:not-allowed} .count{font-weight:600} input[type=text]{padding:6px;font-size:1rem}
input[type=number].tcount{padding:6px 8px;font-size:1rem;width:150px} .hint{color:#555;font-size:.9rem}
"""

#handles the dentist's answers inside the browser
JS = """
const TOKEN = (new URLSearchParams(location.search)).get('token') || 'default';
const LS = 'boneloss_' + TOKEN;
const LOAD = Date.now();
const answeredAt = {};
function mark(id){ if(!(id in answeredAt)) answeredAt[id] = Math.round((Date.now()-LOAD)/1000); save(); progress(); }
function collect(){
  const cards = document.querySelectorAll('.card');
  const responses = [];
  cards.forEach(c=>{
    const id = c.dataset.id, order = +c.dataset.order;
    const r = c.querySelector('input[name="r_'+id+'"]:checked');
    const cf = c.querySelector('input[name="c_'+id+'"]:checked');
    const tc = c.querySelector('input[name="t_'+id+'"]');
    responses.push({order:order, item_id:id, rating:r?r.value:null,
                    confidence:cf?cf.value:null,
                    teeth_count:(tc && tc.value!=='')?+tc.value:null,
                    note:c.querySelector('textarea').value.trim(),
                    seconds:(id in answeredAt)?answeredAt[id]:null});
  });
  return responses;
}
function save(){   // autosave to localStorage so the dentist can close & resume
  try{ localStorage.setItem(LS, JSON.stringify(
    {name:document.getElementById('dname').value, responses:collect()})); }catch(e){}
}
function restore(){
  try{
    const s = JSON.parse(localStorage.getItem(LS)||'null'); if(!s) return;
    if(s.name) document.getElementById('dname').value = s.name;
    (s.responses||[]).forEach(x=>{
      if(x.rating){ const el=document.querySelector('input[name="r_'+x.item_id+'"][value="'+x.rating+'"]'); if(el){el.checked=true; answeredAt[x.item_id]=x.seconds;} }
      if(x.confidence){ const el=document.querySelector('input[name="c_'+x.item_id+'"][value="'+x.confidence+'"]'); if(el) el.checked=true; }
      if(x.teeth_count!=null){ const el=document.querySelector('input[name="t_'+x.item_id+'"]'); if(el) el.value=x.teeth_count; }
      if(x.note){ const t=document.querySelector('.card[data-id="'+x.item_id+'"] textarea'); if(t) t.value=x.note; }
    });
  }catch(e){}
}
function progress(){
  const cards = document.querySelectorAll('.card');
  let done = 0;
  cards.forEach(c=>{
    const hasR = c.querySelector('input[type=radio][name^=r_]:checked');
    const tc = c.querySelector('input[name^=t_]');
    if(hasR && tc && tc.value!=='') done++;   // both the bone rating and a tooth count
  });
  document.getElementById('count').textContent = done + ' / ' + cards.length + ' answered';
  document.getElementById('dl').disabled = (done < cards.length) || !document.getElementById('dname').value.trim();
}
// Web3Forms endpoint (same inbox as round-1 dentist survey), so submissions email
// straight to us. A local JSON download always fires too, as a backup.
const ACCESS_KEY = "613d029b-3294-425c-8238-c7941365c59f";
function buildPayload(){
  const responses = collect();
  return {survey:"boneloss_v1", token:TOKEN, dentist_name:document.getElementById('dname').value.trim(),
          started_at:new Date(LOAD).toISOString(), submitted_at:new Date().toISOString(),
          n_answered:responses.filter(x=>x.rating).length, responses:responses};
}
function saveLocal(out){
  const blob = new Blob([JSON.stringify(out,null,2)], {type:'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'boneloss_submission_'+TOKEN+'.json'; a.click();
}
async function submitAll(){
  const out = buildPayload(); saveLocal(out);           // backup copy always
  const st = document.getElementById('status'); st.textContent = 'Sending…';
  try{
    const r = await fetch('https://api.web3forms.com/submit', {method:'POST',
      headers:{'Content-Type':'application/json', Accept:'application/json'},
      body:JSON.stringify({access_key:ACCESS_KEY, subject:'Bone-loss survey — '+TOKEN,
                           from_name:'MMOral audit', payload:JSON.stringify(out)})});
    st.textContent = r.ok ? 'Sent — thank you! (a backup copy also downloaded)'
                          : 'Send failed — please email us the downloaded JSON file.';
  }catch(e){ st.textContent = 'Send failed — please email us the downloaded JSON file.'; }
}
document.addEventListener('DOMContentLoaded', ()=>{
  document.getElementById('tok').textContent = TOKEN;
  restore();
  document.getElementById('dname').addEventListener('input', ()=>{save();progress();});
  document.querySelectorAll('textarea').forEach(t=>t.addEventListener('input', save));
  document.querySelectorAll('input[name^=c_]').forEach(r=>r.addEventListener('change', save));
  document.querySelectorAll('input[name^=t_]').forEach(t=>t.addEventListener('input', ()=>{save();progress();}));
  progress();
});
"""


#takes off the label in front of the base64 text if it's there
def decode_jpeg(b64):
    cleaned = re.sub(r"^data:image/\w+;base64,", "", str(b64))
    return base64.b64decode(cleaned)


#5 bone loss choices and 3 levels of confidence per image
def render_rating_options(item_id):
    options = []
    for value, label in RATINGS:
        button = f'<label class="opt"><input type="radio" name="r_{item_id}" value="{value}" '
        button += f'onchange="mark(\'{item_id}\')"> {label}</label>'
        options.append(button)
    return "\n".join(options)


def render_confidence_options(item_id):
    #keep all three choices on one line
    options = ""
    for level in ("Low", "Medium", "High"):
        options += '<label class="opt" style="display:inline-block">'
        options += f'<input type="radio" name="c_{item_id}" value="{level}"> {level}</label>'
    return options


#also asks for the tooth count so we can check that on the same x-ray
def render_card(row, open_df, total):
    image_name = row["image_name"]
    image = open_df.loc[image_name, "image"]
    jpeg_bytes = decode_jpeg(image)
    encoded = base64.b64encode(jpeg_bytes).decode()
    uri = "data:image/jpeg;base64," + encoded
    item_id = row.item_id
    order = int(row.survey_order)
    options = render_rating_options(item_id)
    confidence = render_confidence_options(item_id)
    return f"""
<div class="card" data-id="{item_id}" data-order="{order}">
  <h3>Radiograph {order} of {total}</h3>
  <img src="{uri}" alt="panoramic radiograph {order}">
  <div class="q">{QUESTION}</div>
  {options}
  <div class="row"><span class="hint">Confidence:</span> {confidence}</div>
  <div class="q">How many teeth are present in this radiograph? (your best count)</div>
  <div class="row"><input type="number" name="t_{item_id}" min="0" max="32" step="1" placeholder="count, e.g. 28" class="tcount">
  <span class="hint">count natural teeth you can see; roots/implants optional in the note</span></div>
  <textarea placeholder="Optional: site of bone loss, missing teeth, or any caveat"></textarea>
</div>"""


#one card for each x-ray the dentist reviews
def build_cards(man, open_df):
    cards = []
    for _, row in man.iterrows():
        cards.append(render_card(row, open_df, len(man)))
    return cards


#puts the instructions, progress bar and cards togther with the submit buttons
def render_page(man, cards):
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alveolar bone-level survey</title><style>{CSS}</style></head><body>
<h1>Dental radiograph assessment</h1>
<div class="intro">
<p>Thank you for helping again. This is a short, focused follow-up to the earlier survey. For each of
<b>{len(man)}</b> panoramic radiographs, please tell us two things, judging from the image alone:
(1) the <b>alveolar bone level</b>, and (2) <b>how many teeth are present</b>. There are no trick questions
and no time limit; about 15 to 20 minutes is typical.</p>
<p>For each radiograph, choose the bone-level option that best matches what you see, add your confidence,
enter your best tooth count, and note anything useful (site of bone loss, missing teeth). When every image
is answered, enter your name and click <b>Submit responses</b>.</p>
<p class="hint">Both the bone rating and a tooth count are needed on each image before you can submit.</p>
<label>Your name: <input type="text" id="dname" placeholder="e.g. Dr. Sandeep"></label>
</div>
<div class="bar"><span class="count" id="count"></span>
<span class="hint">ID: <b id="tok"></b></span>
<button id="dl" onclick="submitAll()" disabled>Submit responses</button>
<span class="hint" id="status"></span></div>
{''.join(cards)}
<div class="bar"><span class="count">All done?</span>
<button onclick="submitAll()">Submit responses</button></div>
<script>{JS}</script></body></html>"""


#saves the x-rays in survey order inside one html file
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    man = pd.read_csv(os.path.join(repo, MANIFEST)).sort_values("survey_order")
    open_df = pd.read_parquet(os.path.join(repo, OPEN)).drop_duplicates("image_name").set_index("image_name")

    cards = build_cards(man, open_df)
    html = render_page(man, cards)

    outp = os.path.join(repo, OUT)
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        f.write(html)
    size_mb = os.path.getsize(outp) / 1e6
    print(f"wrote {OUT} ({size_mb:.1f} MB, {len(man)} images embedded, blind: no key/model/bucket)")


if __name__ == "__main__":
    main()
