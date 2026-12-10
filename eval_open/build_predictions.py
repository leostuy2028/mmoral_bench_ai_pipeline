#same answer twice, once with coords and once without
#these keys are just positions so skip them in the written asnwer
import re
import json
import random
import pandas as pd
from pathlib import Path

DATA = "data/open_ended.parquet"
OUT = "eval_open/predictions.parquet"

_GEOM_KEYS = {"point_2d", "box_2d", "tooth_id", "label", "is_impacted",
              "is_wisdom_tooth", "Teeth position"}
_IMG_W, _IMG_H = 2900, 1300


#checks for box_2d or point_2d inside a list or dictionary
def is_coord_ref(answer):
    text = str(answer).strip()
    return (text.startswith("[") or text.startswith("{")) and ("box_2d" in text or "point_2d" in text)


def _flag_true(text, key):
    return bool(re.search(rf'"{key}"\s*:\s*"?[Tt]rue"?', text))


def _flag_false(text, key):
    return bool(re.search(rf'"{key}"\s*:\s*"?[Ff]alse"?', text))


#turns the tooth number and finding into a sentence without the box
def tooth_numbers_helper(ids):
    #print each tooth once, in number order
    teeth = set()
    for tooth_id in ids:
        teeth.add(f"#{tooth_id}")
    return sorted(teeth, key=lambda tooth: int(tooth[1:]))


def find_findings_helper(text):
    #a finding is a key that has a box or point under it
    labels = re.findall(r'"label"\s*:\s*"([^"]+)"', text)
    finding_keys = re.findall(r'"([^"]+)"\s*:\s*\{\s*"(?:box_2d|point_2d)"', text)
    findings = []
    for key in finding_keys:
        if key not in _GEOM_KEYS:
            findings.append(key)

    #add the labels that are not already in the list
    extra_labels = []
    for label in labels:
        if label not in findings:
            extra_labels.append(label)
    findings.extend(extra_labels)
    return findings


def find_flags_helper(text):
    flags = []
    if _flag_true(text, "is_wisdom_tooth"):
        flags.append("wisdom tooth")
    if _flag_true(text, "is_impacted"):
        flags.append("impacted")
    elif _flag_false(text, "is_impacted"):
        flags.append("not impacted")
    return flags


def find_teeth_helper(text, question):
    tooth_ids = re.findall(r'"tooth_id"\s*:\s*"?(\d+)"?', text)
    teeth = tooth_numbers_helper(tooth_ids)

    #use the tooth numbers in the question if the answer has none
    if not teeth:
        q_teeth = re.findall(r"#(\d{1,2})", str(question))
        teeth = tooth_numbers_helper(q_teeth)
    return teeth


def coord_ref_to_prose(raw, question=""):
    text = str(raw)
    findings = find_findings_helper(text)
    flags = find_flags_helper(text)
    teeth = find_teeth_helper(text, question)

    #put the teeth first, then the findings and flags
    parts = []
    if teeth:
        if len(teeth) > 1:
            parts.append("Teeth " + ", ".join(teeth))
        else:
            parts.append("Tooth " + teeth[0])
    if findings:
        parts.append("findings: " + ", ".join(dict.fromkeys(findings)))
    if flags:
        parts.append(", ".join(dict.fromkeys(flags)))
    prose = "; ".join(parts).strip()
    if prose:
        return prose
    return "The indicated tooth is present and localized on the radiograph."


#seed it so we get the same random box everytime
def _synthetic_box(rng):
    left = rng.randint(0, _IMG_W - 200)
    top = rng.randint(0, _IMG_H - 200)
    return [left, top, left + rng.randint(60, 180), top + rng.randint(60, 180)]


def prose_ref_add_coords(text, index):
    rng = random.Random(index)
    teeth = re.findall(r"#(\d{1,2})", str(text))
    teeth = list(dict.fromkeys(teeth))
    if not teeth:
        points = [{"point_2d": [rng.randint(0, _IMG_W), rng.randint(0, _IMG_H)]} for _ in range(2)]
        return f"{text} {json.dumps(points)}"
    boxes = [{"tooth_id": tooth, "box_2d": _synthetic_box(rng)} for tooth in teeth]
    return f"{text} {json.dumps(boxes)}"


#saves both versions next to the same question and reference
def build():
    df = pd.read_parquet(DATA)
    rows = []
    for _, row in df.iterrows():
        ground_truth = row["answer"]
        coord = is_coord_ref(ground_truth)
        if coord:
            pred_prose = coord_ref_to_prose(ground_truth, row["question"])
            pred_coords = str(ground_truth).strip()
        else:
            pred_prose = str(ground_truth).strip()
            pred_coords = prose_ref_add_coords(ground_truth, int(row["index"]))
        rows.append({
            "index": int(row["index"]),
            "question": row["question"],
            "answer": str(ground_truth),
            "category": row["category"],
            "ref_type": "coord_ref" if coord else "prose_ref",
            "pred_prose": pred_prose,
            "pred_coords": pred_coords,
        })
    out = pd.DataFrame(rows)
    Path("eval_open").mkdir(exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(out)} items "
          f"({(out.ref_type=='coord_ref').sum()} coord_ref, "
          f"{(out.ref_type=='prose_ref').sum()} prose_ref)")
    return out


#shows an example of each so we can compare the wording
if __name__ == "__main__":
    out = build()
    print("\n=== coord_ref example ===")
    ex = out[out.ref_type == "coord_ref"].iloc[0]
    print("Q     :", ex.question[:90])
    print("GT    :", ex.answer[:120])
    print("prose :", ex.pred_prose)
    print("coords:", ex.pred_coords[:120])
    print("\n=== prose_ref example ===")
    ex = out[out.ref_type == "prose_ref"].iloc[1]
    print("Q     :", ex.question[:90])
    print("GT    :", ex.answer[:120])
    print("prose :", ex.pred_prose)
    print("coords:", ex.pred_coords)
