#a quesiton can have more than one problem so the order of these rules matters
#checks for coordinates in the question or key and wording about bone loss
import datetime
import json
import os
import re
import sys

import pandas as pd

script_path = os.path.abspath(__file__)
HERE = os.path.dirname(script_path)
REPO = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "_generated")
REL_DIR = os.path.join(REPO, "results", "corrected_benchmark")
sys.path.insert(0, HERE)
from question_concreteness import classify

COORD_IN_QUESTION = r"\[\s*\d+\s*,\s*\d+"
COORD_REFERENCE = r"box_2d|point_2d"
BONE_LOSS_DEFAULT = r"no apparent bone loss"


#looks for tooth numbers like #14 in the choices too
def tooth_codes(*texts):
    out = []
    #a question can name more than one tooth
    for text in texts:
        matches = re.findall(r"#(\d{1,2})", str(text))
        for number in matches:
            out.append(int(number))
    return out


def row_tooth_codes(row):
    return tooth_codes(row.question, row.option1, row.option2, row.option3, row.option4)


def is_ambiguous_code_list(codes):
    if not codes:
        return False
    for c in codes:
        if not (11 <= c <= 32):
            return False
    return True


#drop questions with pixel positions, flag unclear tooth numbers or bone loss
def closed_dispositions(cl):
    q = cl.question.astype(str)
    drop = q.str.contains(COORD_IN_QUESTION, regex=True)
    codes = cl.apply(row_tooth_codes, axis=1)
    ambiguous = codes.map(is_ambiguous_code_list)
    boneloss = q.str.contains("bone loss", case=False)
    d = pd.Series("KEEP", index=cl.index)
    d[ambiguous | boneloss] = "FLAG"
    d[drop] = "DROP"
    return d, {"coord_in_question": int(drop.sum()), "ambiguous_codes": int(ambiguous.sum()),
               "bone_loss_items": int(boneloss.sum())}


#4 questions had to be sorted by hand since the keywords got them wrong
ASKS_POSITION = r"output the position|positions? of|locate|bounding box|coordinates"

OVERRIDES = {
    444: ("KEEP", "'Describe the status of the wisdom teeth' — reference names which teeth are "
                  "erupted vs impacted, fully determinate. This is the benchmark paper's own "
                  "worked example of a free-text question; calling it vague was plainly wrong."),
    378: ("KEEP", "'Describe the pathological findings in the report' — reference names tooth #37 "
                  "and a specific lesion, so it is checkable."),
    124: ("REPAIR", "reference is a coordinate box list, so it belongs with the other "
                    "coordinate-reference items rather than with the captions."),
    485: ("REPAIR", "reference is a coordinate box list (and lists one finding for a question "
                    "asking for all of them)."),
}


def apply_hand_overrides_helper(d):
    #the hand checked questions win over the keyword rules
    for idx, (disp, _reason) in OVERRIDES.items():
        if idx in d.index:
            d[idx] = disp


def split_repair_group_helper(op, ref, d):
    #a repair item can turn out to be a real location question or broken json
    malformed = ~ref.map(_parses)
    spatial = op.question.str.contains(ASKS_POSITION, case=False, regex=True)
    is_rep = d == "REPAIR"
    d[is_rep & spatial] = "SPATIAL"
    d[is_rep & malformed] = "MALFORMED"


def override_actions_helper():
    #save the final decision for each hand checked item
    overrides = {}
    for item, decision in OVERRIDES.items():
        action, reason = decision
        overrides[str(item)] = action
    return overrides


#later rules can change the group a free text question was put in earlier
def open_dispositions(op):
    bucket = op.question.map(classify)
    ref = op.answer.astype(str)
    coordref = ref.str.contains(COORD_REFERENCE, case=False, regex=True)
    boneloss = ref.str.contains(BONE_LOSS_DEFAULT, case=False)

    #start everything as keep, then apply the rules in order
    d = pd.Series("KEEP", index=op.index)
    d[boneloss] = "FLAG"
    d[coordref] = "REPAIR"
    d[bucket == "Vague"] = "SEPARATE"
    apply_hand_overrides_helper(d)
    split_repair_group_helper(op, ref, d)

    #count how many questions each rule touched
    info = {}
    info["coord_reference"] = int(coordref.sum())
    info["bone_loss_reference"] = int(boneloss.sum())
    vague = bucket == "Vague"
    info["vague"] = int(vague.sum())
    info["hand_overrides"] = override_actions_helper()
    return d, bucket, info


#checks if the reference is actually readable json. one curly quote can break it
def _parses(s):
    try:
        json.loads(str(s))
        return True
    except Exception:
        return False


#shows what each group means and how many questions ended up there
ORDER = ["KEEP", "REPAIR", "FLAG", "SPATIAL", "MALFORMED", "SEPARATE", "DROP"]
MEANING = {
    "KEEP": "usable as released",
    "REPAIR": "answer is buried in a coordinate list; a script can unwrap it into a sentence",
    "FLAG": "usable, but the reference says 'no apparent bone loss', the one error the dentist confirmed",
    "SPATIAL": "question genuinely asks for a location; the reference is right, the text judge is wrong for it",
    "MALFORMED": "reference is not valid JSON (a stray curly quote), so it cannot be unwrapped automatically",
    "SEPARATE": "no single right answer; score as writing, not as reading",
    "DROP": "unanswerable: asks about a box at coordinates that are not on the image",
}


def table(d, total, title):
    lines = [f"| {title} | items | share | disposition |", "|:--|--:|--:|:--|"]
    for k in ORDER:
        n = int((d == k).sum())
        if n:
            lines.append(f"| **{k.title()}** | {n} | {100*n/total:.1f}% | {MEANING[k]} |")
    lines.append(f"| *total* | {total} | 100% | |")
    return lines


#saves which group each quesiton belongs to so we can look it up later
def write_manifests(cl, op, cd, od, bucket):
    closed_manifest = pd.DataFrame({"index": cl["index"], "disposition": cd.values,
                                     "rebalanced_key": True})
    closed_manifest.to_csv(os.path.join(REL_DIR, "manifest_closed.csv"), index=False)
    open_manifest = pd.DataFrame({"index": op["index"], "concreteness": bucket.values,
                                   "disposition": od.values})
    open_manifest.to_csv(os.path.join(REL_DIR, "manifest_open.csv"), index=False)


def count_groups_helper(labels, groups):
    #include groups with zero questions
    counts = {}
    for group in groups:
        matches = labels == group
        counts[group] = int(matches.sum())
    return counts


#keeps the counts together for the paper tables
def build_values(cl, op, cd, od, bucket, cinfo, oinfo, stamp):
    closed = {"total": len(cl)}
    closed.update(count_groups_helper(cd, ORDER))
    closed["detail"] = cinfo
    closed["note"] = "every KEEP/FLAG item is additionally re-keyed onto the position-balanced key (§5.3)"

    written = {"total": len(op)}
    written.update(count_groups_helper(od, ORDER))
    written["detail"] = oinfo
    groups = ["Concrete", "Broad", "Vague"]
    written["concreteness"] = count_groups_helper(bucket, groups)

    vals = {
        "closed": closed,
        "open": written,
        "_generator": "paper_analysis/corrected_benchmark.py", "_generated_utc": stamp,
        "_source": ["data/closed_ended.parquet", "data/open_ended.parquet"],
    }
    #check the concrete questions separately
    concrete = bucket == "Concrete"
    clean = concrete & (od == "KEEP")
    repair = concrete & (od == "REPAIR")
    written["concrete_and_clean"] = int(clean.sum())
    written["concrete_but_coordinate_reference"] = int(repair.sum())
    return vals


def make_header_helper(stamp):
    #this note goes at the top of both tables
    prov = (f"<!-- GENERATED by paper_analysis/corrected_benchmark.py on {stamp}. "
            f"Do not hand-edit; run `python -m paper_analysis.corrected_benchmark`. -->")
    return prov


def save_table_helper(filename, text):
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def show_summary_helper(vals, total_open):
    written = vals["open"]
    concrete = written["concreteness"]["Concrete"]
    with_boxes = written["concrete_but_coordinate_reference"]
    concrete_clean = written["concrete_and_clean"]
    percent = 100 * concrete_clean / total_open

    print(f"free-text: {concrete} questions are 'concrete', but "
          f"{with_boxes} of those have a raw coordinate-box "
          f"reference, leaving {concrete_clean} concrete AND defect-free "
          f"({percent:.0f}% of the half).")
    print(f"\nwrote {OUT_DIR}/corrected_benchmark_*_table.md, .values.json")
    print(f"wrote {REL_DIR}/manifest_{{closed,open}}.csv  (the release artifact)")


#writes both tables and the actual lists of questions behind them
def main():
    #sort both halves of the benchmark into groups
    cl = pd.read_parquet(os.path.join(REPO, "data/closed_ended.parquet"))
    op = pd.read_parquet(os.path.join(REPO, "data/open_ended.parquet"))
    cd, cinfo = closed_dispositions(cl)
    od, bucket, oinfo = open_dispositions(op)

    #use the same time on every file
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.isoformat(timespec="seconds")
    prov = make_header_helper(stamp)
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REL_DIR, exist_ok=True)

    #one table for each half
    closed_lines = table(cd, len(cl), "Multiple-choice half (491)")
    open_lines = table(od, len(op), "Free-text half (578)")
    closed_md = "\n".join([prov] + closed_lines) + "\n"
    open_md = "\n".join([prov] + open_lines) + "\n"
    save_table_helper("corrected_benchmark_closed_table.md", closed_md)
    save_table_helper("corrected_benchmark_open_table.md", open_md)

    #save the question lists and the numbers
    write_manifests(cl, op, cd, od, bucket)
    vals = build_values(cl, op, cd, od, bucket, cinfo, oinfo, stamp)
    json.dump(vals, open(os.path.join(OUT_DIR, "corrected_benchmark.values.json"), "w"), indent=2)

    print(closed_md)
    print(open_md)
    show_summary_helper(vals, len(op))


if __name__ == "__main__":
    main()
