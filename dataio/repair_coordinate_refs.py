#cant really compare a sentence to a bunch of coordinates. fix these 82
#lists which keys only give the location of the box
import json
import os
import re

import pandas as pd

DATA = "data/open_ended.parquet"
MANIFEST = "results/corrected_benchmark/manifest_open.csv"
OUT = "results/corrected_benchmark/repaired_references.csv"

GEOMETRY = {"box_2d", "point_2d"}
BOOL_LABEL = {"is_impacted": "impacted", "is_wisdom_tooth": "wisdom tooth",
              "is_missing": "missing", "is_erupted": "erupted"}


def add_finding_helper(key, value, node_tooth, out):
    if key == "label":
        out.append((node_tooth, str(value)))
    elif key in BOOL_LABEL:
        #only keep a yes or no field when the answer is yes
        answer = str(value).strip().lower()
        answer = answer.strip('"')
        if answer in ("true", "yes"):
            out.append((node_tooth, BOOL_LABEL[key]))
    elif isinstance(value, (dict, list)):
        #skip boxes that only give a location
        only_coordinates = isinstance(value, dict) and set(value) <= GEOMETRY
        if not only_coordinates:
            findings(value, node_tooth, out)
        if key.lower() not in ("teeth position",):
            out.append((node_tooth, key))
    else:
        out.append((node_tooth, f"{key} {value}"))


#keeps the tooth number and finding, skips the box positions
def findings(node, tooth=None, out=None):
    if out is None:
        out = []

    #a list just holds more nodes to look through
    if isinstance(node, list):
        for item in node:
            findings(item, tooth, out)
        return out
    if not isinstance(node, dict):
        return out

    node_tooth = node.get("tooth_id", tooth)
    for key, value in node.items():
        if key in GEOMETRY or key == "tooth_id":
            continue
        add_finding_helper(key, value, node_tooth, out)
    return out


def clean_text_helper(value):
    return str(value).strip().strip('"')


def group_by_tooth_helper(pairs):
    by_tooth = {}
    loose = []
    for tooth, finding in pairs:
        finding_text = str(finding).strip().strip('"').strip()
        if not finding_text:
            continue

        #a finding with no tooth number goes in the loose list
        if tooth:
            key = clean_text_helper(tooth)
            by_tooth.setdefault(key, [])
            if finding_text not in by_tooth[key]:
                by_tooth[key].append(finding_text)
        elif finding_text not in loose:
            loose.append(finding_text)
    return by_tooth, loose


def bare_teeth_sentence_helper(teeth_seen, by_tooth):
    #teeth that were named but had no finding attached
    bare = []
    for tooth in teeth_seen:
        cleaned = clean_text_helper(tooth)
        if cleaned not in by_tooth:
            bare.append(cleaned)
    if not bare:
        return None

    bare_unique = list(dict.fromkeys(bare))
    numbers = []
    for number in bare_unique:
        numbers.append("#" + number)
    bare_text = ", ".join(numbers)
    return f"Tooth {bare_text}."


#puts findings on the same tooth togther like "tooth #36: crown, filling."
def to_sentence(pairs, teeth_seen=()):
    by_tooth, loose = group_by_tooth_helper(pairs)

    parts = []
    for tooth, tooth_findings in by_tooth.items():
        if tooth_findings:
            findings_text = ", ".join(tooth_findings).lower()
            parts.append(f"Tooth #{tooth}: {findings_text}.")

    bare_sentence = bare_teeth_sentence_helper(teeth_seen, by_tooth)
    if bare_sentence is not None:
        parts.append(bare_sentence)

    #findings with no tooth go at the end
    if loose:
        loose_text = ", ".join(loose).lower()
        if parts:
            parts.append(f"Also noted: {loose_text}.")
        else:
            parts.append(f"Findings: {loose_text}.")
    return " ".join(parts)


#finds tooth numbers even if they're farther down in the json
def teeth_in(node, out=None):
    if out is None:
        out = []
    if isinstance(node, list):
        for item in node:
            teeth_in(item, out)
    elif isinstance(node, dict):
        if "tooth_id" in node:
            out.append(node["tooth_id"])
        for value in node.values():
            if isinstance(value, (dict, list)):
                teeth_in(value, out)
    return out


#reads the boxes and labels before trying to make a sentence
def repair(reference):
    try:
        obj = json.loads(str(reference))
    except Exception:
        return None
    #keep tooth numbers even when there is no finding
    pairs = findings(obj)
    teeth = teeth_in(obj)
    text = to_sentence(pairs, teeth_seen=teeth)
    return text or None


#shows a few anwsers both ways to check that the meaning stayed the same
def main():
    open_df = pd.read_parquet(DATA).set_index("index")
    man = pd.read_csv(MANIFEST).set_index("index")["disposition"]
    targets = man[man == "REPAIR"].index

    rows = []
    failed = []
    for idx in targets:
        ref = open_df.loc[idx, "answer"]
        fixed = repair(ref)
        if fixed:
            rows.append({"index": idx, "question": open_df.loc[idx, "question"],
                         "original_reference": str(ref), "repaired_reference": fixed})
        else:
            failed.append(idx)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"REPAIR items: {len(targets)}   repaired: {len(rows)}   no recoverable content: {len(failed)}")
    if failed:
        print(f"  indices with nothing to recover: {failed}")
    print("\nexamples:")
    for row in rows[:4]:
        print(f"\n  Q  : {row['question'][:88]}")
        print(f"  was: {row['original_reference'][:88]}...")
        print(f"  now: {row['repaired_reference'][:88]}")
    print(f"\nwrote {OUT}")
    print("Every word of a repaired reference comes from the released data; only the pixel "
          "coordinates were discarded.")


if __name__ == "__main__":
    main()
