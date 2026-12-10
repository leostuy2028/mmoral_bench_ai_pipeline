#saves just the edits to the benchmark so we can see what changed
#finds the project from this file's location
import datetime
import json
import os
import subprocess

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
VERSION = "0.1.0"

#mathces each decision like keep or drop with why it was made
REASON = {
    "KEEP": "no defect found by inspection of the released files",
    "REPAIR": "reference answer was a coordinate list; rewritten as the sentence it encodes",
    "FLAG": "kept and scored, but sits on ground known to be unreliable (see flag_reason)",
    "SPATIAL": "question asks for a location; score by box overlap, not by a text judge",
    "MALFORMED": "reference answer is not valid JSON in the released file; left unchanged",
    "SEPARATE": "no determinate answer; score as writing quality, never as reading accuracy",
    "DROP": "unanswerable: asks about a box at coordinates that do not appear on the image",
}


#saves which version of the code made the files
def p(*rel):
    return os.path.join(REPO, *rel)


def git_commit():
    try:
        command = ["git", "rev-parse", "--short", "HEAD"]
        output = subprocess.check_output(command, cwd=REPO)
        return output.decode().strip()
    except Exception:
        return "unknown"


#counts how many questions got each label
def disposition_counts(df):
    counts = {}
    labels = df["disposition"]
    groups = sorted(set(labels))
    for group in groups:
        matches = labels == group
        counts[group] = int(matches.sum())
    return counts


def reasons_helper(labels):
    #give each question the reason for its label
    reasons = []
    for label in labels:
        reasons.append(REASON[label])
    return reasons

#checks bone loss first so the otehr warning could get skipped
def closed_flag_reason(question_text, disposition):
    if "bone loss" in question_text:
        return "bone loss: the one topic the dentist audit found the key repeatedly wrong on"
    if disposition == "FLAG":
        return ("tooth codes are valid in BOTH the FDI and US Universal systems and mean "
                "different teeth in each; the benchmark never states which it uses")
    return ""


#keeps the new letter with the question it belongs to
def build_closed_table(closed_df, shuffled_df, manifest_closed):
    #use the question number to match the two keys
    original = closed_df.set_index("index")
    balanced = shuffled_df.set_index("index")
    original_key = original["answer"]
    balanced_key = balanced["answer"]
    questions = original["question"]
    closed = pd.DataFrame({
        "index": manifest_closed.index,
        "disposition": manifest_closed["disposition"].values,
        "reason": reasons_helper(manifest_closed["disposition"]),
        "original_answer": original_key.reindex(manifest_closed.index).values,
        "balanced_answer": balanced_key.reindex(manifest_closed.index).values,
    })
    question_text = questions.reindex(manifest_closed.index).astype(str).str.lower()
    flag_reasons = []
    for text, disposition in zip(question_text, closed["disposition"]):
        flag_reasons.append(closed_flag_reason(text, disposition))
    closed["flag_reason"] = flag_reasons
    closed["in_reading_score"] = closed["disposition"] != "DROP"
    return closed


#if the question asks where something is, check how well the boxes overlap
def score_track_for(disposition):
    if disposition == "SEPARATE":
        return "writing"
    if disposition == "SPATIAL":
        return "overlap"
    if disposition == "MALFORMED":
        return "excluded"
    return "reading"


#keeps the repaired answer with teh original question and marks how to score it
def build_open_table(manifest_open, repaired):
    opened = pd.DataFrame({
        "index": manifest_open.index,
        "concreteness": manifest_open["concreteness"].values,
        "disposition": manifest_open["disposition"].values,
        "reason": reasons_helper(manifest_open["disposition"]),
    })
    opened["repaired_reference"] = repaired["repaired_reference"].reindex(manifest_open.index).fillna("").values
    opened["reference_changed"] = opened["repaired_reference"] != ""
    opened["in_reading_score"] = ~opened["disposition"].isin(["SEPARATE", "SPATIAL", "MALFORMED"])
    score_tracks = []
    for disposition in opened["disposition"]:
        score_tracks.append(score_track_for(disposition))
    opened["score_track"] = score_tracks
    return opened


#records the files and settings used to make this version
def build_version_info(closed, opened):
    return {
        "name": "MMOral-Bench (curated)",
        "version": VERSION,
        "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "source_dataset": "OralGPT/MMOral-OPG-Bench (HuggingFace, MIT licence)",
        "source_commit_hash": "[verify: record the HF dataset commit at download time]",
        "built_from_code_commit": git_commit(),
        "form": "patch, not a fork: dispositions + corrected key + repaired references. No images.",
        "closed": {"total": int(len(closed)),
                   **disposition_counts(closed),
                   "in_reading_score": int(closed.in_reading_score.sum())},
        "open": {"total": int(len(opened)),
                 **disposition_counts(opened),
                 "in_reading_score": int(opened.in_reading_score.sum()),
                 "references_rewritten": int(opened.reference_changed.sum())},
        "generators": ["paper_analysis/corrected_benchmark.py",
                       "dataio/repair_coordinate_refs.py",
                       "dataio/prepare_datasets.py",
                       "curated/build_curated.py"],
    }


#checks how many questions still count and how many answers we fixed
def print_summary(meta, closed, opened):
    closed_dispositions = {}
    for key, value in meta["closed"].items():
        if key.isupper():
            closed_dispositions[key] = value
    print(f"MMOral-Bench (curated) v{VERSION}")
    print(f"  multiple choice: {meta['closed']['in_reading_score']} of {len(closed)} scored "
          f"({closed_dispositions})")
    print(f"  free text      : {meta['open']['in_reading_score']} of {len(opened)} in the reading score, "
          f"{meta['open']['references_rewritten']} references rewritten")
    print(f"  wrote curated/mmoral_curated_closed.csv, mmoral_curated_open.csv, VERSION.json")


#saves both tables and the info for this verison
def main():
    closed_df = pd.read_parquet(p("data/closed_ended.parquet"))
    shuffled_df = pd.read_parquet(p("data/closed_ended_shuffled.parquet"))
    pd.read_parquet(p("data/open_ended.parquet"))
    manifest_closed = pd.read_csv(p("results/corrected_benchmark/manifest_closed.csv")).set_index("index")
    manifest_open = pd.read_csv(p("results/corrected_benchmark/manifest_open.csv")).set_index("index")
    repaired = pd.read_csv(p("results/corrected_benchmark/repaired_references.csv")).set_index("index")

    closed = build_closed_table(closed_df, shuffled_df, manifest_closed)
    closed.to_csv(os.path.join(HERE, "mmoral_curated_closed.csv"), index=False)

    opened = build_open_table(manifest_open, repaired)
    opened.to_csv(os.path.join(HERE, "mmoral_curated_open.csv"), index=False)

    meta = build_version_info(closed, opened)
    with open(os.path.join(HERE, "VERSION.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print_summary(meta, closed, opened)


if __name__ == "__main__":
    main()
