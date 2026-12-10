#sets aside 50 possible examples
import json
import os
import random
import argparse
import sys
import pandas as pd
from dataio.data_loader import load_closed
from prompts.gemini import build_prompt
from clients import gemini_client
from clients.errors import APICallFailed
from utils import results_io

POOL_SIZE = 50


#picks k examples from the same category. cant show it the question we're testing
def get_examples(pool_df, test_row, k, seed=None):
    if k == 0:
        return []

    same_cat = pool_df[pool_df["category"] == test_row["category"]]
    overlap = set(same_cat["index"]) & {test_row["index"]}
    assert len(overlap) == 0, f"DATA CONTAMINATION: index {overlap} in both pool and test"

    if len(same_cat) == 0:
        return []

    rng = random.Random(seed)
    n = min(k, len(same_cat))
    sample_seed = rng.randint(0, 2**31)
    examples = same_cat.sample(n=n, random_state=sample_seed)
    return examples.to_dict("records")


#checks how often it picked each letter along with how many it got right
def print_summary(df, model, k):
    accuracy = df["correct"].mean() * 100
    print(f"\n{'='*55}")
    print(f"Model    : {model}")
    print(f"Shot     : {k}-shot")
    print(f"Overall  : {accuracy:.2f}%")
    #count the predictions for each letter
    letters = {}
    for letter in "ABCD":
        matches = df["predicted"] == letter
        letters[letter] = int(matches.sum())
    print(f"Pred A/B/C/D: {letters}    "
          f"Unparseable (scored wrong): {df['predicted'].isna().mean()*100:.1f}%")
    if "refused" in df:
        print(f"Refusals : {df['refused'].mean()*100:.1f}%")
    print(f"           paper closed-ended refs: Gemini-2.0-Flash 41.20 (RETIRED, not this model),")
    print(f"           GPT-4o 45.40, Claude-3.7-Sonnet 41.40  — gemini-2.5-flash is a NEW data point")
    print(f"\nBy category:")
    cat_acc = df.groupby("category")["correct"].mean() * 100
    for cat, acc in cat_acc.sort_values(ascending=False).items():
        n = len(df[df["category"] == cat])
        print(f"  {cat:<40} {acc:.1f}%  (n={n})")


#skips the questions gemini already answered
def _load_done(results_path, total):
    if os.path.exists(results_path):
        done = pd.read_csv(results_path)
        done_indices = set(done["index"].tolist())
        print(f"Resuming — {len(done_indices)}/{total} already done")
    else:
        done = pd.DataFrame()
        done_indices = set()
    return done, done_indices


#saves every 10 so at most we lose 9 answers
def _checkpoint(done, results, results_path):
    if len(results) % 10 == 0:
        new_rows = pd.DataFrame(results)
        combined = pd.concat([done, new_rows], ignore_index=True)
        combined.to_csv(results_path, index=False)


#looks up the detector's teeth for this x-ray
def _chart_for(dmap, row):
    if not dmap:
        return None
    key = row.get("file_name") or row.get("image_id")
    entry = dmap.get(str(key))
    if not entry:
        return None
    from detector.tooth_chart import build_chart
    return build_chart(entry)


#diffrent questions could still use the same x-ray after the split
def _split_pool_and_test(full_df, k, pool_images, start, limit):
    if pool_images:
        ids = full_df["image_id"].drop_duplicates().tolist()
        pool_ids = set(ids[:pool_images])
        pool_df = full_df[full_df["image_id"].isin(pool_ids)].copy()
        test_df = full_df[~full_df["image_id"].isin(pool_ids)].copy()
        assert not (set(pool_df["image_id"]) & set(test_df["image_id"])), "image leak between pool and test"
        print(f"[image-disjoint few-shot] pool: {pool_df['image_id'].nunique()} images / "
              f"{len(pool_df)} exemplars | test: {test_df['image_id'].nunique()} images / {len(test_df)} questions")
    elif k > 0:
        pool_df = full_df.iloc[:POOL_SIZE].copy()
        test_df = full_df.iloc[POOL_SIZE:].copy()
    else:
        pool_df = full_df.iloc[:0].copy()
        test_df = full_df.copy()

    if limit:
        end = start + limit
    else:
        end = None
    test_df = test_df.iloc[start:end]
    return pool_df, test_df


#saves the whole reply incase we change the parser later
def _result_row(row, predicted, raw, correct, refused, examples):
    return {
        "index": row["index"],
        "file_name": row["file_name"],
        "category": row["category"],
        "question": row["question"],
        "answer": row["answer"],
        "predicted": predicted,
        "raw_response": raw,
        "correct": correct,
        "refused": refused,
        "n_examples": len(examples),
    }


#shows how many are done and the score so far
def _report_progress(done, results, done_indices, total, row, correct, predicted):
    completed = len(done_indices) + len(results)
    all_so_far = pd.concat([done, pd.DataFrame(results)], ignore_index=True)
    running_acc = all_so_far["correct"].mean() * 100
    if correct:
        status = "OK"
    else:
        status = f"WRONG (got {predicted}, expected {row['answer']})"
    line = f"[{completed}/{total}] {status} | {row['category']} | acc so far: {running_acc:.1f}%"
    print(line)

    with open("results/progress_gemini.txt", "w") as f:
        f.write(line + "\n")


#saves the exact command with the resutls so we can repeat the run
def _fill_meta(meta, final, model, mode, cot, thinking_budget, data_path):
    meta = dict(meta or {})
    meta.setdefault("model", model)
    if cot:
        style = "cot"
    else:
        style = "direct"
    meta.setdefault("config", f"{mode} {style} think={thinking_budget}")
    meta.setdefault("dataset", os.path.basename(data_path))
    meta["n"] = int(len(final))
    meta["accuracy_pct"] = round(float(final["correct"].mean() * 100), 2)
    meta.setdefault("command", "python " + " ".join(sys.argv))
    return meta


def ask_model_helper(row, parts, thinking_budget, cot):
    #a failed call returns nothing, so the question is tried again next run
    try:
        predicted, raw = gemini_client.call(parts, thinking_budget=thinking_budget, cot=cot)
    except APICallFailed as e:
        print(f"  [SKIP index {row['index']}] {e}")
        return None
    return predicted, raw


#loads the questions and checks where the last run stopped
def run(model, k, results_path, data_path="data/closed_ended.parquet",
        limit=None, start=0, thinking_budget=None, cot=False, mode="house", meta=None,
        context=None, max_image_px=None, crops=False, pool_images=None, visual_exemplars=None,
        detector_map=None, no_image=False):
    gemini_client.MODEL = model

    from dataio import eval_data
    full_df = eval_data.read_closed(data_path)
    pool_df, test_df = _split_pool_and_test(full_df, k, pool_images, start, limit)

    os.makedirs("results", exist_ok=True)
    done, done_indices = _load_done(results_path, len(test_df))

    results = []

    #if gemini's call fails, print skip so it can try that question next run
    for _, row in test_df.iterrows():
        if row["index"] in done_indices:
            continue

        examples = get_examples(pool_df, row, k=k, seed=int(row["index"]))
        parts = build_prompt(row, examples=examples or None, cot=cot, mode=mode,
                             context=context, max_image_px=max_image_px, crops=crops,
                             chart=_chart_for(detector_map, row), no_image=no_image,
                             visual_exemplars=visual_exemplars)
        reply = ask_model_helper(row, parts, thinking_budget, cot)
        if reply is None:
            continue
        predicted, raw = reply
        refused = gemini_client.looks_like_refusal(raw)
        correct = predicted == row["answer"]

        results.append(_result_row(row, predicted, raw, correct, refused, examples))

        _report_progress(done, results, done_indices, len(test_df), row, correct, predicted)
        _checkpoint(done, results, results_path)

    #adds the new answers to the saved ones before getting the final score
    final = pd.concat([done, pd.DataFrame(results)], ignore_index=True)
    meta = _fill_meta(meta, final, model, mode, cot, thinking_budget, data_path)
    results_io.write_results(final, results_path, meta)
    print_summary(final, model, k)
    print(f"Wrote: {results_path} + {results_path}.meta.json")


#lets us change the prompt or image settigns from the command line
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-2.0-flash")
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--data", default="data/closed_ended.parquet")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--thinking-budget", type=int, default=None,
                        help="native thinking tokens; -1 dynamic, 0 off, omit to disable")
    parser.add_argument("--cot", action="store_true",
                        help="visible per-option chain-of-thought prompt (parse 'Answer: X')")
    parser.add_argument("--prompt", default="house", choices=["house", "coax"])
    parser.add_argument("--exp", default="")
    parser.add_argument("--paper-section", default="")
    parser.add_argument("--description", default="")
    parser.add_argument("--no-image", action="store_true",
                        help="E3 language-prior control: send the question and options with NO X-ray (§5.7)")
    parser.add_argument("--detector-map", default=None,
                        help="JSON tooth map (reference/mmoral_map_v2.json); its chart is appended to each question")
    parser.add_argument("--context", default=None,
                        help="path to a reference text file prepended to each question (E11, §5.5)")
    parser.add_argument("--max-image-px", type=int, default=None,
                        help="downscale each image so its longest side <= N (exploration cost only; "
                             "paper numbers use full-res). Gemini 1-tile threshold is 768.")
    parser.add_argument("--crops", action="store_true",
                        help="also send left/right half crops as focused regional views (P13 region-crop test)")
    parser.add_argument("--visual-exemplars", default=None,
                        help="path to a manifest.json of labeled example images to prepend (P13 visual few-shot)")
    args = parser.parse_args()

    #uses the settings in the filename so different runs don't overwrite each other
    if args.out is None:
        tag = "shuffled" if "shuffled" in args.data else "original"
        think_tag = f"_think{args.thinking_budget}" if args.thinking_budget is not None else ""
        cot_tag = "_cot" if args.cot else ""
        args.out = f"results/closed_{args.model}_{args.k}shot_{tag}{cot_tag}{think_tag}.csv"

    context_text = None
    if args.context:
        with open(args.context, encoding="utf-8") as file:
            context_text = file.read()
    dmap = None
    if args.detector_map:
        with open(args.detector_map) as file:
            dmap = json.load(file)
    #checks both folders for each example x-ray before starting
    vis_ex = None
    if args.visual_exemplars:
        import json as _json
        man = _json.load(open(args.visual_exemplars, encoding="utf-8"))
        mdir = os.path.dirname(os.path.abspath(args.visual_exemplars))

        def _resolve(rel):
            for cand in (os.path.join(mdir, rel), os.path.join(mdir, os.path.basename(rel))):
                if os.path.exists(cand):
                    return cand
            raise FileNotFoundError(rel)

        vis_ex = []
        for example in man["exemplars"]:
            path = _resolve(example["image"])
            with open(path, "rb") as file:
                image = file.read()
            vis_ex.append((image, example["caption"]))
    run(model=args.model, k=args.k, results_path=args.out, data_path=args.data,
        limit=args.limit, start=args.start, thinking_budget=args.thinking_budget, cot=args.cot, mode=args.prompt,
        context=context_text, max_image_px=args.max_image_px, crops=args.crops, visual_exemplars=vis_ex,
        detector_map=dmap, no_image=args.no_image,
        meta={"experiment": args.exp, "paper_section": args.paper_section, "description": args.description,
              "context_file": args.context or "", "detector_map": args.detector_map or "",
              "no_image": args.no_image,
              "max_image_px": args.max_image_px or "full",
              "crops": args.crops, "visual_exemplars": args.visual_exemplars or ""})
