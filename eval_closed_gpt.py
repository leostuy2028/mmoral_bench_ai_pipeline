#runs the smae questions with either the original or revised prompt
#keeps 50 questions available for examples
import json
import os
import sys
import random
import argparse
import pandas as pd

from prompts.gpt import build_prompt
from clients import gpt_client
from clients.errors import APICallFailed
from utils.vlmeval_parse import faithful_predict
from utils import results_io

POOL_SIZE = 50


#faithful guesses if it cant read the letter, coax leaves it blank
def extract(mode, raw, row, cot):
    if mode == "faithful":
        index2ans = {"A": row["option1"], "B": row["option2"],
                     "C": row["option3"], "D": row["option4"]}
        seed = int(row["index"])
        pred, used_fallback = faithful_predict(raw, index2ans, seed=seed)
        refused = gpt_client.looks_like_refusal(raw)
        return pred, used_fallback, refused
    pred = gpt_client.extract_answer(raw, cot=cot)
    return pred, False, gpt_client.looks_like_refusal(raw)


#checks that none of the examples give away the test answer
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


#loads earlier answers and saves every 10 new ones
def _load_done(results_path, total):
    if os.path.exists(results_path):
        done = pd.read_csv(results_path)
        done_indices = set(done["index"].tolist())
        print(f"Resuming — {len(done_indices)}/{total} already done")
    else:
        done = pd.DataFrame()
        done_indices = set()
    return done, done_indices


def _checkpoint(done, results, results_path):
    if len(results) % 10 == 0:
        new_rows = pd.DataFrame(results)
        combined = pd.concat([done, new_rows], ignore_index=True)
        combined.to_csv(results_path, index=False)


#shows guesses for faithful and unreadable answers for coax
def print_summary(df, model, k, mode):
    acc = df["correct"].mean() * 100
    refusal = df["refused"].mean() * 100
    fallback = df["used_fallback"].mean() * 100
    print(f"\n{'='*55}")
    print(f"Model    : {model}   prompt={mode}   {k}-shot   n={len(df)}")
    print(f"Accuracy : {acc:.2f}%   (paper GPT-4o closed-ended: 45.40%)")
    if mode == "faithful":
        print(f"Refusals : {refusal:.1f}%    Random-fallback (unparsed->guess): {fallback:.1f}%")
    else:
        print(f"Refusals : {refusal:.1f}%    Unparseable (scored wrong): "
              f"{df['predicted'].isna().mean()*100:.1f}%")
    #count the predictions for each letter
    letters = {}
    for letter in "ABCD":
        matches = df["predicted"] == letter
        letters[letter] = int(matches.sum())
    print(f"Pred A/B/C/D: {letters}")
    print(f"\nBy category:")
    cat_acc = df.groupby("category")["correct"].mean() * 100
    for cat, a in cat_acc.sort_values(ascending=False).items():
        n = len(df[df["category"] == cat])
        print(f"  {cat:<40} {a:.1f}%  (n={n})")


#stops if the model can't use the original benchmark settings
def _enforce_faithful_config(model, detail):
    if gpt_client.is_reasoning_model(model):
        raise SystemExit(
            f"faithful reproduction requires a non-reasoning model (temp=0, "
            f"max_tokens={gpt_client.BENCHMARK_MAX_TOKENS}); got reasoning model {model!r}")
    if detail != gpt_client.BENCHMARK_IMG_DETAIL:
        print(f"[faithful] forcing image detail {detail!r} -> "
              f"{gpt_client.BENCHMARK_IMG_DETAIL!r} (benchmark config)")
        detail = gpt_client.BENCHMARK_IMG_DETAIL
    print(f"[faithful] enforced benchmark config: temperature="
          f"{gpt_client.BENCHMARK_TEMPERATURE}, max_tokens={gpt_client.BENCHMARK_MAX_TOKENS}, "
          f"img_detail={gpt_client.BENCHMARK_IMG_DETAIL}  (source: config_mmoral_opg.json)")
    return detail


#with examples on, the first 50 rows are for examples only
def _split_pool_and_test(full_df, k, start, limit):
    if k > 0:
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


#returns none if there's no tooth chart for this x-ray
def _chart_for(detector_map, row):
    if not detector_map:
        return None
    key = row.get("file_name") or row.get("image_id")
    entry = detector_map.get(str(key))
    if not entry:
        return None
    from detector.tooth_chart import build_chart
    return build_chart(entry)


#marks which answers were really random guesses
def _result_row(row, predicted, raw, correct, refused, used_fallback, examples, mode):
    return {
        "index": row["index"], "file_name": row["file_name"],
        "category": row["category"], "question": row["question"],
        "answer": row["answer"], "predicted": predicted,
        "raw_response": raw, "correct": correct,
        "refused": refused, "used_fallback": used_fallback,
        "n_examples": len(examples), "prompt_mode": mode,
    }


#prints ok, refuse or worng so we can follow the run
def _progress_tag(correct, refused, predicted, row):
    if correct:
        return "OK"
    if refused:
        return "REFUSE"
    return f"WRONG(got {predicted}, exp {row['answer']})"


def _report_progress(done, results, done_indices, total, row, tag):
    completed = len(done_indices) + len(results)
    all_so_far = pd.concat([done, pd.DataFrame(results)], ignore_index=True)
    running_acc = all_so_far["correct"].mean() * 100
    line = f"[{completed}/{total}] {tag} | {row['category']} | acc {running_acc:.1f}%"
    print(line)
    with open("results/progress_gpt.txt", "w") as f:
        f.write(line + "\n")


#the saved limit can still say 2000 even when the model got more tokens
def _config_text(mode, cot, k, model, reasoning_effort):
    if cot:
        style = "cot"
    else:
        style = "direct"
    text = f"{mode} {style} k={k}"
    if gpt_client.is_reasoning_model(model):
        text += f" reasoning={reasoning_effort}"
    return text


def _gen_settings_text(model, detail, reasoning_effort):
    if gpt_client.is_reasoning_model(model):
        return f"reasoning_effort={reasoning_effort} max_completion_tokens=2000"
    return (f"temperature={gpt_client.BENCHMARK_TEMPERATURE} "
            f"max_tokens={gpt_client.BENCHMARK_MAX_TOKENS} img_detail={detail} "
            f"[benchmark-faithful, source config_mmoral_opg.json]")


#keeps the prompt, settings and guess rate with the results
def _fill_meta(meta, final, model, k, mode, cot, reasoning_effort, data_path, detail):
    meta = dict(meta or {})
    meta.setdefault("model", model)
    meta.setdefault("config", _config_text(mode, cot, k, model, reasoning_effort))
    meta.setdefault("dataset", os.path.basename(data_path))
    meta.setdefault("image_detail", detail)
    meta.setdefault("gen_settings", _gen_settings_text(model, detail, reasoning_effort))
    meta["n"] = int(len(final))
    meta["accuracy_pct"] = round(float(final["correct"].mean() * 100), 2)
    meta["refusal_pct"] = round(float(final["refused"].mean() * 100), 2)
    meta["random_fallback_pct"] = round(float(final["used_fallback"].mean() * 100), 2)
    meta.setdefault("command", "python " + " ".join(sys.argv))
    return meta


def ask_model_helper(row, system, content, model, cot, service_tier, reasoning_effort):
    #a failed call returns nothing, so the question is tried again next run
    try:
        raw = gpt_client.call(system, content, model=model, cot=cot,
                              service_tier=service_tier,
                              reasoning_effort=reasoning_effort)
    except APICallFailed as e:
        print(f"  [SKIP index {row['index']}] {e}")
        return None
    return raw


#checks faithful settings before loading the quesitons
def run(model, k, results_path, data_path, mode="faithful", cot=False,
        limit=None, start=0, reasoning_effort="none", meta=None, detail="high",
        context=None, detector_map=None, service_tier=None):
    if mode == "faithful":
        detail = _enforce_faithful_config(model, detail)

    from dataio import eval_data
    full_df = eval_data.read_closed(data_path)
    pool_df, test_df = _split_pool_and_test(full_df, k, start, limit)

    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
    done, done_indices = _load_done(results_path, len(test_df))

    #only asks unfinished questions. reads the letter with the parser for that prompt
    results = []
    for _, row in test_df.iterrows():
        if row["index"] in done_indices:
            continue
        examples = get_examples(pool_df, row, k=k, seed=int(row["index"]))
        chart = _chart_for(detector_map, row)
        system, content = build_prompt(row, examples=examples or None, cot=cot,
                                       mode=mode, detail=detail, context=context,
                                       chart=chart)
        raw = ask_model_helper(row, system, content, model, cot, service_tier, reasoning_effort)
        if raw is None:
            continue
        predicted, used_fallback, refused = extract(mode, raw, row, cot)
        correct = predicted == row["answer"]

        results.append(_result_row(row, predicted, raw, correct, refused,
                                   used_fallback, examples, mode))

        tag = _progress_tag(correct, refused, predicted, row)
        _report_progress(done, results, done_indices, len(test_df), row, tag)
        _checkpoint(done, results, results_path)

    #combines both sets of answers before saving the final csv
    final = pd.concat([done, pd.DataFrame(results)], ignore_index=True)
    meta = _fill_meta(meta, final, model, k, mode, cot, reasoning_effort, data_path, detail)
    results_io.write_results(final, results_path, meta)
    print_summary(final, model, k, mode)
    print(f"\nWrote: {results_path}\n   +   {results_path}.meta.json")


#choose the model, prompt and test settings here
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-4o-2024-11-20")
    p.add_argument("--service-tier", default=None, choices=["auto","default","flex","priority"],
                   help="flex is half price for identical output (latency tradeoff only)")
    p.add_argument("--detector-map", default=None,
                   help="JSON tooth map (reference/mmoral_map_v2.json). Its chart is appended to each question, so the model ANSWERS with the detector as a hint rather than the detector answering directly.")
    p.add_argument("--context", default=None,
                   help="file whose text is prepended as a preamble, e.g. reference/opg_primer.txt (§5.4). Same placement as eval_closed_gemini.py.")
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--data", default="data/closed_ended.parquet")
    p.add_argument("--prompt", default="faithful", choices=["faithful", "coax"])
    p.add_argument("--cot", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--reasoning-effort", default="none")
    p.add_argument("--detail", default="high", choices=["low", "high", "auto"],
                   help="OpenAI image detail; benchmark faithful = high (config_mmoral_opg.json)")
    p.add_argument("--exp", default="", help="experiment id, e.g. E0-repro / E1")
    p.add_argument("--paper-section", default="", help="e.g. §5.2.3")
    p.add_argument("--description", default="", help="one-line human description")
    args = p.parse_args()

    #builds the name from the prompt and dataset if no name was givn
    if args.out is None:
        if "blanks38" in args.data:
            tag = "blanks38"
        elif "shuffled" in args.data:
            tag = "shuffled"
        else:
            tag = "whole"
        cot_tag = "cot" if args.cot else "direct"
        args.out = f"results/closed_gpt_{args.model}_{args.prompt}_{cot_tag}_k{args.k}_{tag}.csv"

    context_text = None
    if args.context:
        with open(args.context, encoding="utf-8") as file:
            context_text = file.read()
    dmap = None
    if args.detector_map:
        with open(args.detector_map) as file:
            dmap = json.load(file)
    meta = {"experiment": args.exp, "paper_section": args.paper_section,
            "description": args.description, "context_file": args.context or "",
            "reasoning_effort": args.reasoning_effort,
            "detector_map": args.detector_map or "",
            "service_tier": args.service_tier or "default"}

    run(model=args.model, k=args.k, results_path=args.out, data_path=args.data,
        mode=args.prompt, cot=args.cot, limit=args.limit, start=args.start,
        reasoning_effort=args.reasoning_effort, meta=meta, detail=args.detail,
        context=context_text, detector_map=dmap, service_tier=args.service_tier)
