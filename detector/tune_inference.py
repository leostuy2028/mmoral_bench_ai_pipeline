#run the detector once per size and filter the saved boxes for each cutoff
#tools for comparing the settings and saving the scores
import argparse
import base64
import glob
import io
import json
import os
import random
import re
import statistics as st

import pandas as pd

#try different image sizes, confidnce cutoffs and amounts of overlap
RES = [768, 1024, 1280, 1536, 1792, 2048]
CONF = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
IOU = [0.7]
SHIPPED = (1024, 0.25, 0.7)
PURE = re.compile(r"^how many (natural |permanent )?teeth (are|were|is|was)?\s*"
                  r"(visualized|visible|present|detected|seen)[^,]*\??$", re.I)
OPTS = ["option1", "option2", "option3", "option4"]


#uses the most common written count for each x-ray
def gt_count(text):
    pattern = r"\b(\d{1,2})\s+teeth\s+(?:are\s+)?(?:visualized|present|detected)"
    match = re.search(pattern, str(text), re.I)
    if match:
        return int(match.group(1))
    return None


def mode_count(counts):
    return int(counts.mode().iloc[0])


def reference_counts(open_parquet):
    open_questions = pd.read_parquet(open_parquet)
    open_questions["gtc"] = open_questions.answer.map(gt_count)
    with_count = open_questions.dropna(subset=["gtc"])
    grouped = with_count.groupby("image_name")["gtc"]
    ref = grouped.agg(mode_count).to_dict()
    return open_questions, ref


def read_saved_boxes_helper(path):
    with open(path) as f:
        out = {}
        for k, confidences in json.load(f).items():
            #older files left the overlap setting out of the name
            parts = k.split("|")
            if len(parts) == 2:
                out[(int(parts[0]), 0.7, parts[1])] = confidences
            else:
                out[(int(parts[0]), float(parts[1]), parts[2])] = confidences
        return out


def decode_images_helper(op):
    from PIL import Image

    images = op.drop_duplicates("image_name").set_index("image_name")["image"]
    decoded = {}
    for name, b64 in images.items():
        blob = base64.b64decode(re.sub(r"^data:image/\w+;base64,", "", str(b64)))
        decoded[name] = Image.open(io.BytesIO(blob)).convert("RGB")
    return decoded


def predict_all_sizes_helper(model, decoded):
    raw = {}
    for imgsz in RES:
        for iou in IOU:
            for name, image in decoded.items():
                result = model.predict(image, imgsz=imgsz, conf=0.01, iou=iou,
                                       agnostic_nms=True, verbose=False)[0]

                #keep every box's confidence, highest first
                confidences = []
                for confidence in result.boxes.conf.tolist():
                    confidences.append(float(confidence))
                raw[(imgsz, iou, name)] = sorted(confidences, reverse=True)
            print(f"  imgsz={imgsz} iou={iou} done", flush=True)
    return raw


def save_boxes_helper(path, raw):
    #json keys have to be text, so join the three parts with |
    named = {}
    for (i, iou, n), confidences in raw.items():
        named[f"{i}|{iou}|{n}"] = confidences
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(named, f)


#reads saved boxes first. could still get old boxes after changing the weights
def load_raw(args, op):
    if os.path.exists(args.raw) and not args.refresh:
        return read_saved_boxes_helper(args.raw)

    from ultralytics import YOLO

    decoded = decode_images_helper(op)
    model = YOLO(args.weights)
    raw = predict_all_sizes_helper(model, decoded)
    save_boxes_helper(args.raw, raw)
    return raw


#counts boxes above each cutoff and checks how often the count is exact
def settings():
    combos = []
    for imgsz in RES:
        for iou in IOU:
            for conf in CONF:
                combos.append((imgsz, conf, iou))
    return combos


def count_at(raw, setting, name):
    image_size, cutoff, overlap = setting
    confidences = raw[(image_size, overlap, name)]
    count = 0
    for confidence in confidences:
        if confidence >= cutoff:
            count += 1
    return count


def exact_rate(raw, ref, setting, subset):
    hit = 0
    for image in subset:
        predicted = count_at(raw, setting, image)
        if predicted == ref[image]:
            hit += 1
    return 100 * hit / len(subset)


#makes sure the whole choice is a number
def is_int_option(option):
    return bool(re.fullmatch(r"\s*\d+\s*", str(option)))


#sets the files, settings to try and how many times to split the images
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="best.pt")
    parser.add_argument("--open", default="data/open_ended.parquet")
    parser.add_argument("--closed", default="data/closed_ended.parquet")
    parser.add_argument("--raw", default="results/detector/inference_raw_confs.json")
    parser.add_argument("--out", default="results/detector/inference_sweep.csv")
    parser.add_argument("--splits", type=int, default=400)
    parser.add_argument("--iou", default="0.7",
                    help="comma-separated NMS overlap thresholds to sweep. Default 0.7 "
                         "(ultralytics' default, what v1 used). Widen it for the single-class "
                         "model, whose duplicate boxes nothing else collapses.")
    parser.add_argument("--res", default="", help="comma-separated resolutions (default: the full grid)")
    parser.add_argument("--refresh", action="store_true", help="re-run inference, ignore the cache")
    return parser.parse_args()


#replaces the default sizes and overlap cutoffs if we give it new ones
def set_grid_from_args(args):
    global IOU, RES
    IOU = [float(value) for value in args.iou.split(",")]
    if args.res:
        RES = [int(value) for value in args.res.split(",")]


def shipped_in_grid():
    return SHIPPED[0] in RES and SHIPPED[2] in IOU


#picks the settings that got the most counts exactly right
def best_setting(raw, ref, subset):
    candidates = settings()
    best = candidates[0]
    best_rate = exact_rate(raw, ref, best, subset)
    for candidate in candidates[1:]:
        rate = exact_rate(raw, ref, candidate, subset)
        if rate > best_rate:
            best = candidate
            best_rate = rate
    return best


#cheks exact, within one and how far off the count was on average
def build_grid(raw, ref, names):
    rows = []
    for imgsz, conf, iou in settings():
        #check this setting on the same images as the others
        setting = (imgsz, conf, iou)
        exact = 0
        within_one = 0
        errors = []
        for name in names:
            count = count_at(raw, setting, name)
            error = abs(count - ref[name])
            errors.append(error)
            if error == 0:
                exact += 1
            if error <= 1:
                within_one += 1

        total = len(errors)
        rows.append(dict(imgsz=imgsz, conf=conf, iou=iou, n=len(names),
                         exact=100 * exact / total,
                         within1=100 * within_one / total,
                         mae=sum(errors) / total))
    return pd.DataFrame(rows)


#shows the best setting next to the old default
def print_grid_report(grid, raw, ref, names):
    print("exact-count %  (rows = imgsz x nms-iou, cols = conf)")
    print(grid.pivot(index=["imgsz", "iou"], columns="conf", values="exact").round(0).to_string())
    best = best_setting(raw, ref, names)
    shown = [("best    ", best)]
    if shipped_in_grid():
        shown.insert(0, ("shipped ", SHIPPED))
    for label, setting in shown:
        row = grid[(grid.imgsz == setting[0]) & (grid.conf == setting[1])
                 & (grid.iou == setting[2])].iloc[0]
        print(f"\n  {label} imgsz={setting[0]}, conf={setting[1]}, iou={setting[2]}:  "
              f"exact {row.exact:.1f}%   within-1 {row.within1:.1f}%   mean err {row.mae:.2f}")


#pick on one half, test on the other then switch. 400 splits = 800 checks
def run_held_out_splits(raw, ref, names, n_splits):
    rng = random.Random(0)
    held = []
    base_held = []
    chosen = {}
    for _ in range(n_splits):
        shuffled = names[:]
        rng.shuffle(shuffled)
        half1 = shuffled[:len(shuffled) // 2]
        half2 = shuffled[len(shuffled) // 2:]
        for tune, test in ((half1, half2), (half2, half1)):
            pick = best_setting(raw, ref, tune)
            chosen[pick] = chosen.get(pick, 0) + 1
            held.append(exact_rate(raw, ref, pick, test))
            if shipped_in_grid():
                base_held.append(exact_rate(raw, ref, SHIPPED, test))
    return held, base_held, chosen


#checks how much of the gain held up on images we didn't pick the settings on
def print_held_out_report(held, base_held, chosen, n_splits):
    print(f"\n{2 * n_splits} tune/test splits — tuned on half, scored on the unseen half:")
    print(f"  tuned setting, held out : {st.mean(held):.1f}%")
    if base_held:
        print(f"  shipped setting, same   : {st.mean(base_held):.1f}%")
        print(f"  gain that survives      : {st.mean(held) - st.mean(base_held):+.1f} points")
    top = sorted(chosen.items(), key=lambda item: -item[1])[0]
    print(f"  most-chosen setting     : imgsz={top[0][0]}, conf={top[0][1]}, iou={top[0][2]} "
          f"({100 * top[1] / len(held):.0f}% of splits)")


#only keep count questions with 4 number choices
def load_count_questions(closed_parquet):
    closed = pd.read_parquet(closed_parquet)
    closed["q"] = closed.question.astype(str)
    normalized_q = closed.q.str.strip().str.lower()
    mcq = closed[normalized_q.str.match(PURE)].copy()
    mcq = mcq[mcq[OPTS].map(is_int_option).all(axis=1)]
    return mcq


#choses the closest count. if 2 choices tie take the first one
def detector_mcq(raw, mcq, setting):
    hit = 0
    for _, row in mcq.iterrows():
        n = count_at(raw, setting, row.file_name)
        options = [int(str(row[column]).strip()) for column in OPTS]
        pick = 0
        best_key = (abs(options[0] - n), 0)
        for i in range(1, 4):
            key = (abs(options[i] - n), i)
            if key < best_key:
                pick = i
                best_key = key
        hit += "ABCD"[pick] == str(row.answer).strip().upper()
    return 100 * hit / len(mcq)


#scores the saved model answers on those same 28 questions
def committed_model_scores(mcq):
    idx = set(mcq["index"])
    scores = []
    for f in glob.glob("results/closed_ended/**/*.csv", recursive=True):
        if "superseded" in f or "n491" not in f:
            continue
        run_results = pd.read_csv(f, keep_default_na=False)
        if "correct" not in run_results.columns:
            continue
        on_questions = run_results[run_results["index"].isin(idx)]
        if len(on_questions):
            scores.append((100 * on_questions.correct.astype(str).str.lower().isin(["true", "1"]).mean(),
                           os.path.basename(f)[:58]))
    return scores


#leave the count images out when picking settings. compare to the models and 25% chance
def print_payoff_report(raw, ref, names, mcq):
    test_imgs = set(mcq.file_name)
    tune_imgs = [n for n in names if n not in test_imgs]
    clean = best_setting(raw, ref, tune_imgs)
    print(f"\n{len(mcq)} pure-count multiple-choice questions on {len(test_imgs)} images.")
    print(f"setting chosen on the {len(tune_imgs)} images carrying none of them: "
          f"imgsz={clean[0]}, conf={clean[1]}, iou={clean[2]}")
    print(f"  detector, tuned   : {detector_mcq(raw, mcq, clean):.1f}%")
    if shipped_in_grid():
        print(f"  detector, shipped : {detector_mcq(raw, mcq, SHIPPED):.1f}%")
    print("  models on the same questions (committed runs, no API calls):")
    for accuracy, name in sorted(committed_model_scores(mcq), reverse=True):
        print(f"    {accuracy:5.1f}%  {name}")
    print("    25.0%  chance")


#runs the search and checks the settigns on separate images before comparing scores
def main():
    args = parse_args()
    set_grid_from_args(args)

    open_questions, ref = reference_counts(args.open)
    raw = load_raw(args, open_questions)
    names = sorted(ref)
    print(f"\n{len(names)} images carry a dentist-confirmed reference count\n")

    grid = build_grid(raw, ref, names)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    grid.to_csv(args.out, index=False)
    print_grid_report(grid, raw, ref, names)

    held, base_held, chosen = run_held_out_splits(raw, ref, names, args.splits)
    print_held_out_report(held, base_held, chosen, args.splits)

    mcq = load_count_questions(args.closed)
    print_payoff_report(raw, ref, names, mcq)
    print(f"\ngrid -> {args.out}")


#only starts the search if this file runs directly
if __name__ == "__main__":
    main()
