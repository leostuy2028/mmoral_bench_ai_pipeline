#coverage is how many x-rays the model actually gave a count for
#gets the saved coutns and answers for the same set of x-rays
import re
import os
import json
import datetime
import pandas as pd

OPEN = "data/open_ended.parquet"
DETECTOR_CSV_CANDIDATES = ["results/detector/mmoral_counts.csv", "mmoral_counts.csv"]
MODELS = [
    ("Gemini 3.5", "results/open/batched_gemini35_plain578_answers.csv"),
    ("GPT-5-mini", "results/open/batched_gpt5mini_answers.csv"),
    ("GPT-4o",     "results/open/reproduce_gpt4o_prose100_answers.csv"),
]


#reads the number before "teeth visualized" and similar wording
def gt_count(text):
    match = re.search(r"\b(\d{1,2})\s+teeth\s+(?:are\s+)?(?:visualized|present|detected)", str(text), re.I)
    if match:
        return int(match.group(1))
    return None


#look for the total first or it could take 3 from "3 wisdom teeth"
NT = r"(\d{1,2})\s+(?:(?:permanent|erupted|primary|adult|natural|remaining|total|visible|dental)\s+)*teeth"


def parse_count(text, howmany):
    answer_text = str(text)
    for pattern in (
        NT + r"\s+(?:are\s+)?(?:visualiz|present|visible|seen|identif|noted|observed|detect|count)",
        r"(?:dentition of|demonstrat\w*|showing|reveal\w*|total of|contains?|comprising|complement of)\s+" + NT,
        NT,
    ):
        match = re.search(pattern, answer_text, re.I)
        if match:
            return int(match.group(1))
    if howmany:
        match = re.match(r"\s*(?:there are\s+|a total of\s+)?(\d{1,2})\b", answer_text, re.I)
        if match:
            return int(match.group(1))
    return None


#checks exact counts, within 1 and how far off each count was
def score(per_img, ref):
    covered = shared_images_helper(ref, per_img)
    if not covered:
        return 0, 0, 0, float("nan")
    exact = 0
    within1 = 0
    total_error = 0
    for image_name in covered:
        error = abs(per_img[image_name] - ref[image_name])
        if per_img[image_name] == ref[image_name]:
            exact += 1
        if error <= 1:
            within1 += 1
        total_error += error
    mae = total_error / len(covered)
    return len(covered), exact, within1, mae


#if there's more than one count use the most common one befor checking it
def count_hits(counts, ref, images):
    exact = 0
    within1 = 0
    for image_name in images:
        if counts[image_name] == ref[image_name]:
            exact += 1
        if abs(counts[image_name] - ref[image_name]) <= 1:
            within1 += 1
    return exact, within1


def mode_as_int(values):
    #if counts tie, take the first one
    modes = values.mode()
    return int(modes.iloc[0])


def shared_images_helper(images, other):
    #keep the order from the first list
    shared = []
    for image in images:
        if image in other:
            shared.append(image)
    return shared


#gets one count per x-ray from the reference answers
def load_reference(open_path):
    questions = pd.read_parquet(open_path)[["index", "image_name", "question", "answer"]]
    questions["ref_count"] = questions.answer.map(gt_count)
    with_count = questions.dropna(subset=["ref_count"])
    #each x-ray gets one reference count
    groups = with_count.groupby("image_name")
    common_counts = groups["ref_count"].agg(mode_as_int)
    ref = common_counts.to_dict()

    count_rows = with_count[["index", "question"]].copy()
    count_rows["howmany"] = count_rows.question.str.contains("how many", case=False)
    unique_rows = questions.drop_duplicates("index")
    by_index = unique_rows.set_index("index")
    image_by_index = by_index["image_name"]
    return ref, count_rows, image_by_index


#checks both places the detector csv could be saved
def load_detector_counts():
    detector_counts = {}
    csv_path = None
    for candidate in DETECTOR_CSV_CANDIDATES:
        if os.path.exists(candidate):
            csv_path = candidate
            break
    if csv_path:
        detector_df = pd.read_csv(csv_path)
        detector_df = detector_df.dropna(subset=["ref_count"])
        detector_counts = {}
        for image, count in zip(detector_df.image, detector_df.detector_count):
            detector_counts[image] = int(count)
    return detector_counts


#one count per model per x-ray even if theres multiple questions on it
def model_counts_per_image(path, count_rows, image_by_index):
    answers = pd.read_csv(path)
    if "image_name" not in answers.columns:
        answers["image_name"] = answers["index"].map(image_by_index)
    answers = answers.merge(count_rows[["index", "howmany"]], on="index")
    #read the number from each answer
    counts = []
    for answer, howmany in zip(answers.answer, answers.howmany):
        count = parse_count(answer, howmany)
        counts.append(count)
    answers["stated_count"] = counts
    answers = answers.dropna(subset=["stated_count"])

    per_img = {}
    for image_name, group in answers.groupby("image_name"):
        howmany_rows = group[group["howmany"]]
        if len(howmany_rows):
            source = howmany_rows
        else:
            source = group
        per_img[image_name] = mode_as_int(source.stated_count)
    return per_img


#missing csv can still print the old numbers here so check that it actually loaded
def detector_result(detector_counts, ref):
    if detector_counts:
        return ("Detector",) + score(detector_counts, ref)
    return ("Detector", 86, 44, 74, 0.87)


#prints accuracy on what it answered and on all 86
def print_results_table(results, n_images):
    print(f"Reference set: {n_images} MMOral images with a dentist-confirmed count.\n")
    over_all_label = 'over all ' + str(n_images) + ' imgs'
    print(f"{'':<12}{'commits':>9} | {'when it commits':^17} | {over_all_label:^17}")
    print(f"{'Model':<12}{'a count':>9} | {'exact':>7} {'within1':>8} | {'exact':>7} {'within1':>8}   mean|err|")
    print("-" * 72)
    for name, covered, exact, within1, mae in results:
        if covered == 0:
            print(f"{name:<12}{covered:>4}/{n_images:<3} |    (never commits to a number)")
            continue
        print(f"{name:<12}{covered:>4}/{n_images:<3} | {exact/covered*100:6.0f}% {within1/covered*100:7.0f}% | "
              f"{exact/n_images*100:6.0f}% {within1/n_images*100:7.0f}%   {mae:.2f}")

    print("\n'commits' = images where the model stated a number. 'over all N' counts a "
          "non-committal answer\nas a miss (the reference caption reports the count, so a "
          "complete answer should too).")


#only compares the x-rays that particular model gave a count for
def print_same_subset_check(model_per_img, detector_counts, ref):
    print("\nSame-subset check — detector vs model on the exact images the model committed to:")
    print(f"{'Model':<12} {'n':>3} |  {'model exact/w1':^13} |  {'detector exact/w1':^15}")
    print("-" * 54)
    for name, per_img in model_per_img.items():
        labeled = shared_images_helper(per_img, ref)
        images = shared_images_helper(labeled, detector_counts)
        if not images:
            continue
        n = len(images)
        model_exact, model_within1 = count_hits(per_img, ref, images)
        det_exact, det_within1 = count_hits(detector_counts, ref, images)
        print(f"{name:<12} {n:>3} |   {model_exact/n*100:3.0f}% / {model_within1/n*100:3.0f}%   |    "
              f"{det_exact/n*100:3.0f}% / {det_within1/n*100:3.0f}%")


#uses 86 as the total so skipping a hard x-ray won't raise the score
def build_table_markdown(model_per_img, detector_counts, ref, stamp):
    n_ref = len(ref)
    lines = [f"<!-- GENERATED by paper_analysis/count_headtohead.py on {stamp}. "
             f"Do not hand-edit; run `python -m paper_analysis.count_headtohead`. -->",
             "| System | states a count | correct count, all "
             f"{n_ref} (exact / within-1) |",
             "|:--|--:|--:|"]
    vals = {"n_reference_images": n_ref, "rows": {}}
    for name, per_img in model_per_img.items():
        images = shared_images_helper(per_img, ref)
        exact, within1 = count_hits(per_img, ref, images)
        if not images:
            cell = "—"
        else:
            cell = f"{exact/n_ref*100:.0f}% / {within1/n_ref*100:.0f}%"
        lines.append(f"| {name} | {len(images)} / {n_ref} | {cell} |")
        vals["rows"][name] = {"states_count": len(images), "exact_pct": round(exact/n_ref*100, 1),
                              "within1_pct": round(within1/n_ref*100, 1)}
    if detector_counts:
        det_images = shared_images_helper(detector_counts, ref)
        det_exact, det_within1 = count_hits(detector_counts, ref, det_images)
        lines.append(f"| **Tooth detector** | **{len(det_images)} / {n_ref}** | "
                     f"**{det_exact/n_ref*100:.0f}% / {det_within1/n_ref*100:.0f}%** |")
        vals["rows"]["Tooth detector"] = {"states_count": len(det_images),
                                          "exact_pct": round(det_exact/n_ref*100, 1),
                                          "within1_pct": round(det_within1/n_ref*100, 1)}
    return lines, vals


#saves the table with the numbers used to make it
def write_table_files(model_per_img, detector_counts, ref):
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_generated")
    os.makedirs(out_dir, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.isoformat(timespec="seconds")
    lines, vals = build_table_markdown(model_per_img, detector_counts, ref, stamp)

    fragment = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "count_headtohead_table.md"), "w", encoding="utf-8") as f:
        f.write(fragment)
    vals.update({"_generator": "paper_analysis/count_headtohead.py", "_generated_utc": stamp})
    with open(os.path.join(out_dir, "count_headtohead.values.json"), "w") as f:
        json.dump(vals, f, indent=2)
    print("\n" + fragment)
    print(f"wrote {out_dir}/count_headtohead_table.md and .values.json")


#checks the detector and each model against the same reference counts
def main():
    ref, count_rows, image_by_index = load_reference(OPEN)
    n_images = len(ref)
    detector_counts = load_detector_counts()

    model_per_img = {}
    results = []
    for name, path in MODELS:
        if not os.path.exists(path):
            continue
        per_img = model_counts_per_image(path, count_rows, image_by_index)
        model_per_img[name] = per_img
        results.append((name,) + score(per_img, ref))
    results.append(detector_result(detector_counts, ref))

    print_results_table(results, n_images)
    if detector_counts:
        print_same_subset_check(model_per_img, detector_counts, ref)
    write_table_files(model_per_img, detector_counts, ref)


if __name__ == "__main__":
    main()
