#can pick from counts or tooth numbers like #38 and #48
#chcks what kind of answer the choices are asking for
import argparse
import base64
import io
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from number_teeth import assign_fdi_positional

OPTS = ["option1", "option2", "option3", "option4"]
IMPACT_Q = re.compile(r"impact", re.I)
NUM_RE = re.compile(r"^\s*(\d+)\s*$")
CODE_RE = re.compile(r"#?\b([1-4][1-8])\b")


#decodes the x-ray and finds the middle of each box
def centre(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def decode_image(b64_image):
    from PIL import Image
    blob = base64.b64decode(re.sub(r"^data:image/\w+;base64,", "", str(b64_image)))
    return Image.open(io.BytesIO(blob)).convert("RGB")


#gives the impacted box the number of the closest tooth
def detector_impacted_codes(tooth, disease, image, prior, args):
    tooth_result = tooth.predict(image, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                 agnostic_nms=True, verbose=False)[0]
    tooth_boxes = []
    for box_xyxy in tooth_result.boxes.xyxy.tolist():
        tooth_boxes.append(tuple(round(coord) for coord in box_xyxy))
    codes = assign_fdi_positional(tooth_boxes, prior)

    disease_result = disease.predict(image, imgsz=args.imgsz, conf=args.dis_conf, verbose=False)[0]
    impact_boxes = []
    for box_xyxy, cls_id in zip(disease_result.boxes.xyxy.tolist(), disease_result.boxes.cls.tolist()):
        if disease.names[int(cls_id)] == "Impacted":
            impact_boxes.append(tuple(round(coord) for coord in box_xyxy))

    got = set()
    for impact_box in impact_boxes:
        center_x, center_y = centre(impact_box)
        best_code, best_dist = None, 1e18
        for tooth_box, code in zip(tooth_boxes, codes):
            if not code:
                continue
            tooth_x, tooth_y = centre(tooth_box)
            dist = (tooth_x - center_x) ** 2 + (tooth_y - center_y) ** 2
            if dist < best_dist:
                best_code, best_dist = code, dist
        if best_code:
            got.add(best_code)
    return got


#closest count or +1 per matching code and -.5 for each one it missed
def option_score_helper(codes, found):
    #a match earns one point. an extra tooth costs half a point
    matches = codes & found
    extras = codes - found
    return len(matches) - 0.5 * len(extras)


def closest_count_helper(vals, found_count):
    #pick the number closest to how many teeth the detector found
    pick = 0
    best_diff = abs(vals[0] - found_count)
    for i in range(1, len(vals)):
        diff = abs(vals[i] - found_count)
        if diff < best_diff:
            pick = i
            best_diff = diff
    return pick


def best_code_option_helper(sets, got):
    #pick the option whose tooth numbers match the detector best
    pick = 0
    best_score = option_score_helper(sets[0], got)
    for i in range(1, len(sets)):
        score = option_score_helper(sets[i], got)
        if score > best_score:
            pick = i
            best_score = score
    return pick


def pick_option(opts, got):
    #stop at the first option that is not just a number
    vals = []
    for option in opts:
        match = NUM_RE.match(option)
        if not match:
            break
        vals.append(int(match.group(1)))
    if len(vals) == len(opts):
        return closest_count_helper(vals, len(got)), "count"

    #otherwise look for tooth numbers in the options
    sets = []
    for option in opts:
        codes = CODE_RE.findall(option)
        sets.append(set(codes))
    if any(sets):
        return best_code_option_helper(sets, got), "codes"

    return None, None


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tooth-weights", default="best2.pt")
    parser.add_argument("--disease-weights", default="best_disease.pt")
    parser.add_argument("--prior", default="detector/arch_prior.json")
    parser.add_argument("--closed", default="data/closed_ended_shuffled.parquet")
    parser.add_argument("--open", default="data/open_ended.parquet")
    parser.add_argument("--baseline",
                        default="results/closed_ended/knowledge_context/"
                                "gemini-3.5-flash__coax-direct-primerv1+visualex-v2__shuffled__n491.csv")
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--dis-conf", type=float, default=0.25)
    parser.add_argument("--out", default="results/detector/impaction_mcq.csv")
    return parser.parse_args()


def read_images_helper(args, names):
    from ultralytics import YOLO

    #only run the detectors once even if the x-ray has a few questions
    open_df = pd.read_parquet(args.open)
    images = open_df.drop_duplicates("image_name").set_index("image_name")["image"]
    prior = json.load(open(args.prior))["median"]
    tooth = YOLO(args.tooth_weights)
    disease = YOLO(args.disease_weights)
    reading = {}
    for name in names:
        image = decode_image(images[name])
        reading[name] = detector_impacted_codes(tooth, disease, image, prior, args)
    return reading


def score_questions_helper(impaction_qs, img_col, reading):
    #checks the detector's letter against the key
    rows = []
    for _, row in impaction_qs.iterrows():
        got = reading.get(row[img_col], set())
        opts = []
        for column in OPTS:
            opts.append(str(row[column]).strip())
        pick, mode = pick_option(opts, got)
        answer_key = str(row.answer).strip().upper()

        #no letter if the options were not counts or tooth numbers
        detector_pred = ""
        if pick is not None:
            detector_pred = "ABCD"[pick]
        detector_ok = pick is not None and detector_pred == answer_key
        rows.append(dict(index=row["index"], image=row[img_col], mode=mode,
                         detector_pred=detector_pred, key=answer_key, detector_ok=detector_ok))
    return pd.DataFrame(rows)


def show_head_to_head_helper(merged, out_path):
    #compare count and tooth number questions separately too
    answered = merged[merged["mode"].notna()]
    print(f"\ndetector can express an answer for {len(answered)} of {len(merged)} "
          f"({len(merged)-len(answered)} have prose options and go to the VLM)")
    print(f"\nHEAD TO HEAD on those {len(answered)}:")
    print(f"   detector          : {100*answered.detector_ok.mean():.1f}%")
    print(f"   gemini-3.5-flash  : {100*answered.gemini_ok.mean():.1f}%")
    print(f"   difference        : {100*(answered.detector_ok.mean()-answered.gemini_ok.mean()):+.1f} pts")
    gemini_only = int((answered.gemini_ok & ~answered.detector_ok).sum())
    detector_only = int(((~answered.gemini_ok) & answered.detector_ok).sum())
    if gemini_only + detector_only:
        from scipy import stats
        print(f"   McNemar p={stats.binomtest(detector_only, gemini_only + detector_only, 0.5).pvalue:.3f} "
              f"(detector-only-right {detector_only}, gemini-only-right {gemini_only})")
    for mode in ("count", "codes"):
        subset = answered[answered["mode"] == mode]
        if len(subset):
            print(f"\n   {mode:6} questions  n={len(subset):3d}   "
                  f"detector {100*subset.detector_ok.mean():5.1f}%   gemini {100*subset.gemini_ok.mean():5.1f}%")
    print(f"\nper-item -> {out_path}")


#reads gemini's saved results so we dont need another call
def main():
    args = read_args_helper()

    closed_df = pd.read_parquet(args.closed)
    img_col = "image_id"
    if "file_name" in closed_df.columns:
        img_col = "file_name"
    impaction_qs = closed_df[closed_df.question.str.contains(IMPACT_Q)].copy()
    print(f"{len(impaction_qs)} closed questions mention impaction")

    names = sorted(set(impaction_qs[img_col]))
    reading = read_images_helper(args, names)
    det = score_questions_helper(impaction_qs, img_col, reading)

    #matches by question # so gemini and the detector get the same test
    gemini_df = pd.read_csv(args.baseline, keep_default_na=False)
    gemini_df["gemini_ok"] = gemini_df.correct.astype(str).str.lower().isin(["true", "1"])
    merged = det.merge(gemini_df[["index", "gemini_ok"]], on="index")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    merged.to_csv(args.out, index=False)

    show_head_to_head_helper(merged, args.out)


#only runs the comparison if run directly
if __name__ == "__main__":
    main()
