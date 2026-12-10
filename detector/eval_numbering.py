#getting the count right doesn't mean we picked the rigth wisdom teeth
#codes ending in 8 are the wisdom teeth
import argparse
import base64
import io
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from number_teeth import assign_fdi, assign_fdi_positional

BOX_RE = re.compile(r'box_2d"?\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]')
ID_RE = re.compile(r'tooth_id"?\s*:\s*"?(\d{2})')
CODE_RE = re.compile(r"#?\b([1-4]8)\b")


#overlap divided by the area the two boxes cover together. same box gives 1
def iou(box_a, box_b):
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union > 0:
        return inter / union
    return 0.0


#converts the image back and rounds the box positions to pixels
def decode_image(b64_image):
    from PIL import Image
    blob = base64.b64decode(re.sub(r"^data:image/\w+;base64,", "", str(b64_image)))
    return Image.open(io.BytesIO(blob)).convert("RGB")


def predict_boxes_rounded(model, image, args):
    result = model.predict(image, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                           agnostic_nms=True, verbose=False)[0]
    boxes = []
    for box_xyxy in result.boxes.xyxy.tolist():
        boxes.append(tuple(round(coord) for coord in box_xyxy))
    return boxes


#keeps an empty set if the asnwer actually says no wisdom teeth
def wisdom_truth_from_text(wisdom_df):
    truth = {}
    for _, row in wisdom_df.iterrows():
        answer = str(row.answer)
        if "box_2d" in answer:
            continue
        codes = set(CODE_RE.findall(answer))
        negation = re.search(
            r"\bno\b[^.]{0,40}\bwisdom\b|\bwisdom teeth\b[^.]{0,20}\b(absent|missing|not)\b",
            answer, re.I)
        if codes:
            truth.setdefault(row.image_name, set()).update(codes)
        elif negation:
            truth.setdefault(row.image_name, set())
    return truth


#right count could still be the wrong teeth
def score_wisdom_sets(truth, images, model, number, args):
    rows = []
    for name, truth_codes in sorted(truth.items()):
        image = decode_image(images[name])
        boxes = predict_boxes_rounded(model, image, args)
        pred = set()
        for code in number(boxes):
            if code and code.endswith("8"):
                pred.add(code)
        rows.append(dict(image=name, n_boxes=len(boxes),
                         truth="|".join(sorted(truth_codes)), pred="|".join(sorted(pred)),
                         exact_set=pred == truth_codes, n_truth=len(truth_codes), n_pred=len(pred),
                         count_ok=len(pred) == len(truth_codes),
                         hit=len(pred & truth_codes), miss=len(truth_codes - pred),
                         extra=len(pred - truth_codes)))
    return pd.DataFrame(rows)


def reference_pairs_helper(answer):
    #pair each reference box with the tooth number written next to it
    gt_boxes = []
    for group in BOX_RE.findall(answer):
        left, top, right, bottom = group
        box = (int(left), int(top), int(right), int(bottom))
        gt_boxes.append(box)
    gt_codes = ID_RE.findall(answer)
    return list(zip(gt_boxes, gt_codes))


def best_match_helper(boxes, codes, gt_box):
    #use zero overlap if the detector found no boxes
    matched_iou = 0.0
    matched_code = None
    if boxes:
        #find the detector box that overlaps the reference box the most
        j = 0
        best_overlap = iou(boxes[0], gt_box)
        for k in range(1, len(boxes)):
            overlap = iou(boxes[k], gt_box)
            if overlap > best_overlap:
                j = k
                best_overlap = overlap
        matched_iou = round(best_overlap, 2)
        matched_code = codes[j]
    return matched_iou, matched_code


#finds the box with the most overlap then checks what tooth number it got
def score_box_level(wisdom_df, images, model, number, args):
    box_rows = []
    has_box_2d = wisdom_df.answer.astype(str).str.contains("box_2d")
    for _, row in wisdom_df[has_box_2d].iterrows():
        pairs = reference_pairs_helper(str(row.answer))
        if not pairs:
            continue

        #run the detector once for this x-ray
        image = decode_image(images[row.image_name])
        boxes = predict_boxes_rounded(model, image, args)
        codes = number(boxes)
        for gt_box, gt_code in pairs:
            matched_iou, matched_code = best_match_helper(boxes, codes, gt_box)
            box_rows.append(dict(image=row.image_name, gt_code=gt_code,
                                 iou=matched_iou, ours=matched_code))
    return pd.DataFrame(box_rows)


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="best.pt")
    parser.add_argument("--data", default="data/open_ended.parquet")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7,
                        help="NMS overlap threshold. LOAD-BEARING for numbering: two boxes on "
                             "one tooth inflate that quadrant's index and shift every code "
                             "behind it. The single-class model needs ~0.45; 0.7 is the "
                             "ultralytics default and is far too permissive for it.")
    parser.add_argument("--method", choices=["ordinal", "positional"], default="ordinal",
                        help="ordinal counts outward from the midline; positional matches each "
                             "tooth's arc distance against the DENTEX-calibrated prior")
    parser.add_argument("--prior", default="detector/arch_prior.json")
    parser.add_argument("--out", default="results/detector/numbering_wisdom.csv")
    return parser.parse_args()


def pick_numbering_helper(args):
    if args.method != "positional":
        return assign_fdi

    import json
    prior = json.load(open(args.prior))["median"]
    print(f"positional numbering, prior from {args.prior} "
          f"(calibrated on DENTEX expert labels)")

    def number(boxes):
        return assign_fdi_positional(boxes, prior)

    return number


def show_set_results_helper(result_df):
    n_images = len(result_df)
    tp = result_df.hit.sum()
    fn = result_df.miss.sum()
    fp = result_df.extra.sum()
    print(f"\nA. WISDOM-TOOTH SET, {n_images} images")
    print(f"   exact set match      : {result_df.exact_set.sum()}/{n_images}  "
          f"({100*result_df.exact_set.mean():.0f}%)")
    print(f"   right COUNT of them  : {result_df.count_ok.sum()}/{n_images}  "
          f"({100*result_df.count_ok.mean():.0f}%)"
          f"   <- what the 'how many wisdom teeth' questions need")
    print(f"   per-tooth  precision {tp/(tp+fp) if tp+fp else 0:.2f}   "
          f"recall {tp/(tp+fn) if tp+fn else 0:.2f}")
    print(f"   worst rows:")
    for _, row in result_df[~result_df.exact_set].head(6).iterrows():
        print(f"     {row.image}  truth[{row.truth}]  pred[{row.pred}]")


def show_box_results_helper(box_df):
    if not len(box_df):
        return
    matched = box_df[box_df.iou >= 0.3]
    print(f"\nB. BOX-LEVEL, {len(box_df)} reference wisdom-tooth boxes on "
          f"{box_df.image.nunique()} images")
    print(f"   detector found the tooth (IoU>=0.3): {len(matched)}/{len(box_df)}")
    if len(matched):
        print(f"   and gave it the right code        : "
              f"{(matched.ours == matched.gt_code).sum()}/{len(matched)}")
    print(box_df.to_string(index=False))


#choose betwen counting out from the middle and using the tooth's position
def main():
    args = read_args_helper()

    from ultralytics import YOLO

    number = pick_numbering_helper(args)

    #checks the whole set of wisdom teeth and the count separately
    df = pd.read_parquet(args.data)
    wisdom_df = df[df.question.str.contains("wisdom", case=False)]

    truth = wisdom_truth_from_text(wisdom_df)
    print(f"{len(truth)} images whose reference answer settles which wisdom teeth are present")

    images = df.drop_duplicates("image_name").set_index("image_name")["image"]
    model = YOLO(args.weights)

    result_df = score_wisdom_sets(truth, images, model, number, args)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    result_df.to_csv(args.out, index=False)
    show_set_results_helper(result_df)

    #needs at least 0.3 overlap before checking the number on the box
    box_df = score_box_level(wisdom_df, images, model, number, args)
    show_box_results_helper(box_df)
    print(f"\nper-image -> {args.out}")


#only runs the numbering check if run directly
if __name__ == "__main__":
    main()
