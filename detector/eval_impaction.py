#checks if the detector can find impacted teeth on x-rays from antoher scanner
#uses the tooth positions to number the detections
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

#don't take the 26 in "26 teeth visualized" as tooth #26
FDI_RE = re.compile(r"#\s*([1-4][1-8])\b|\b([1-4][1-8])\b(?!\s*(?:teeth|tooth))")
LINE_SPLIT = re.compile(r"[\n;]|(?<=[.])\s+")
CLASS_RE = {
    "Impacted":          re.compile(r"impact", re.I),
    "Caries":            re.compile(r"caries|decay|cavit", re.I),
    "Deep Caries":       re.compile(r"deep caries", re.I),
    "Periapical Lesion": re.compile(r"periapical|lesion|abscess", re.I),
}
IMPACT_RE = CLASS_RE["Impacted"]
NEG_RE = re.compile(r"\bno\b[^.]{0,50}\bimpact|not impacted|non-impacted|all .{0,20}erupted", re.I)


#gets the center of a box so we can check which tooth is closest
def centre(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def decode_image(b64_image):
    from PIL import Image
    blob = base64.b64decode(re.sub(r"^data:image/\w+;base64,", "", str(b64_image)))
    return Image.open(io.BytesIO(blob)).convert("RGB")


#no impacted teeth is still a real answer so keep the empty set
def extract_truth(op, kw):
    truth = {}
    for _, row in op.iterrows():
        answer = str(row.answer)
        if not kw.search(answer) or "box_2d" in answer:
            continue
        for sentence in LINE_SPLIT.split(answer):
            if not kw.search(sentence):
                continue
            if NEG_RE.search(sentence):
                truth.setdefault(row.image_name, set())
                continue
            codes = set()
            for first, second in FDI_RE.findall(sentence):
                code = first or second
                if code:
                    codes.add(code)
            if codes:
                truth.setdefault(row.image_name, set()).update(codes)
    return truth


#matches each finding to the closest numbered tooth
def detector_class_codes(tooth, disease, image, prior, cls_name, args):
    tooth_result = tooth.predict(image, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                 agnostic_nms=True, verbose=False)[0]
    tooth_boxes = []
    for box_xyxy in tooth_result.boxes.xyxy.tolist():
        tooth_boxes.append(tuple(round(coord) for coord in box_xyxy))
    codes = assign_fdi_positional(tooth_boxes, prior)

    disease_result = disease.predict(image, imgsz=args.imgsz, conf=args.dis_conf, verbose=False)[0]
    class_boxes = []
    for box_xyxy, cls_id in zip(disease_result.boxes.xyxy.tolist(), disease_result.boxes.cls.tolist()):
        if disease.names[int(cls_id)] == cls_name:
            class_boxes.append(tuple(round(coord) for coord in box_xyxy))

    pred = set()
    for box in class_boxes:
        #give the finding to the closest numbered tooth
        code = nearest_code_helper(box, tooth_boxes, codes)
        if code:
            pred.add(code)
    return class_boxes, pred


def nearest_code_helper(box, tooth_boxes, codes):
    center_x, center_y = centre(box)
    best_code = None
    best_distance = 1e9
    for tooth_box, code in zip(tooth_boxes, codes):
        if not code:
            continue
        tooth_x, tooth_y = centre(tooth_box)
        dx = tooth_x - center_x
        dy = tooth_y - center_y
        distance = dx ** 2 + dy ** 2
        if distance < best_distance:
            best_code = code
            best_distance = distance
    return best_code

def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tooth-weights", default="best2.pt")
    parser.add_argument("--disease-weights", default="best_disease.pt")
    parser.add_argument("--prior", default="detector/arch_prior.json")
    parser.add_argument("--data", default="data/open_ended.parquet")
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--dis-conf", type=float, default=0.25,
                        help="confidence for the disease detector (its own scale, not the tooth one)")
    parser.add_argument("--cls", default="Impacted", choices=list(CLASS_RE),
                        help="which DENTEX diagnosis class to score")
    parser.add_argument("--out", default="results/detector/disease_mmoral.csv")
    return parser.parse_args()


def compare_row_helper(name, gt, class_boxes, pred):
    #one row comparing the detector's teeth with the reference teeth
    row = {}
    row["image"] = name
    row["n_impact_boxes"] = len(class_boxes)
    row["truth"] = "|".join(sorted(gt))
    row["pred"] = "|".join(sorted(pred))
    row["n_truth"] = len(gt)
    row["n_pred"] = len(pred)
    row["count_ok"] = len(pred) == len(gt)
    row["exact_set"] = pred == gt
    row["hit"] = len(pred & gt)
    row["miss"] = len(gt - pred)
    row["extra"] = len(pred - gt)
    return row


def show_results_helper(df, out_path):
    n_images = len(df)
    tp = df.hit.sum()
    fn = df.miss.sum()
    fp = df.extra.sum()
    print(f"\nA. WHICH TEETH ARE IMPACTED (detection composed with numbering), {n_images} images")
    print(f"   exact set match : {df.exact_set.sum()}/{n_images} ({100*df.exact_set.mean():.0f}%)")
    print(f"   per-tooth  precision {tp/(tp+fp) if tp+fp else 0:.2f}  "
          f"recall {tp/(tp+fn) if tp+fn else 0:.2f}")
    print(f"\nB. HOW MANY ARE IMPACTED (detection alone, no numbering)")
    print(f"   right n findings: {df.count_ok.sum()}/{n_images} ({100*df.count_ok.mean():.0f}%)")
    print(f"   mean |error|    : {(df.n_pred-df.n_truth).abs().mean():.2f} findings")
    print(f"\n   worst rows:")
    for _, row in df[~df.exact_set].head(6).iterrows():
        print(f"     {row.image}  truth[{row.truth}]  pred[{row.pred}]")
    print(f"\nper-image -> {out_path}")


#separate cutoffs since the two detectors give different confidence scores
def main():
    args = read_args_helper()

    from ultralytics import YOLO

    op = pd.read_parquet(args.data)
    kw = CLASS_RE[args.cls]

    #checks which teeth matched, which got missed and which were extra
    truth = extract_truth(op, kw)
    print(f"[{args.cls}] {len(truth)} images whose reference answers name affected teeth by FDI code")
    n_pos = 0
    for codes in truth.values():
        if codes:
            n_pos += 1
    print(f"   of these, {n_pos} assert at least one, {len(truth)-n_pos} assert none")

    images = op.drop_duplicates("image_name").set_index("image_name")["image"]
    prior = json.load(open(args.prior))["median"]
    tooth = YOLO(args.tooth_weights)
    disease = YOLO(args.disease_weights)

    rows = []
    for name, gt in sorted(truth.items()):
        image = decode_image(images[name])
        class_boxes, pred = detector_class_codes(tooth, disease, image, prior, args.cls, args)
        rows.append(compare_row_helper(name, gt, class_boxes, pred))

    #shows how many flagged teeth were right and how many real ones we found
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    show_results_helper(df, args.out)


#only scores the impacted teeth if we start this file
if __name__ == "__main__":
    main()
