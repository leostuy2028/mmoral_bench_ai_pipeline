#replaces the old map since it numbered about 75% of the teeth wrong
#adds the detector folder so python can find the numbering code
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


def open_image_helper(b64_image):
    from PIL import Image

    #the saved picture can start with a data label
    cleaned = re.sub(r"^data:image/\w+;base64,", "", str(b64_image))
    blob = base64.b64decode(cleaned)
    image_file = io.BytesIO(blob)
    return Image.open(image_file).convert("RGB")


def round_boxes_helper(result):
    #keep each box as a list for saving and a tuple for numbering
    boxes = []
    positions = []
    for box in result.boxes.xyxy.tolist():
        corners = []
        for coordinate in box:
            corners.append(round(coordinate))
        boxes.append(corners)
        positions.append(tuple(corners))
    return boxes, positions


def tooth_code_helper(tooth):
    return tooth["fdi"]


#coutns every box but only lists the teeth we could give a number to
def build_tooth_map(model, b64_image, prior, args):
    image = open_image_helper(b64_image)
    result = model.predict(image, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                           agnostic_nms=True, verbose=False)[0]

    boxes, positions = round_boxes_helper(result)
    confs = []
    for confidence in result.boxes.conf.tolist():
        confs.append(round(float(confidence), 3))
    codes = assign_fdi_positional(positions, prior)

    #leave out the boxes we could not number
    teeth = []
    for code, conf_val, box in zip(codes, confs, boxes):
        if code:
            teeth.append({"fdi": code, "conf": conf_val, "box": box})
    teeth.sort(key=tooth_code_helper)
    return {"count": len(boxes), "teeth": teeth}


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="best2.pt")
    parser.add_argument("--prior", default="detector/arch_prior.json")
    parser.add_argument("--data", default="data/open_ended.parquet")
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--out", default="reference/mmoral_map_v2.json")
    return parser.parse_args()


def show_summary_helper(out, args):
    #add up the boxes and the numbered teeth over every image
    n_numbered = 0
    n_boxes = 0
    for entry in out.values():
        n_numbered += len(entry["teeth"])
        n_boxes += entry["count"]
    print(f"{len(out)} images, {n_boxes} boxes, {n_numbered} numbered "
          f"({100*n_numbered/max(n_boxes,1):.0f}%) -> {args.out}")
    print(f"provenance: {args.weights} @ imgsz={args.imgsz} conf={args.conf} iou={args.iou}, "
          f"positional numbering from {args.prior}")


#builds a map for each of the 100 x-rays and saves them in one file
def main():
    args = read_args_helper()

    from ultralytics import YOLO

    prior = json.load(open(args.prior))["median"]
    df = pd.read_parquet(args.data)
    images = df.drop_duplicates("image_name").set_index("image_name")["image"]
    model = YOLO(args.weights)

    #one map for each x-ray
    out = {}
    for name, b64_image in images.items():
        out[name] = build_tooth_map(model, b64_image, prior, args)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    show_summary_helper(out, args)


#only builds the maps when run directly
if __name__ == "__main__":
    main()
