#cheks if a detector trained on dentex can count teeth on mmoral x-rays too
#waits to import the bigger libraries until we run the test
import argparse
import base64
import io
import os
import re


#looks for a number in wording like "28 teeth are visualized"
def gt_count(text):
    m = re.search(r"\b(\d{1,2})\s+teeth\s+(?:are\s+)?(?:visualized|present|detected)", str(text), re.I)
    if m:
        return int(m.group(1))
    return None


#if an x-ray has a few counts use the one that comes up most
def mode_count(counts):
    #take the first count if there is a tie
    common_counts = counts.mode()
    return int(common_counts.iloc[0])


def read_args_helper():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/open_ended.parquet")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="results/detector/mmoral_counts.csv")
    ap.add_argument("--map-out", default=None,
                    help="also dump the full FDI map (per tooth: fdi+box) as JSON here")
    return ap.parse_args()


def reference_counts_helper(op):
    #use the count that shows up most for each image
    op["gtc"] = op.answer.map(gt_count)
    with_count = op.dropna(subset=["gtc"])
    grouped = with_count.groupby("image_name")["gtc"]
    return grouped.agg(mode_count).to_dict()


def open_image_helper(b64):
    from PIL import Image

    #the saved picture can start with a data label
    cleaned = re.sub(r"^data:image/\w+;base64,", "", str(b64))
    raw = base64.b64decode(cleaned)
    image_file = io.BytesIO(raw)
    return Image.open(image_file).convert("RGB")


def count_all_images_helper(model, images, ref, args):
    from detect_utils import count_teeth, detect_map

    rows = []
    tmap = {}
    for name, b64 in images.items():
        img = open_image_helper(b64)
        pred_n = count_teeth(model, img, args.imgsz, args.conf)
        if args.map_out:
            tmap[name] = {"count": pred_n,
                          "teeth": detect_map(model, img, args.imgsz, args.conf)}

        #leave the difference blank if there is no reference count
        difference = ""
        if name in ref:
            difference = pred_n - ref[name]
        rows.append({"image": name, "detector_count": pred_n,
                     "ref_count": ref.get(name, ""), "diff": difference})
    return rows, tmap


def show_count_results_helper(df):
    scored = df[df.ref_count != ""].copy()
    scored["absdiff"] = (scored.detector_count - scored.ref_count).abs()
    n = len(scored)
    print(f"MMOral cross-scanner check ({n} images with a trusted reference count):")
    print(f"  exact match:        {(scored.absdiff == 0).sum()}/{n} "
          f"({(scored.absdiff == 0).mean() * 100:.0f}%)")
    print(f"  within 1 tooth:     {(scored.absdiff <= 1).sum()}/{n} "
          f"({(scored.absdiff <= 1).mean() * 100:.0f}%)")
    print(f"  mean |detector - reference|: {scored.absdiff.mean():.2f} teeth")
    print("\n  If this is poor, the DENTEX->MMOral scanner gap is real; "
          "fine-tune on a few hand/dentist-labeled MMOral images before trusting it.")


def save_outputs_helper(df, tmap, args):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nper-image detector vs reference counts -> {args.out}")
    if args.map_out:
        import json
        with open(args.map_out, "w") as f:
            json.dump(tmap, f)
        print(f"full FDI map ({len(tmap)} images) -> {args.map_out}")


#sets which weights to use and how sure the detector needs to be to keep a box
def main():
    args = read_args_helper()

    #gets one reference count per iamge even if it has a few questions
    import pandas as pd
    from ultralytics import YOLO

    op = pd.read_parquet(args.data)
    ref = reference_counts_helper(op)
    unique = op.drop_duplicates("image_name")
    by_name = unique.set_index("image_name")
    images = by_name["image"]

    #saves how far off the detector was for each x-ray
    model = YOLO(args.weights)
    rows, tmap = count_all_images_helper(model, images, ref, args)

    #checks exact counts and counts off by just one tooth
    df = pd.DataFrame(rows)
    show_count_results_helper(df)

    #saves the counts and the tooth map if requested
    save_outputs_helper(df, tmap, args)


#only runs detection if run directly
if __name__ == "__main__":
    main()
