#could get good boxes and still get the total number of teeth wrong
#waits to load the bigger libraries until main runs
import argparse
import glob
import os


#sets the weights and cutoff for the validation run
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold")
    parser.add_argument("--report", default=None, help="optional path to write a CSV of per-image counts")
    return parser.parse_args()


#counts before and after removing duplicates and also coutns distinct tooth numbers
def read_classes_helper(label_path):
    classes = []
    if os.path.exists(label_path):
        with open(label_path) as file:
            for line in file:
                fields = line.split()
                classes.append(int(fields[0]))
    return classes


def count_one_image(model, image_path, root, val_split, args, predict_boxes, dedup_fdi):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    label_path = os.path.join(root, "labels", val_split, stem + ".txt")
    true = read_classes_helper(label_path)
    true_set = set(true)

    #count the boxes before dropping repeated tooth numbers
    raw_boxes = predict_boxes(model, image_path, args.imgsz, args.conf, agnostic=False)
    raw_n = len(raw_boxes)
    agnostic_boxes = predict_boxes(model, image_path, args.imgsz, args.conf, agnostic=True)
    enum = set(dedup_fdi(agnostic_boxes))
    return {
        "stem": stem,
        "true_n": len(true),
        "raw_n": raw_n,
        "phys_n": len(agnostic_boxes),
        "enum_n": len(enum),
        "fdi_hit": len(true_set & enum),
    }


#adds up the errors for each way of counting across the same images
def score_images(model, imgs, root, val_split, args, predict_boxes, dedup_fdi):
    stats = {"raw_exact": 0, "phys_exact": 0, "enum_exact": 0,
             "raw_err": [], "phys_err": [], "enum_err": [],
             "fdi_hit": 0, "fdi_tot": 0, "rows": []}
    for image_path in imgs:
        one = count_one_image(model, image_path, root, val_split, args, predict_boxes, dedup_fdi)
        true_n = one["true_n"]
        raw_n = one["raw_n"]
        phys_n = one["phys_n"]
        enum_n = one["enum_n"]

        stats["raw_err"].append(abs(raw_n - true_n))
        stats["raw_exact"] += (raw_n == true_n)
        stats["phys_err"].append(abs(phys_n - true_n))
        stats["phys_exact"] += (phys_n == true_n)
        stats["enum_err"].append(abs(enum_n - true_n))
        stats["enum_exact"] += (enum_n == true_n)
        stats["fdi_tot"] += true_n
        stats["fdi_hit"] += one["fdi_hit"]
        stats["rows"].append((one["stem"], true_n, raw_n, phys_n, enum_n, phys_n - true_n))
    return stats


#shows how often the count was right and how far off it was on average
def print_count_report(stats, n, single):
    raw_exact = stats["raw_exact"]
    phys_exact = stats["phys_exact"]
    enum_exact = stats["enum_exact"]
    print(f"COUNT raw      (per-class NMS):    exact {raw_exact:2d}/{n} ({raw_exact / n * 100:2.0f}%)   "
          f"mean |err| {sum(stats['raw_err']) / n:.2f} teeth")
    print(f"COUNT physical (agnostic NMS):     exact {phys_exact:2d}/{n} ({phys_exact / n * 100:2.0f}%)   "
          f"mean |err| {sum(stats['phys_err']) / n:.2f} teeth"
          + ("   <- THE GATE in single-class mode" if single else ""))
    if single:
        print("COUNT enum / FDI:                  n/a — this model has ONE class, so there is no "
              "FDI code to score here.")
        print("                                   Numbering is scored separately, against the "
              "benchmark's own answers, by detector/eval_numbering.py.")
    else:
        fdi_hit = stats["fdi_hit"]
        fdi_tot = stats["fdi_tot"]
        print(f"COUNT enum     (agnostic + 1/FDI): exact {enum_exact:2d}/{n} ({enum_exact / n * 100:2.0f}%)   "
              f"mean |err| {sum(stats['enum_err']) / n:.2f} teeth")
        print(f"FDI:           {fdi_hit}/{fdi_tot} true teeth detected with the right number "
              f"({fdi_hit / max(fdi_tot, 1) * 100:.0f}%)")


#prints the 10 biggest misses so we can look at those x-rays
def print_worst_errors(rows):
    print("\nWorst PHYSICAL count errors (true -> predicted):")
    ranked = sorted(rows, key=lambda row: -abs(row[5]))
    worst = ranked[:10]
    for stem, true_n, raw_n, phys_n, enum_n, err in worst:
        print(f"  {stem}:  true {true_n:2d}  physical {phys_n:2d}  ({err:+d})   "
              f"[raw {raw_n}, enum {enum_n}]")


#saves each count so we can check individual images later
def write_report(report_path, rows):
    import csv
    with open(report_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "true_count", "raw_count", "physical_count", "enum_count", "physical_error"])
        writer.writerows(rows)
    print(f"\nper-image counts -> {report_path}")


#checks box overlap and tooth coutns separately on the validation images
def main():
    args = parse_args()

    import yaml as pyyaml
    from ultralytics import YOLO
    from detect_utils import predict_boxes, dedup_fdi
    model = YOLO(args.weights)

    metrics = model.val(data=args.data, imgsz=args.imgsz, plots=True, verbose=False)
    print(f"DETECTION:  mAP50 = {metrics.box.map50:.3f}   mAP50-95 = {metrics.box.map:.3f}")

    cfg = pyyaml.safe_load(open(args.data))
    root = cfg["path"]
    valrel = cfg["val"]
    val_split = os.path.basename(valrel.rstrip("/"))
    imgs = sorted(glob.glob(os.path.join(root, valrel, "*")))
    stats = score_images(model, imgs, root, val_split, args, predict_boxes, dedup_fdi)

    n = max(len(imgs), 1)
    single = int(cfg.get("nc", 32)) == 1
    print_count_report(stats, n, single)
    print_worst_errors(stats["rows"])
    if args.report:
        write_report(args.report, stats["rows"])


#only runs validation if run directly
if __name__ == "__main__":
    main()
