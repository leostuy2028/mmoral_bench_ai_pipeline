#a tooth labeled twice could teach the detector to count it twice
#tools for reading the zip and making the training files
import argparse
import io
import json
import os
import random
from collections import Counter, defaultdict

#matches the 32 tooth codes to classes 0 thorugh 31
FDI = [f"{q}{t}" for q in (1, 2, 3, 4) for t in range(1, 9)]
FDI2CLS = {code: i for i, code in enumerate(FDI)}
ENUM = "training_data/quadrant_enumeration"
HF_URL = ("https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/"
          "DENTEX/training_data.zip")
MIN_BOXES = 4


#checks for repeated tooth numbers and too many or too few boxes
def duplicates_helper(codes):
    counts = Counter(codes)
    duplicates = []
    for code, count in counts.items():
        if count > 1:
            duplicates.append(code)
    return sorted(duplicates)


def qc_image(codes):
    dups = duplicates_helper(codes)
    if dups:
        return "excluded", "duplicate_fdi:" + ",".join(dups)
    if len(codes) > 32:
        return "excluded", "over_32_boxes"
    if len(codes) < MIN_BOXES:
        return "excluded", "too_few_boxes"
    return "ok", ""


#can read just the parts we need without downloading all 10.9 gb
def open_zip(source):
    if source.startswith("http"):
        from remotezip import RemoteZip
        return RemoteZip(source)
    import zipfile
    return zipfile.ZipFile(source)


def read_label_classes_helper(label_file):
    #the class is the first number on each line
    classes = []
    with open(label_file) as file:
        for line in file:
            if line.strip():
                fields = line.split()
                classes.append(fields[0])
    return classes


def label_problems_helper(label_file, classes, codes, single_class):
    problems = []
    if len(set(codes)) != len(codes):
        dup = duplicates_helper(codes)
        problems.append(f"{label_file}: duplicate tooth {dup} survived QC")
    if not (MIN_BOXES <= len(codes) <= 32):
        problems.append(f"{label_file}: {len(codes)} boxes, outside {MIN_BOXES}..32")
    if len(classes) != len(codes):
        problems.append(f"{label_file}: {len(classes)} label lines vs {len(codes)} codes")
    if single_class and set(classes) - {"0"}:
        problems.append(f"{label_file}: non-zero class in single-class mode")
    if not single_class and len(classes) != len(set(classes)):
        problems.append(f"{label_file}: duplicate class")
    return problems


#check the files again afetr saving. each tooth code should have one box
def verify_build(out, single_class):
    import glob
    codes_by_stem = {}
    with open(f"{out}/fdi_codes.json") as file:
        saved_codes = json.load(file)
    for file_name, code_list in saved_codes.items():
        stem, extension = os.path.splitext(file_name)
        codes_by_stem[stem] = code_list

    bad = []
    for label_file in sorted(glob.glob(f"{out}/labels/*/*.txt")):
        stem = os.path.splitext(os.path.basename(label_file))[0]
        classes = read_label_classes_helper(label_file)

        #every label file should match an image we kept
        codes = codes_by_stem.get(stem)
        if codes is None:
            bad.append(f"{label_file}: shipped but not in the kept set")
            continue
        bad += label_problems_helper(label_file, classes, codes, single_class)
    return bad


#puts the quadrant and position together to get the full fdi code
def parse_annotations(ann):
    quadrant_names = {cat["id"]: str(cat["name"]) for cat in ann["categories_1"]}
    tooth_names = {cat["id"]: str(cat["name"]) for cat in ann["categories_2"]}
    info = {img["id"]: img for img in ann["images"]}

    per = defaultdict(list)
    for annotation in ann["annotations"]:
        #join the quadrant and tooth numbers to get the FDI code
        quadrant = quadrant_names[annotation["category_id_1"]]
        tooth = tooth_names[annotation["category_id_2"]]
        code = quadrant + tooth
        image_id = annotation["image_id"]
        per[image_id].append((code, annotation["bbox"]))
    return info, per


#keeps a record of which x-rays passed and why the others didn't
def run_qc(info, per):
    report = []
    clean_ids = []
    for img_id in sorted(per):
        codes = [code for code, _ in per[img_id]]
        status, reason = qc_image(codes)
        report.append({"file": info[img_id]["file_name"], "n_boxes": len(codes),
                       "status": status, "reason": reason})
        if status == "ok":
            clean_ids.append(img_id)
    return report, clean_ids


#saves the x-ray with its boxes in yolo format
def write_image_and_label(z, args, info, per, img_id, split):
    from PIL import Image

    file_name = info[img_id]["file_name"]
    raw = z.read(f"{ENUM}/xrays/{file_name}")
    width, height = Image.open(io.BytesIO(raw)).size
    with open(f"{args.out}/images/{split}/{file_name}", "wb") as f:
        f.write(raw)

    lines = []
    for code, (box_x, box_y, box_w, box_h) in per[img_id]:
        cls = 0 if args.single_class else FDI2CLS[code]
        centre_x = (box_x + box_w / 2) / width
        centre_y = (box_y + box_h / 2) / height
        lines.append(f"{cls} {centre_x:.6f} {centre_y:.6f} "
                     f"{box_w / width:.6f} {box_h / height:.6f}")

    stem = os.path.splitext(file_name)[0]
    with open(f"{args.out}/labels/{split}/{stem}.txt", "w") as f:
        f.write("\n".join(lines))


#saves the full check and a separate list of the x-rays we dropped
def write_qc_report(args, report):
    import csv
    with open(f"{args.out}/qc_report.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "n_boxes", "status", "reason"])
        writer.writeheader()
        writer.writerows(report)

    excluded = [row for row in report if row["status"] == "excluded"]
    excluded_files = [row["file"] for row in excluded]
    reasons = {row["file"]: row["reason"] for row in excluded}
    with open(f"{args.out}/excluded.json", "w") as f:
        json.dump({"excluded_files": excluded_files, "reasons": reasons}, f, indent=1)
    return excluded


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="output dataset dir (e.g. a Google Drive path)")
    parser.add_argument("--source", default=HF_URL, help="DENTEX training zip URL or local .zip path")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--single-class", action="store_true",
                        help="write every tooth as class 0 (nc=1). Numbering then comes from detector/number_teeth.py, not from the network. This is the step-2 build.")
    return parser.parse_args()


def reset_folders_helper(out):
    #rebuilds both folders so there's nothing left from an older run
    import shutil
    for split in ("train", "val"):
        shutil.rmtree(f"{out}/images/{split}", ignore_errors=True)
        shutil.rmtree(f"{out}/labels/{split}", ignore_errors=True)
        os.makedirs(f"{out}/images/{split}", exist_ok=True)
        os.makedirs(f"{out}/labels/{split}", exist_ok=True)


def write_yaml_helper(args):
    with open(f"{args.out}/dentex.yaml", "w") as f:
        f.write(f"path: {args.out}\ntrain: images/train\nval: images/val\n")
        if args.single_class:
            f.write("nc: 1\nnames: ['tooth']\n")
        else:
            f.write(f"nc: {len(FDI)}\nnames: {FDI}\n")


def save_tooth_codes_helper(args, clean_ids, info, per):
    #remember which tooth codes belong to each image
    fdi_codes = {}
    for img_id in clean_ids:
        codes = []
        for code, _ in per[img_id]:
            codes.append(code)
        fdi_codes[info[img_id]["file_name"]] = codes
    with open(f"{args.out}/fdi_codes.json", "w") as f:
        json.dump(fdi_codes, f)


def show_summary_helper(args, clean_ids, val_ids, excluded):
    #the reason is the part before the colon
    reason_names = []
    for row in excluded:
        reason_names.append(row["reason"].split(":")[0])
    reasons = Counter(reason_names)

    verify_note = "no training/val label has a duplicate tooth."
    if args.single_class:
        verify_note = "box counts match QC, all class 0"

    print(f"kept {len(clean_ids)} clean images "
          f"({len(clean_ids) - len(val_ids)} train / {len(val_ids)} val)")
    print(f"EXCLUDED {len(excluded)} images -> {dict(reasons)}  (see qc_report.csv, excluded.json)")
    print("VERIFY OK: " + verify_note)
    print(f"wrote {args.out}/dentex.yaml")


#sets up the split and reads the labels from the zip
def main():
    args = read_args_helper()

    z = open_zip(args.source)
    ann = json.loads(z.read(f"{ENUM}/train_quadrant_enumeration.json"))
    info, per = parse_annotations(ann)

    #check the labels first so a bad one cant end up in either group
    report, clean_ids = run_qc(info, per)

    rng = random.Random(args.seed)
    rng.shuffle(clean_ids)
    n_val = int(len(clean_ids) * args.val_frac)
    val_ids = set(clean_ids[:n_val])

    reset_folders_helper(args.out)
    for img_id in clean_ids:
        split = "train"
        if img_id in val_ids:
            split = "val"
        write_image_and_label(z, args, info, per, img_id, split)

    #tells yolo where to find the images and which classes to use
    excluded = write_qc_report(args, report)
    write_yaml_helper(args)

    #checks the finished labels against the savd tooth codes before calling it done
    save_tooth_codes_helper(args, clean_ids, info, per)
    bad = verify_build(args.out, args.single_class)
    assert not bad, f"VERIFY FAILED: {bad[:3]} — bad labels leaked through"

    show_summary_helper(args, clean_ids, val_ids, excluded)


#only builds the training data if we run this file
if __name__ == "__main__":
    main()
