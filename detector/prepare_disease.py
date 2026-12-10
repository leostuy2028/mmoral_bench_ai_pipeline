#a single box could be right here since only the teeth with findings get labeled
#tools for reading the disease labels and writing the new files
import argparse
import csv
import io
import json
import os
import random
import shutil
from collections import Counter, defaultdict

#sets 40 as the most boxes we'll keep on one x-ray
DISEASE = "training_data/quadrant-enumeration-disease"
ANN = f"{DISEASE}/train_quadrant_enumeration_disease.json"
HF_URL = ("https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/"
          "DENTEX/training_data.zip")
MAX_BOXES = 40


#opens the local zip if given or reads it online
def open_zip(source):
    if source.startswith("http"):
        from remotezip import RemoteZip
        return RemoteZip(source)
    import zipfile
    return zipfile.ZipFile(source)


#keeps 1 through 40 findings. a mouth can have just one cavity
def qc_image(n_boxes):
    if n_boxes < 1:
        return "excluded", "no_findings"
    if n_boxes > MAX_BOXES:
        return "excluded", f"over_{MAX_BOXES}_boxes"
    return "ok", ""


#smae 10% validation split and seed 0
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", default=HF_URL)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


#keeps the disease and the fdi code so we can check which tooth it was on
def labels_by_id_helper(categories):
    names = {}
    for category in categories:
        names[category["id"]] = category["name"]
    return names


def read_annotations(zip_file):
    data = zip_file.read(ANN)
    ann = json.loads(data)
    diagnosis = labels_by_id_helper(ann["categories_3"])
    #list the names in class number order
    names = []
    for category in sorted(ann["categories_3"], key=lambda item: item["id"]):
        names.append(category["name"])
    quad = labels_by_id_helper(ann["categories_1"])
    tooth = labels_by_id_helper(ann["categories_2"])
    info = {}
    for image in ann["images"]:
        info[image["id"]] = image

    per = defaultdict(list)
    for annotation in ann["annotations"]:
        quadrant = quad[annotation["category_id_1"]]
        number = tooth[annotation["category_id_2"]]
        fdi = quadrant + number
        class_id = annotation["category_id_3"]
        #the class must be in the list from the label file
        if class_id not in diagnosis:
            raise KeyError(class_id)
        image_id = annotation["image_id"]
        per[image_id].append((class_id, annotation["bbox"], fdi))
    return names, per, info


#checks each image before putting it in the clean list
def run_qc(per, info):
    report = []
    clean = []
    for img_id in sorted(per):
        status, reason = qc_image(len(per[img_id]))
        report.append({"file": info[img_id]["file_name"], "n_boxes": len(per[img_id]),
                       "status": status, "reason": reason})
        if status == "ok":
            clean.append(img_id)
    return report, clean


#clears the old train and validation files before writing new ones
def reset_output_dirs(out_dir):
    for split in ("train", "val"):
        shutil.rmtree(f"{out_dir}/images/{split}", ignore_errors=True)
        shutil.rmtree(f"{out_dir}/labels/{split}", ignore_errors=True)
        os.makedirs(f"{out_dir}/images/{split}", exist_ok=True)
        os.makedirs(f"{out_dir}/labels/{split}", exist_ok=True)


#divides the box measurements by imge size for yolo
def write_images_and_labels(zip_file, out_dir, clean, val_ids, per, info, names):
    from PIL import Image

    sidecar = {}
    for img_id in clean:
        file_name = info[img_id]["file_name"]
        split = "val" if img_id in val_ids else "train"
        raw = zip_file.read(f"{DISEASE}/xrays/{file_name}")
        image_width, image_height = Image.open(io.BytesIO(raw)).size
        with open(f"{out_dir}/images/{split}/{file_name}", "wb") as f:
            f.write(raw)
        lines = []
        codes = []
        for class_id, (x, y, box_width, box_height), fdi in per[img_id]:
            center_x = (x + box_width / 2) / image_width
            center_y = (y + box_height / 2) / image_height
            width_fraction = box_width / image_width
            height_fraction = box_height / image_height
            lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} "
                         f"{width_fraction:.6f} {height_fraction:.6f}")
            codes.append({"cls": names[class_id], "fdi": fdi})
        stem = os.path.splitext(file_name)[0]
        with open(f"{out_dir}/labels/{split}/{stem}.txt", "w") as f:
            f.write("\n".join(lines))
        sidecar[file_name] = codes
    return sidecar


#keeps the tooth numbers with the findings in a separate file
def write_metadata_files(out_dir, sidecar, report, names):
    with open(f"{out_dir}/findings.json", "w") as f:
        json.dump(sidecar, f)
    with open(f"{out_dir}/qc_report.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "n_boxes", "status", "reason"])
        writer.writeheader()
        writer.writerows(report)
    with open(f"{out_dir}/dentex.yaml", "w") as f:
        f.write(f"path: {out_dir}\ntrain: images/train\nval: images/val\n"
                f"nc: {len(names)}\nnames: {names}\n")


#check that every finding got a label and a real class id
def verify_labels(out_dir, sidecar, names):
    import glob
    bad = []
    for label_path in glob.glob(f"{out_dir}/labels/*/*.txt"):
        stem = os.path.splitext(os.path.basename(label_path))[0]
        got = []
        with open(label_path) as file:
            for line in file:
                if line.strip():
                    fields = line.split()
                    got.append(fields[0])
        want = [codes for file_name, codes in sidecar.items() if os.path.splitext(file_name)[0] == stem]
        if want and len(got) != len(want[0]):
            bad.append(f"{label_path}: {len(got)} labels vs {len(want[0])} findings")
        if any(int(class_id) >= len(names) for class_id in got):
            bad.append(f"{label_path}: class id outside 0..{len(names)-1}")
    assert not bad, f"VERIFY FAILED: {bad[:3]}"


#box totals here include the images we dropped too
def print_summary(out_dir, report, clean, val_ids, per, names):
    excluded = [row for row in report if row["status"] == "excluded"]
    reasons = Counter(row["reason"] for row in excluded)
    print(f"kept {len(clean)} images ({len(clean)-len(val_ids)} train / {len(val_ids)} val), "
          f"excluded {len(excluded)} {dict(reasons)}")
    print("classes:", names)
    box_counts = Counter()
    for boxes in per.values():
        for class_id, _, _ in boxes:
            box_counts[names[class_id]] += 1
    for class_name, count in box_counts.most_common():
        print(f"  {class_name:20} {count:5d} boxes")
    print("VERIFY OK: every label file matches its recorded findings")
    print(f"wrote {out_dir}/dentex.yaml  (+ findings.json carrying each finding's FDI code)")


#checks and splits the data, writes the files then chcks the labels again
def main():
    args = parse_args()

    zip_file = open_zip(args.source)
    names, per, info = read_annotations(zip_file)
    report, clean = run_qc(per, info)

    rng = random.Random(args.seed)
    rng.shuffle(clean)
    val_ids = set(clean[: int(len(clean) * args.val_frac)])

    reset_output_dirs(args.out)
    sidecar = write_images_and_labels(zip_file, args.out, clean, val_ids, per, info, names)
    write_metadata_files(args.out, sidecar, report, names)
    verify_labels(args.out, sidecar, names)
    print_summary(args.out, report, clean, val_ids, per, names)


#only makes the disease dataset if started directly
if __name__ == "__main__":
    main()
