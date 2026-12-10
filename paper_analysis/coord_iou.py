#higher score with bad boxes could mean its just giving points for the format
#looks for box_2d followed by 4 coordinates
import re
import sys
import pandas as pd

BOX_RE = re.compile(r'box_2d"?\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]')


#keeps every box in the reply in case there's more than one finding
def boxes(text):
    found = []
    for match in BOX_RE.findall(str(text)):
        #the four numbers give us two corners
        x1, y1, x2, y2 = match
        box = (int(x1), int(y1), int(x2), int(y2))
        found.append(box)
    return found


def area_helper(x1, y1, x2, y2):
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    return width * height


#overlap / total area covered. return 0 if theres no area
def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    overlap = area_helper(ix1, iy1, ix2, iy2)
    area_a = area_helper(ax1, ay1, ax2, ay2)
    area_b = area_helper(bx1, by1, bx2, by2)

    #both boxes include the part they share
    union = area_a + area_b - overlap
    if union > 0:
        return overlap / union
    return 0.0


def best_overlap_helper(reference, model_boxes):
    best = 0.0
    for box in model_boxes:
        overlap = iou(reference, box)
        if overlap > best:
            best = overlap
    return best


def collect_best_overlaps_helper(df):
    best_ious = []
    n_emit = 0
    n_ref = 0
    n_pairs = 0

    #each row has the model's boxes and the reference boxes
    for _, row in df.iterrows():
        model_boxes = boxes(row["answer"])
        ref_boxes = boxes(row["gt"])
        n_emit += len(model_boxes)
        n_ref += len(ref_boxes)

        #we can only compare when both sides gave a box
        if not model_boxes or not ref_boxes:
            continue

        #find the closest model box for each reference box
        for gt_box in ref_boxes:
            best = best_overlap_helper(gt_box, model_boxes)
            best_ious.append(best)
            n_pairs += 1

    return best_ious, n_emit, n_ref, n_pairs


def show_overlap_scores_helper(ious):
    print(f"best-match IoU vs reference boxes:")
    print(f"  mean   {ious.mean():.3f}   median {ious.median():.3f}   max {ious.max():.3f}")

    #turn each cutoff into a percent of the boxes
    hits = (ious >= 0.5).mean() * 100
    partial = (ious >= 0.3).mean() * 100
    misses = (ious == 0).mean() * 100
    print(f"  IoU>=0.5 (a real hit): {hits:.0f}%   "
          f"IoU>=0.3: {partial:.0f}%   IoU==0 (miss): {misses:.0f}%")


#only checks questions that got a box back so missing boxes aren't counted as misses
def main(path, arm="coax_primer_coords"):
    #only look at one arm of the run
    df = pd.read_csv(path)
    df = df[df.arm == arm]

    best_ious, n_emit, n_ref, n_pairs = collect_best_overlaps_helper(df)

    #keep the old zero score if there are no pairs
    if not best_ious:
        best_ious = [0.0]
    ious = pd.Series(best_ious)

    print(f"file: {path}   arm: {arm}   items: {df['index'].nunique()}")
    print(f"model emitted boxes: {n_emit}   reference boxes: {n_ref}")
    print(f"comparable reference boxes (item had both): {n_pairs}")
    show_overlap_scores_helper(ious)


#uses the saved run unless we pass in another file
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "results/open/coordarms_gpt4o_n30_answers.csv")
