#this first map comes from asking a model to find teeth on its own
#tools to read the images and make a few requests at once
import argparse
import json
import os
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from dataio.data_loader import decode_image
import eval_open.run_batched as rb

load_dotenv(".env")
DATA = "data/open_ended.parquet"

#patient's rigth is on the left of the x-ray. ask for the teeth and boxes only
DET_PROMPT = (
    "You are a dental tooth-charting tool. This is a panoramic dental X-ray, {w} by {h} pixels, "
    "with (0,0) at the top-left. IMPORTANT: it is a panoramic view, so the patient's RIGHT side is "
    "on the LEFT of the image and the patient's LEFT is on the RIGHT of the image.\n"
    "List EVERY tooth that is present, by its FDI two-digit code. FDI: first digit is the quadrant "
    "(1=upper-right, 2=upper-left, 3=lower-left, 4=lower-right, using the patient's own right/left); "
    "second digit is 1..8 counting from the midline (1=central incisor ... 8=third molar).\n"
    "For each present tooth give a short location word and an approximate bounding box in pixels.\n"
    "Report ONLY which teeth are present, their FDI number, and where they are. Do NOT report caries, "
    "lesions, restorations, implants, or any finding or condition.\n"
    "Output STRICT JSON and nothing else:\n"
    '{{"total_present": <int>, "teeth": [{{"fdi": "18", "loc": "upper-right third molar", '
    '"box_2d": [x1,y1,x2,y2]}}, ...]}}'
)


#adds the actual image size before asking for the tooth positions
def detect_one(image_b64, model):
    image = decode_image(image_b64)
    width, height = image.size
    prompt = DET_PROMPT.format(w=width, h=height)
    return rb._openai(image_b64, "", prompt, model, None)


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--effort", default="medium", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-images", type=int, default=100)
    parser.add_argument("--out", default="reference/teeth_detections.json")
    return parser.parse_args()


def load_saved_maps_helper(path):
    #skip the ones we already have a map for
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            out = json.load(file)
    return out


def detect_job_helper(image_name, image_b64, model):
    #return the name too so we know which x-ray the reply is for
    return image_name, detect_one(image_b64, model)


#sets how many x-rays to run at once and which model to ask
def main():
    args = read_args_helper()
    rb.REASONING_EFFORT = args.effort
    print(f"detection: model={args.model} effort={args.effort} workers={args.workers}")

    df = pd.read_parquet(DATA)
    first_rows = df.drop_duplicates("image_name")
    images = first_rows.head(args.n_images)[["image_name", "image"]].values.tolist()

    out = load_saved_maps_helper(args.out)

    #sends a few x-rays at once so we don't wait on each one seperately
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        #skip pictures that already have a result
        futures = []
        for name, image_b64 in images:
            if name not in out:
                job = pool.submit(detect_job_helper, name, image_b64, args.model)
                futures.append(job)

        #save after every reply in case the run stops
        for future in as_completed(futures):
            name, raw = future.result()
            out[name] = raw
            with open(args.out, "w", encoding="utf-8") as file:
                json.dump(out, file, ensure_ascii=False, indent=0)
            print(f"  [{len(out)}/{len(images)}] {name}: {raw[:60].strip()}")
    print(f"wrote {len(out)} tooth maps -> {args.out}")


#only make maps if run directly
if __name__ == "__main__":
    main()
