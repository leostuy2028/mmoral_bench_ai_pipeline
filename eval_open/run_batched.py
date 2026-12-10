#sends the x-ray once for all its questions so we use way less input tokens
#number each reply so we can match it back to the question
import argparse
import base64
import json
import os
import re
import time
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from dataio.data_loader import decode_image
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt
from eval_open.prompts_open import COAX_SYSTEM

load_dotenv(".env")
DATA = "data/open_ended.parquet"
PRIMER = "reference/opg_primer.txt"
RUBRIC = "original"

FORMAT_INSTR = (
    "\n\nYou are shown ONE panoramic dental X-ray. Answer EACH numbered question below "
    "about THIS image, in order. Give a direct clinical answer to every question. "
    "Format your reply as one answer per question, each on its own block, prefixed by the "
    "question number and a period, exactly like:\n1. <answer to Q1>\n2. <answer to Q2>\n")

_clients = {}


#empty function left over from earlier
def _img_tokens_note():
    pass


#extra directions we can turn on separately
OVERLAY_NOTE = (
    "The green two-digit numbers printed on THIS X-ray are FDI tooth codes labeling each "
    "tooth (placed by a tooth-detection tool; they mark tooth identity and position ONLY, "
    "not findings). Use them to state which numbered tooth a finding sits on, and to count teeth.")


CONCISE_NOTE = (
    "\n\nAnswer as tersely as each question demands, matching the style of a terse clinical key. "
    "When a question asks WHICH tooth/teeth, name only the single most-likely FDI code; add another "
    "only if the finding is unmistakably on more than one tooth. Do NOT list differential candidates "
    "or extra teeth to be safe — naming an extra wrong tooth is penalized. Commit to your best single answer.")


PRECISION_NOTE = (
    "\n\nWhen a question asks you to SUMMARIZE or write a REPORT or CAPTION of the overall findings, "
    "report only the teeth and findings you are confident are present; do not add extra teeth or "
    "findings just to be thorough, because naming a finding that is not there is penalized. For a "
    "specific question (how many teeth, which tooth, a single named condition), answer it fully as usual.")


#puts the notes and any detector hints before the numbered questions
def build_user(primer, questions, detection_text=None, overlay=False, concise=False, precision=False):
    lines = []
    for number, question in enumerate(questions, start=1):
        lines.append(f"{number}. {question}")
    qs = "\n".join(lines)
    det = ""
    if overlay:
        det = "\n\n" + OVERLAY_NOTE + "\n"
    elif detection_text:
        det = ("\n\nTOOTH CHART for THIS X-ray, produced by a tooth-detection tool (FDI numbers and "
               "locations only; it reports tooth presence/position, NOT findings). Use it to decide "
               "which numbered tooth a finding sits on, and to count teeth:\n"
               + str(detection_text).strip() + "\n")
    con = CONCISE_NOTE if concise else ""
    prec = PRECISION_NOTE if precision else ""
    return f"{primer.strip()}{det}{FORMAT_INSTR}{con}{prec}\nQuestions:\n{qs}"


#red boxes show the model what the finding looks like in the examples
EXEMPLAR_INTRO = ("Here are example panoramic X-rays with their findings marked (red boxes) "
                  "and labeled in FDI tooth numbering, to show what these findings look like:")
EXEMPLAR_OUTRO = "Now examine the patient's panoramic X-ray below and answer the questions."


def load_exemplars(path):
    manifest = json.load(open(path, encoding="utf-8"))
    manifest_dir = os.path.dirname(os.path.abspath(path))

    def resolve(rel_path):
        for candidate in (os.path.join(manifest_dir, rel_path), os.path.join(manifest_dir, os.path.basename(rel_path))):
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(rel_path)

    exemplars = []
    for entry in manifest["exemplars"]:
        image_path = resolve(entry["image"])
        image_b64 = base64.b64encode(open(image_path, "rb").read()).decode()
        exemplars.append((image_b64, entry["caption"]))
    return exemplars


#these settings carry over to later calls in the same run
REASONING_EFFORT = "minimal"
_MAXTOK = {"minimal": 12000, "low": 16000, "medium": 24000, "high": 32000}
THINKING_BUDGET = 0


def _exemplar_content_blocks(exemplars, image_block):
    blocks = [{"type": "text", "text": EXEMPLAR_INTRO}]
    for exemplar_b64, caption in exemplars:
        blocks.append(image_block(exemplar_b64))
        blocks.append({"type": "text", "text": caption})
    blocks.append({"type": "text", "text": EXEMPLAR_OUTRO})
    return blocks


#adds exampels if given and sends gpt the test x-ray at high detail
def _openai(image_b64, system, user, model, exemplars=None):
    import openai
    client = _clients.setdefault("openai", openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                                                          timeout=600, max_retries=5))

    def image_block(b64):
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}}

    content = []
    if exemplars:
        content += _exemplar_content_blocks(exemplars, image_block)
    content.append({"type": "text", "text": user})
    content.append(image_block(image_b64))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    kwargs = dict(model=model, messages=messages)
    if model.startswith("gpt-5") or re.match(r"^o\d", model):
        kwargs["max_completion_tokens"] = _MAXTOK.get(REASONING_EFFORT, 16000)
        kwargs["reasoning_effort"] = REASONING_EFFORT
    else:
        kwargs["max_tokens"] = 4096
        kwargs["temperature"] = 0.0
    return client.chat.completions.create(**kwargs).choices[0].message.content or ""


#joins the text pieces claude sends back into one reply
def _anthropic(image_b64, system, user, model, exemplars=None):
    import anthropic
    client = _clients.setdefault("anthropic", anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]))

    def image_block(b64):
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}

    content = []
    if exemplars:
        content += _exemplar_content_blocks(exemplars, image_block)
    content += [{"type": "text", "text": user}, image_block(image_b64)]
    resp = client.messages.create(model=model, max_tokens=4096, temperature=0.0, system=system,
                                  messages=[{"role": "user", "content": content}])
    #skip blocks that contain no answer text
    parts = []
    for block in resp.content:
        if block.type == "text":
            parts.append(block.text)
    return "".join(parts)


#gemini can also get the questions without the x-ray for the no image test
def _gemini(image_b64, system, user, model, exemplars=None, no_image=False):
    from google import genai
    from google.genai import types
    client = _clients.setdefault("gemini", genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
    parts = [f"{system}\n\n"]
    if exemplars:
        parts.append(EXEMPLAR_INTRO)
        for exemplar_b64, caption in exemplars:
            parts.append(decode_image(exemplar_b64))
            parts.append(caption)
        parts.append(EXEMPLAR_OUTRO)
    if no_image:
        parts += [user, "\n(No radiograph is provided. Answer from the questions alone.)\n"]
    else:
        parts += [user, decode_image(image_b64)]
    max_out = 4096 + (THINKING_BUDGET if THINKING_BUDGET > 0 else 0)
    resp = client.models.generate_content(model=model, contents=parts,
        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_out,
            thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET)))
    return resp.text or ""


PROVIDERS = {"openai": _openai, "anthropic": _anthropic, "gemini": _gemini}


#checks for 3. or 3) etc. could split a numbered list into seperate answers
def parse_numbered(raw, n):
    parts = re.split(r'(?m)^\s*(\d{1,2})[.)]\s+', raw.strip())
    got = {}
    for i in range(1, len(parts) - 1, 2):
        try:
            got[int(parts[i])] = parts[i + 1].strip()
        except ValueError:
            continue
    #leave a blank for any missing answer
    answers = []
    for number in range(1, n + 1):
        answers.append(got.get(number, ""))
    return answers


#tries again if more than one answer is missing
def answer_image(image_b64, questions, primer, system, provider, model, retries=3,
                 exemplars=None, detection_text=None, overlay=False, concise=False, precision=False,
                 no_image=False):
    user = build_user(primer, questions, detection_text, overlay=overlay, concise=concise, precision=precision)
    raw = ""
    for attempt in range(retries):
        try:
            kwargs = {}
            if no_image and provider == "gemini":
                kwargs["no_image"] = True
            raw = PROVIDERS[provider](image_b64, system, user, model, exemplars, **kwargs)
            answers = parse_numbered(raw, len(questions))
            answered = 0
            for answer in answers:
                if answer:
                    answered += 1
            minimum = max(1, len(questions) - 1)
            if answered >= minimum:
                return answers, raw
            print(f"    [parse] only {answered}/{len(questions)} parsed; retry")
        except Exception as err:
            print(f"    [answer] {provider}/{model} error (try {attempt+1}): {err}")
            time.sleep(2 ** attempt)
    answers = parse_numbered(raw, len(questions))
    return answers, raw


def load_saved_answers_helper(ans_out):
    #pick up the answers saved by an earlier run
    records = []
    done = set()
    if Path(ans_out).exists():
        records = pd.read_csv(ans_out).to_dict("records")
        for record in records:
            done.add(record["image_name"])
    return records, done


def answer_one_image_helper(image_name, df, primer, args, exemplars, detections):
    group = df[df["image_name"] == image_name].sort_values("index")

    #use the numbered overlay picture if we were given a folder of them
    if args.overlay_dir:
        image_b64 = base64.b64encode(open(os.path.join(args.overlay_dir, image_name), "rb").read()).decode()
    else:
        image_b64 = group.iloc[0]["image"]

    answers, _ = answer_image(image_b64, group["question"].tolist(), primer,
                              COAX_SYSTEM, args.provider, args.model, exemplars=exemplars,
                              detection_text=detections.get(image_name), overlay=bool(args.overlay_dir),
                              concise=args.concise, precision=args.precision,
                              no_image=args.no_image)
    return image_name, group, answers


def add_records_helper(records, image_name, group, answers):
    #one record for each question about this x-ray
    questions = group["question"].tolist()
    indices = group["index"].tolist()
    ground_truths = group["answer"].tolist()
    for i, index in enumerate(indices):
        records.append({"index": int(index), "image_name": image_name, "question": questions[i],
                        "gt": str(ground_truths[i]), "answer": answers[i]})
    return len(questions)


#skip finished images and only let one thread write to the csv at a time
def phase1_answer_images(images, df, primer, args, exemplars, detections, ans_out):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    records, done = load_saved_answers_helper(ans_out)
    todo = []
    for image_name in images:
        if image_name not in done:
            todo.append(image_name)

    n = len(done)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for image_name in todo:
            job = pool.submit(answer_one_image_helper, image_name, df, primer, args,
                              exemplars, detections)
            futures.append(job)

        #save after every image in case the run stops
        for future in as_completed(futures):
            image_name, group, answers = future.result()
            n_questions = add_records_helper(records, image_name, group, answers)
            pd.DataFrame(records).to_csv(ans_out, index=False)
            n += 1
            print(f"  [{n}/{len(images)}] {image_name}: {n_questions} Q answered")
    return pd.DataFrame(records)


#grade the answers separately so we can use them again with another judge
def phase2_grade_answers(answers, score_out):
    records, done = [], set()
    if Path(score_out).exists():
        records = pd.read_csv(score_out).to_dict("records")
        done = {int(r["index"]) for r in records}
    for _, row in answers.iterrows():
        if int(row["index"]) in done:
            continue
        score, _ = grade(build_grading_prompt(row["question"], row["gt"], row["answer"], RUBRIC), judge="gpt-4o")
        records.append({"index": int(row["index"]), "score": score})
        pd.DataFrame(records).to_csv(score_out, index=False)
    return pd.DataFrame(records)


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", required=True, choices=list(PROVIDERS))
    parser.add_argument("--n-images", type=int, default=100, help="limit unique images (for smoke)")
    parser.add_argument("--judge", default="gpt-4o")
    parser.add_argument("--exemplars", default=None, help="visual-exemplar manifest json (e.g. reference/exemplars_v2.json)")
    parser.add_argument("--detections", default=None, help="tooth-map json {image_name: chart} from detect_teeth.py")
    parser.add_argument("--overlay-dir", default=None,
                        help="dir of numbered-box overlay JPEGs <image_name>; used INSTEAD of the parquet image, "
                             "with the plain OVERLAY_NOTE (not the TOOTH CHART text template)")
    parser.add_argument("--images-file", default=None,
                        help="restrict to image_names listed in this file (json list, json {name:...}, or one-per-line)")
    parser.add_argument("--reasoning-effort", default="minimal", choices=["minimal", "low", "medium", "high"],
                        help="OpenAI reasoning-model effort (gpt-5*/o*)")
    parser.add_argument("--thinking-budget", type=int, default=0, help="Gemini thinking-token budget (0 = off)")
    parser.add_argument("--no-image", action="store_true",
                        help="E3 on the free-text half: send the questions with NO X-ray")
    parser.add_argument("--concise", action="store_true", help="append CONCISE_NOTE (commit to single best answer, no over-listing)")
    parser.add_argument("--precision", action="store_true", help="append PRECISION_NOTE (scoped: be selective on summary/report questions only)")
    parser.add_argument("--workers", type=int, default=1, help="parallel image calls in phase 1")
    parser.add_argument("--tag", default=None)
    return parser.parse_args()


def load_extras_helper(args):
    #the example images and tooth maps are both optional
    exemplars = None
    if args.exemplars:
        exemplars = load_exemplars(args.exemplars)
    if exemplars:
        print(f"loaded {len(exemplars)} visual exemplars from {args.exemplars}")

    detections = {}
    if args.detections:
        detections = json.load(open(args.detections, encoding="utf-8"))
    if detections:
        print(f"loaded {len(detections)} tooth-detection maps from {args.detections}")
    return exemplars, detections


def pick_images_helper(df, args):
    images = sorted(df["image_name"].unique())
    if args.images_file:
        images = restrict_to_images_file(images, args.images_file)
    return images[:args.n_images]


#options for which images, model and extra instructions to use
def main():
    args = read_args_helper()
    global REASONING_EFFORT, THINKING_BUDGET
    REASONING_EFFORT = args.reasoning_effort
    THINKING_BUDGET = args.thinking_budget
    #sorts the x-rays before taking a smaller set so the same ones get tested
    print(f"reasoning_effort = {REASONING_EFFORT} | thinking_budget = {THINKING_BUDGET}")
    if args.overlay_dir:
        print(f"OVERLAY mode: images from {args.overlay_dir} (note = OVERLAY_NOTE)")
    tag = args.tag or f"{args.model.replace('/','-')}_batched"
    exemplars, detections = load_extras_helper(args)
    ans_out = f"results/open/batched_{tag}_answers.csv"
    score_out = f"results/open/batched_{tag}_scores.csv"
    Path("results/open").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA)
    primer = open(PRIMER, encoding="utf-8").read()
    images = pick_images_helper(df, args)

    #get the anwsers first, then grade them and print the average
    answers = phase1_answer_images(images, df, primer, args, exemplars, detections, ans_out)

    scores = phase2_grade_answers(answers, score_out)
    print(f"\n{args.model}: overall {scores.score.mean()*100:.1f}%  (n={len(scores)})  -> {score_out}")


#only uses the x-rays named in the file if we give it one
def restrict_to_images_file(images, images_file):
    raw = open(images_file, encoding="utf-8").read().strip()
    try:
        obj = json.loads(raw)
        keep = set(obj) if isinstance(obj, list) else {k for k in obj if not k.startswith("_")}
    except json.JSONDecodeError:
        keep = {line.strip() for line in raw.splitlines() if line.strip()}
    restricted = [image_name for image_name in images if image_name in keep]
    print(f"images-file: restricted to {len(restricted)} images")
    return restricted


#only starts the batch when we run this file
if __name__ == "__main__":
    main()
