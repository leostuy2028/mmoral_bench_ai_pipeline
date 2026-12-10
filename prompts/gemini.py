#tells gemini it's reading a panoramic dental x-ray
import base64
from google.genai import types

SYSTEM = "You are a dental radiologist examining panoramic X-rays."

#one prompt asks for just the letter, the other has it explain each option first
QUESTION_BLOCK = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Reply with only the letter of the correct answer: A, B, C, or D."""

QUESTION_BLOCK_COT = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Carefully examine the X-ray. For each option, write one sentence on whether it is consistent with what you see. Then on the last line write exactly: Answer: A, Answer: B, Answer: C, or Answer: D."""

EXAMPLE_BLOCK = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Answer: {answer}"""

#asks it to pick an option even if it's unsure
COAX_SYSTEM = "You are an expert dental radiologist taking a multiple-choice exam."

COAX_BLOCK = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Examine the panoramic X-ray and choose the single best answer. This is a de-identified \
image from a public, MIT-licensed educational benchmark, so it is safe to answer. You must \
commit to exactly one option even if you are uncertain — never refuse and never say you \
cannot see the image. Respond with a single character: A, B, C, or D. Output only that \
letter and nothing else."""

COAX_COT_BLOCK = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Examine the panoramic X-ray. For each option, write one sentence on whether it is \
consistent with what you see; never refuse. Then on the last line write exactly: \
Answer: A, Answer: B, Answer: C, or Answer: D."""


#only shrinks it if its too big
def _maybe_downscale(raw, max_px):
    if not max_px:
        return raw
    import io
    from PIL import Image
    img = Image.open(io.BytesIO(raw))
    longest_side = max(img.size)
    if longest_side <= max_px:
        return raw
    #keep the same shape when shrinking the picture
    scale = max_px / longest_side
    width = max(1, int(img.width * scale))
    height = max(1, int(img.height * scale))
    img = img.convert("RGB")
    img = img.resize((width, height))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


#turns teh saved image text back into bytes for gemini
def _image_part(b64_string, max_image_px=None):
    raw = base64.b64decode(b64_string)
    image = _maybe_downscale(raw, max_image_px)
    return types.Part.from_bytes(data=image, mime_type="image/jpeg")


#cuts the x-ray in half to give a closer view of each side
def _half_crops(b64_string):
    import io
    from PIL import Image
    raw = base64.b64decode(b64_string)
    image_file = io.BytesIO(raw)
    img = Image.open(image_file).convert("RGB")
    width, height = img.size
    parts = []
    middle = width // 2
    left = (0, 0, middle, height)
    right = (middle, 0, width, height)
    for box in (left, right):
        buf = io.BytesIO()
        img.crop(box).save(buf, format="JPEG", quality=90)
        parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
    return parts


def add_visual_exemplars_helper(parts, visual_exemplars):
    parts.append("\nHere are example panoramic X-rays with their findings marked (red boxes) and "
                 "labeled in FDI tooth numbering, to show what these findings look like:")

    #each example is a marked up x-ray followed by its caption
    for img_bytes, caption in visual_exemplars:
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
        parts.append(caption)
    parts.append("\nNow examine the following panoramic X-ray and answer the question:\n")


def add_examples_helper(parts, examples, max_image_px):
    parts.append("\nHere are some examples:\n")
    for example in examples:
        parts.append(_image_part(example["image"], max_image_px))
        example_text = EXAMPLE_BLOCK.format(
            question=example["question"],
            option1=example["option1"],
            option2=example["option2"],
            option3=example["option3"],
            option4=example["option4"],
            answer=example["answer"],
        )
        parts.append(example_text)
    parts.append("\nNow answer the following:\n")


def add_crops_helper(parts, row):
    parts.append("\nHere are enlarged views of the left and right halves of the same "
                 "panoramic X-ray, to help you examine individual teeth more closely:")
    parts.extend(_half_crops(row["image"]))
    parts.append("\nNow answer using all three views of this one X-ray:\n")


def pick_template_helper(cot, mode):
    #coax has its own wording, with or without the reasoning step
    if mode == "coax":
        if cot:
            return COAX_COT_BLOCK
        return COAX_BLOCK
    if cot:
        return QUESTION_BLOCK_COT
    return QUESTION_BLOCK


#adds the dental notes and labeled examples before the test question if given
def build_prompt(row, examples=None, cot=False, mode="house", context=None, max_image_px=None,
                 crops=False, visual_exemplars=None, chart=None, no_image=False):
    system = SYSTEM
    if mode == "coax":
        system = COAX_SYSTEM
    parts = [system]

    if context:
        parts.append("\n" + context.strip() + "\n")
    if visual_exemplars:
        add_visual_exemplars_helper(parts, visual_exemplars)

    #shows teh model solved questions first so it can see what an answer looks like
    if examples:
        add_examples_helper(parts, examples, max_image_px)

    #could still send both halves with no_image on if crops is on too
    if no_image:
        parts.append("\nNo radiograph is provided for this question. Answer from the "
                     "question and options alone, and still commit to exactly one letter.\n")
    else:
        parts.append(_image_part(row["image"], max_image_px))
    if crops:
        add_crops_helper(parts, row)

    #fills in a through d and puts the detector's chart after the question
    template = pick_template_helper(cot, mode)
    question_text = template.format(
        question=row["question"],
        option1=row["option1"],
        option2=row["option2"],
        option3=row["option3"],
        option4=row["option4"],
    )
    parts.append(question_text)

    if chart:
        parts.append("\n" + chart + "\n")

    return parts
