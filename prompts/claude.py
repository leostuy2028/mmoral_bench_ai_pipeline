SYSTEM = "You are a dental radiologist examining panoramic X-rays."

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

# --- coax (identical wording to prompts/gpt.py, so all families share one prompt) ---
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


def _image_part(b64_string):
    source = {}
    source["type"] = "base64"
    source["media_type"] = "image/jpeg"
    source["data"] = b64_string
    return {"type": "image", "source": source}


def _image_bytes_part(img_bytes):
    """Image content part from raw bytes (visual exemplars arrive as bytes, not base64)."""
    import base64
    encoded = base64.b64encode(img_bytes)
    text = encoded.decode()
    return _image_part(text)


def _text_part(text):
    return {"type": "text", "text": text}


def add_visual_exemplars_helper(content, visual_exemplars):
    content.append(_text_part("\nHere are example panoramic X-rays with their findings marked "
                              "(red boxes) and labeled in FDI tooth numbering, to show what these "
                              "findings look like:"))

    #each example is a marked up x-ray followed by its caption
    for img_bytes, caption in visual_exemplars:
        content.append(_image_bytes_part(img_bytes))
        content.append(_text_part(caption))
    content.append(_text_part("\nNow examine the following panoramic X-ray and answer the question:\n"))


def add_examples_helper(content, examples):
    content.append(_text_part("Here are some examples:\n"))

    #each example is an x-ray followed by a solved question
    for example in examples:
        content.append(_image_part(example["image"]))
        example_text = EXAMPLE_BLOCK.format(
            question=example["question"],
            option1=example["option1"],
            option2=example["option2"],
            option3=example["option3"],
            option4=example["option4"],
            answer=example["answer"],
        )
        content.append(_text_part(example_text))
    content.append(_text_part("\nNow answer the following:\n"))


def pick_template_helper(cot, mode):
    #coax has its own wording, with or without the reasoning step
    if mode == "coax":
        if cot:
            return COAX_COT_BLOCK
        return COAX_BLOCK
    if cot:
        return QUESTION_BLOCK_COT
    return QUESTION_BLOCK


def build_prompt(row, examples=None, cot=False, mode="house", context=None, visual_exemplars=None):
    """
    Build an Anthropic messages payload for a closed-ended question.

    Args:
        row: a single row from the closed_ended dataframe
        examples: optional list of rows to use as few-shot context
        cot: if True, use chain-of-thought prompt
        context: optional fixed reference text prepended as a preamble (E11, §5.4)
        visual_exemplars: optional list of (image_bytes, caption) labeled examples,
            prepended before the question (P13 visual few-shot). Mirrors prompts/gemini.py
            so the Claude runs are directly comparable to the Gemini ones.

    Returns:
        (system, messages) tuple to pass to client.messages.create()
    """
    content = []

    #the extra material goes before the real question
    if context:
        content.append(_text_part(context.strip() + "\n"))
    if visual_exemplars:
        add_visual_exemplars_helper(content, visual_exemplars)
    if examples:
        add_examples_helper(content, examples)

    #the x-ray comes right before its question
    content.append(_image_part(row["image"]))
    template = pick_template_helper(cot, mode)
    question_text = template.format(
        question=row["question"],
        option1=row["option1"],
        option2=row["option2"],
        option3=row["option3"],
        option4=row["option4"],
    )
    content.append(_text_part(question_text))

    system = SYSTEM
    if mode == "coax":
        system = COAX_SYSTEM
    return system, [{"role": "user", "content": content}]
