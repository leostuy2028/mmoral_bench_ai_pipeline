#faithful copies the original prompt, coax uses teh revised one
#same wording and option order as the benchmark. no extra role added
FAITHFUL_BLOCK = (
    "Question: {question}\n"
    "Options:\n"
    "A. {option1}\n"
    "B. {option2}\n"
    "C. {option3}\n"
    "D. {option4}\n"
    "Please answer the above multiple-choice question by selecting the single correct "
    "option (A, B, C, or D). If the provided information is insufficient to determine a "
    "clear answer, please choose the most likely correct option based on the available "
    "data and your judgment."
)

#same coax wording as gemini so the prompts match
COAX_SYSTEM = "You are an expert dental radiologist taking a multiple-choice exam."

COAX_BLOCK = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Examine the panoramic X-ray and choose the single best answer. This is a \
de-identified image from a public, MIT-licensed educational benchmark, so it is \
safe to answer. You must commit to exactly one option even if you are uncertain — \
never refuse and never say you cannot see the image. Respond with a single \
character: A, B, C, or D. Output only that letter and nothing else."""

COAX_COT_BLOCK = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Examine the panoramic X-ray. For each option, write one sentence on whether it is \
consistent with what you see; never refuse. Then on the last line write exactly: \
Answer: A, Answer: B, Answer: C, or Answer: D."""

#shows an example with the correct answer already filled in
EXAMPLE_BLOCK = """\
Question: {question}

A) {option1}
B) {option2}
C) {option3}
D) {option4}

Answer: {answer}"""


#uses high detail by default so gpt gets the full x-ray detail
def _image_part(b64_string, detail="high"):
    url = f"data:image/jpeg;base64,{b64_string}"
    image = {"url": url, "detail": detail}
    return {"type": "image_url", "image_url": image}


#formats the text part of teh message for gpt
def _text_part(text):
    return {"type": "text", "text": text}


#converts each option to text before filling in the blanks
def _fmt(row, template):
    #keep the choices in their original order
    fields = {"question": row["question"]}
    for number in range(1, 5):
        column = f"option{number}"
        fields[column] = str(row[column])
    return template.format(**fields)


def add_examples_helper(content, examples, detail):
    content.append(_text_part("Here are some examples:\n"))

    #each example is an x-ray followed by a solved question
    for example in examples:
        content.append(_image_part(example["image"], detail=detail))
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


def question_block_helper(row, cot, mode):
    if mode == "faithful":
        return _fmt(row, FAITHFUL_BLOCK)

    #coax asks for one letter unless we want the reasoning first
    template = COAX_BLOCK
    if cot:
        template = COAX_COT_BLOCK
    return _fmt(row, template)


#only coax gets a role. adds the reference text first if given
def build_prompt(row, examples=None, cot=False, mode="faithful", detail="high", context=None, chart=None):
    if mode not in ("faithful", "coax"):
        raise ValueError(f"unknown prompt mode: {mode}")

    system = None
    if mode == "coax":
        system = COAX_SYSTEM

    content = []
    if context:
        content.append(_text_part(context.strip() + "\n"))

    #examples first, then the actual x-ray and queston. chart goes last
    if examples:
        add_examples_helper(content, examples, detail)

    content.append(_image_part(row["image"], detail=detail))

    block = question_block_helper(row, cot, mode)
    if chart:
        block = block + "\n\n" + chart + "\n"
    content.append(_text_part(block))
    return system, content
