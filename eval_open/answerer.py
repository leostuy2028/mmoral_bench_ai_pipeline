#asks the original question without adding a role or asking for coordinates
#loads the keys from .env before calling either model
import os
import time
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash"

#smae two lines as the benchmark prompt for every question
INFERENCE_PROMPT = (
    "Question: {q}\n"
    "Please provide a detailed and accurate answer to the question."
)

_client = None
_openai_client = None


#reuses the connection after the first question
def _get_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def _get_openai():
    global _openai_client
    if _openai_client is None:
        import openai
        _openai_client = openai.OpenAI(
            api_key=os.environ["OPENAI_API_KEY"], timeout=90.0, max_retries=5)
    return _openai_client


#sends gpt-4o the prompt and the x-ray as base64
def user_message_helper(image_b64, prompt, image_options):
    #send the question and the picture in one message
    image = {"url": f"data:image/jpeg;base64,{image_b64}"}
    image.update(image_options)
    content = []
    content.append({"type": "text", "text": prompt})
    content.append({"type": "image_url", "image_url": image})
    return {"role": "user", "content": content}


def reply_text_helper(response):
    message = response.choices[0].message
    return (message.content or "").strip()


def answer_question_openai(image_b64, question, model="gpt-4o", retries=3):
    client = _get_openai()
    prompt = INFERENCE_PROMPT.format(q=question)
    for attempt in range(retries):
        try:
            message = user_message_helper(image_b64, prompt, {})
            resp = client.chat.completions.create(
                model=model,
                messages=[message],
                max_tokens=1024,
                temperature=0.0,
            )
            return reply_text_helper(resp)
        except Exception as error:
            wait = 2 ** attempt
            print(f"  [answerer/gpt-4o] error (try {attempt+1}/{retries}): {error} — {wait}s")
            time.sleep(wait)
    return ""


#lets us change the prompt while using the same model
def answer_openai_custom(image_b64, system, user_text, model="gpt-4o",
                         retries=3, max_tokens=1024, detail="high"):
    client = _get_openai()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    message = user_message_helper(image_b64, user_text, {"detail": detail})
    messages.append(message)
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages,
                max_tokens=max_tokens, temperature=0.0)
            return reply_text_helper(resp)
        except Exception as error:
            wait = 2 ** attempt
            print(f"  [answerer/custom] error (try {attempt+1}/{retries}): {error} — {wait}s")
            time.sleep(wait)
    return ""


#temp 0. could run out of tokens thinking beofre it answers
def answer_question(pil_image, question, model=DEFAULT_MODEL, retries=3,
                    thinking_budget=0, max_output_tokens=1024):
    from google.genai import types
    client = _get_client()
    prompt = INFERENCE_PROMPT.format(q=question)
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[prompt, pil_image],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=max_output_tokens,
                    thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
                ),
            )
            return (resp.text or "").strip()
        except Exception as error:
            wait = 2 ** attempt
            print(f"  [answerer] error (try {attempt+1}/{retries}): {error} — {wait}s")
            time.sleep(wait)
    return ""


#prints the prompt, key and actual reply for one box question to check the setup
if __name__ == "__main__":
    import pandas as pd

    def is_coord(answer):
        text = str(answer).strip()
        return (text.startswith("[") or text.startswith("{")) and ("box_2d" in text or "point_2d" in text)

    from dataio.data_loader import decode_image
    df = pd.read_parquet("data/open_ended.parquet")
    row = df[df["answer"].apply(is_coord)].iloc[0]
    img = decode_image(row["image"])
    print("PROMPT SENT:\n" + INFERENCE_PROMPT.format(q=row["question"]))
    print("\nGT:", str(row["answer"])[:100])
    print("\n--- real answer ---")
    print(answer_question(img, row["question"]))
