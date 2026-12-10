#gets gemini's api key from .env
import os
import time
from google import genai
from google.genai import types
from dotenv import load_dotenv

from clients.parsing import extract_letter, looks_like_refusal
from clients.errors import APICallFailed

load_dotenv()

#max 8192 tokens. could cut off the letter if it explains too much
MODEL = "gemini-2.0-flash"
DELAY_SECONDS = 0
MAX_OUTPUT_TOKENS = 8192

_client = None


#only connects once. 180000 ms = 3 min
def get_client():
    global _client
    if _client is None:
        key = os.environ["GEMINI_API_KEY"]
        #the timeout is in milliseconds
        options = types.HttpOptions(timeout=180_000)
        _client = genai.Client(api_key=key, http_options=options)
    return _client


#looks for a b c or d, returns none if it cant find one
def extract_answer(text, cot=False):
    return extract_letter(text, cot=cot)


def config_helper(thinking_budget):

    cfg_kwargs = {"temperature": 0.0, "max_output_tokens": MAX_OUTPUT_TOKENS}
    if thinking_budget is not None:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    return types.GenerateContentConfig(**cfg_kwargs)


def call(parts, thinking_budget=None, cot=False, retries=3):
    client = get_client()
    #0 turns thinking off. -1 lets gemini decide
    config = config_helper(thinking_budget)

    #wait twice as long after each failure
    last_err = None
    for attempt in range(retries):
        try:
            response = client.models.generate_content(model=MODEL, contents=parts, config=config)
            raw = response.text or ""
            if DELAY_SECONDS:
                time.sleep(DELAY_SECONDS)
            letter = extract_answer(raw, cot=cot)
            return letter, raw
        except Exception as e:
            last_err = e
            wait = 2 ** attempt
            print(f"  API error (attempt {attempt + 1}/{retries}): {e} — retrying in {wait}s")
            time.sleep(wait)

    raise APICallFailed(f"gemini {MODEL}: {retries} retries exhausted: {last_err}")
