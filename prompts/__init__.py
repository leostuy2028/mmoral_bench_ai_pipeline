#use the model name to pick the right prompt
from .gemini import build_prompt as gemini_prompt
from .gpt import build_prompt as gpt_prompt
from .claude import build_prompt as claude_prompt
