from octotools.engine.openai import ChatOpenAI
from octotools.engine.google import ChatGoogleAI

def _get_llm_engine(model_string, is_multimodal=False):
    if model_string.startswith("gemini"):
        return ChatGoogleAI(model_string=model_string, is_multimodal=is_multimodal)
    else:
        return ChatOpenAI(model_string=model_string, is_multimodal=is_multimodal)
