from octotools.engine.openai import ChatOpenAI
from octotools.engine.gemini import ChatGemini

def get_llm_engine(model_string, is_multimodal=False):
    if "gemini" in model_string.lower():
        return ChatGemini(model_string=model_string, is_multimodal=is_multimodal)
    else:
        return ChatOpenAI(model_string=model_string, is_multimodal=is_multimodal)
