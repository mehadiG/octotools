from .openai import ChatOpenAI
from .gemini import ChatGemini

def get_llm_engine(model_string: str, **kwargs):
    if "gemini" in model_string.lower():
        return ChatGemini(model_string=model_string, **kwargs)
    return ChatOpenAI(model_string=model_string, **kwargs)
