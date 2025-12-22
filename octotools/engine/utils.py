from .openai import ChatOpenAI
from .gemini import ChatGemini

def get_chat_model(model_string: str, is_multimodal: bool = False, **kwargs):
    if "gemini" in model_string.lower():
        return ChatGemini(model_string=model_string, is_multimodal=is_multimodal, **kwargs)
    else:
        return ChatOpenAI(model_string=model_string, is_multimodal=is_multimodal, **kwargs)
