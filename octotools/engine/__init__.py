from .openai import ChatOpenAI
from .google import ChatGoogleAI

def get_llm_engine(model_string, is_multimodal=False, **kwargs):
    if "gpt" in model_string.lower() or "o1" in model_string.lower():
        return ChatOpenAI(model_string=model_string, is_multimodal=is_multimodal, **kwargs)
    elif "gemini" in model_string.lower():
        return ChatGoogleAI(model_string=model_string, is_multimodal=is_multimodal, **kwargs)
    else:
        # Default fallback to OpenAI if not matched, assuming it might be a new OpenAI model or user preference
        return ChatOpenAI(model_string=model_string, is_multimodal=is_multimodal, **kwargs)
