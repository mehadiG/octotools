from octotools.engine.openai import ChatOpenAI

def get_llm_engine(model_string: str, is_multimodal: bool = False, **kwargs):
    if model_string.startswith("gemini"):
        # Import lazily to avoid ImportError if dependencies are missing
        from octotools.engine.google import ChatGoogleAI
        return ChatGoogleAI(model_string=model_string, is_multimodal=is_multimodal, **kwargs)
    else:
        return ChatOpenAI(model_string=model_string, is_multimodal=is_multimodal, **kwargs)
