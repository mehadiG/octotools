from octotools.engine.openai import ChatOpenAI
from octotools.engine.gemini import ChatGemini

def get_engine(model_string: str, **kwargs):
    if model_string and model_string.startswith("gemini"):
        return ChatGemini(model_string=model_string, **kwargs)
    else:
        # Default to OpenAI for others (gpt, o1, etc)
        return ChatOpenAI(model_string=model_string, **kwargs)
