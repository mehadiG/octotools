from octotools.engine.openai import ChatOpenAI
from octotools.engine.gemini import ChatGemini

def get_chat_model(model_string: str, **kwargs):
    """
    Factory function to get the appropriate chat model based on the model string.
    """
    if "gemini" in model_string.lower():
        return ChatGemini(model_string=model_string, **kwargs)
    else:
        return ChatOpenAI(model_string=model_string, **kwargs)
