import os
import io
import json
import base64
import platformdirs
from typing import List, Union, Type
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_random_exponential
from pydantic import BaseModel

from .base import EngineLM, CachedEngine

class ChatGoogleAI(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(self, model_string="gemini-1.5-flash", system_prompt=None, is_multimodal=False, enable_cache=True, **kwargs):
        self.model_string = model_string
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_google_{model_string}.db")
            # We need to ensure the directory exists, although diskcache might handle it?
            # openai.py does os.makedirs(self.image_cache_dir, exist_ok=True) but that's for image cache.
            # diskcache handles the db directory.
            super().__init__(cache_path=cache_path)

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Please set the GOOGLE_API_KEY environment variable.")

        genai.configure(api_key=api_key)

    def _get_model(self, system_prompt=None):
        sys_prompt = system_prompt or self.system_prompt
        return genai.GenerativeModel(
            model_name=self.model_string,
            system_instruction=sys_prompt
        )

    def _format_content_for_cache(self, content):
        formatted = []
        for item in content:
            if isinstance(item, bytes):
                 base64_image = base64.b64encode(item).decode('utf-8')
                 formatted.append({"type": "image", "data": base64_image})
            elif isinstance(item, str):
                formatted.append({"type": "text", "text": item})
            else:
                formatted.append({"type": "unknown", "data": str(item)})
        return formatted

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, response_format=None, **kwargs):
        sys_prompt_arg = system_prompt or self.system_prompt

        # Cache Check
        if self.enable_cache:
            if isinstance(content, list):
                formatted_content_for_cache = self._format_content_for_cache(content)
                cache_key = sys_prompt_arg + json.dumps(formatted_content_for_cache)
            else:
                cache_key = sys_prompt_arg + str(content)

            cached = self._check_cache(cache_key)
            if cached is not None:
                return cached

        # Prepare content for Gemini
        gemini_content = []
        if isinstance(content, str):
            gemini_content.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    gemini_content.append(item)
                elif isinstance(item, bytes):
                    try:
                        img = Image.open(io.BytesIO(item))
                        gemini_content.append(img)
                    except Exception as e:
                        print(f"Error processing image bytes: {e}")
                else:
                    # Try to handle other types if possible, or raise
                    raise ValueError(f"Unsupported input type: {type(item)}")

        model = self._get_model(sys_prompt_arg)

        generation_config = genai.GenerationConfig()

        if response_format and issubclass(response_format, BaseModel):
             generation_config.response_mime_type = "application/json"
             generation_config.response_schema = response_format

        safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }

        try:
            response = model.generate_content(
                gemini_content,
                generation_config=generation_config,
                safety_settings=safety_settings
            )

            if response_format:
                try:
                    text = response.text
                    result = response_format.model_validate_json(text)
                except Exception as e:
                     print(f"Error validating JSON response: {e}")
                     # Fallback or re-raise. If parsing fails, we might want to return raw text or retry.
                     # For now, let's raise
                     raise e
            else:
                result = response.text

            if self.enable_cache:
                self._save_cache(cache_key, result)

            return result

        except Exception as e:
            print(f"Error in Gemini generate: {e}")
            raise e

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
