
try:
    from google import genai
    from google.genai import types
    _HAS_GOOGLE_GENAI = True
except ImportError:
    _HAS_GOOGLE_GENAI = False

import os
import json
import base64
import platformdirs
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from typing import List, Union

from .base import EngineLM, CachedEngine

from dotenv import load_dotenv
load_dotenv()

class ChatGemini(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-2.5-flash",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool=False,
        enable_cache: bool=True,
        **kwargs):

        if not _HAS_GOOGLE_GENAI:
            raise ImportError("If you'd like to use Gemini models, please install the google-genai package by running `pip install google-genai`, and add 'GOOGLE_API_KEY' to your environment variables.")

        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_gemini_{model_string}.db")

            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if api_key is None:
            raise ValueError("Please set the GOOGLE_API_KEY or GEMINI_API_KEY environment variable if you'd like to use Gemini models.")

        self.client = genai.Client(api_key=api_key)
        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        if enable_cache:
            print(f"!! Cache enabled for model: {self.model_string}")
        else:
            print(f"!! Cache disabled for model: {self.model_string}")

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, **kwargs):
        try:
            # Print retry attempt information
            attempt_number = self.generate.retry.statistics.get('attempt_number', 0) + 1
            if attempt_number > 1:
                print(f"Attempt {attempt_number} of 5")

            return self._generate_internal(content, system_prompt=system_prompt, **kwargs)

        except Exception as e:
            print(f"Error in generate method: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {e.args}")
            return {
                "error": type(e).__name__,
                "message": str(e),
                "details": getattr(e, 'args', None)
            }

    def _format_content(self, content: Union[str, List[Union[str, bytes]]]) -> Union[str, List[Union[str, "types.Part"]]]:
        if isinstance(content, str):
            return content

        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                formatted_content.append(types.Part.from_bytes(data=item, mime_type="image/jpeg"))
            elif isinstance(item, str):
                formatted_content.append(item)
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_cache_key(self, content, system_prompt):
        if isinstance(content, str):
            return system_prompt + content

        cache_key_content = []
        for item in content:
            if isinstance(item, bytes):
                 cache_key_content.append(base64.b64encode(item).decode('utf-8'))
            else:
                 cache_key_content.append(item)
        return system_prompt + json.dumps(cache_key_content)

    def _generate_internal(
        self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        if self.enable_cache:
            cache_key = self._generate_cache_key(content, sys_prompt_arg)
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        formatted_content = self._format_content(content)

        config_kwargs = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "top_p": top_p,
            "system_instruction": sys_prompt_arg
        }

        if response_format is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_format

        response = self.client.models.generate_content(
            model=self.model_string,
            contents=formatted_content,
            config=types.GenerateContentConfig(**config_kwargs)
        )

        result = None
        if response_format is not None:
             try:
                 result = response.parsed
                 if result is None:
                     text = response.text
                     if text.startswith("```json"):
                         text = text[7:-3]
                     elif text.startswith("```"):
                         text = text[3:-3]

                     result = response_format.model_validate_json(text)
             except Exception:
                 text = response.text
                 if text.startswith("```json"):
                     text = text[7:-3]
                 elif text.startswith("```"):
                     text = text[3:-3]
                 result = response_format.model_validate_json(text)
        else:
            result = response.text

        if self.enable_cache:
            self._save_cache(cache_key, result)

        return result

    # Deprecated/Aliases for compatibility if needed
    def _generate_text(self, *args, **kwargs):
        return self._generate_internal(*args, **kwargs)

    def _generate_multimodal(self, *args, **kwargs):
        return self._generate_internal(*args, **kwargs)
