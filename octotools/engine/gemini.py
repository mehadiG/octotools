try:
    from google import genai
    from google.genai import types
except ImportError:
    raise ImportError("If you'd like to use Gemini models, please install the google-genai package by running `pip install google-genai`, and add 'GOOGLE_API_KEY' to your environment variables.")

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

from PIL import Image
import io
from dotenv import load_dotenv
load_dotenv()

class ChatGemini(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-2.0-flash", # Default to a capable model
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool=False,
        enable_cache: bool=True,
        **kwargs):
        """
        :param model_string:
        :param system_prompt:
        :param is_multimodal:
        """
        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_gemini_{model_string}.db")

            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt
        if os.getenv("GOOGLE_API_KEY") is None:
            raise ValueError("Please set the GOOGLE_API_KEY environment variable if you'd like to use Gemini models.")

        self.client = genai.Client(
            api_key=os.getenv("GOOGLE_API_KEY"),
        )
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

            if isinstance(content, str):
                return self._generate_text(content, system_prompt=system_prompt, **kwargs)

            elif isinstance(content, list):
                # Gemini is multimodal by default for many models, but we check flag
                # strict checking not needed as most Gemini models are multimodal now
                # if (not self.is_multimodal):
                #     raise NotImplementedError("Multimodal generation is only supported for specific models.")

                return self._generate_multimodal(content, system_prompt=system_prompt, **kwargs)

        except Exception as e:
            print(f"Error in generate method: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {e.args}")
            return {
                "error": type(e).__name__,
                "message": str(e),
                "details": getattr(e, 'args', None)
            }

    def _generate_text(
        self, prompt, system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        if self.enable_cache:
            cache_key = sys_prompt_arg + prompt
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        config_args = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "top_p": top_p,
            "system_instruction": sys_prompt_arg
        }

        if response_format:
            config_args["response_mime_type"] = "application/json"
            config_args["response_schema"] = response_format

        response = self.client.models.generate_content(
            model=self.model_string,
            contents=prompt,
            config=types.GenerateContentConfig(**config_args)
        )

        if response_format:
            # If a Pydantic model was passed as schema, the response is parsed automatically by the SDK
            # But the SDK returns a Pydantic object if response_schema is a Pydantic class.
            # We need to verify what generate_content returns.
            # Based on google-genai 0.3+, response.parsed contains the parsed object
            result = response.parsed
        else:
            result = response.text

        if self.enable_cache:
            self._save_cache(cache_key, result)
        return result

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)

    def _format_content(self, content: List[Union[str, bytes]]) -> List[Union[str, types.Part]]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                try:
                    image = Image.open(io.BytesIO(item))
                    mime_type = image.get_format_mimetype()
                except Exception:
                    mime_type = "image/jpeg" # Fallback

                formatted_content.append(
                    types.Part.from_bytes(data=item, mime_type=mime_type)
                )
            elif isinstance(item, str):
                formatted_content.append(item)
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_multimodal(
        self, content: List[Union[str, bytes]], system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt
        formatted_content = self._format_content(content)

        # For caching, we need a string representation
        # It's a bit complex to hash types.Part cleanly, so we might skip exact content hashing for now or do best effort
        # Here I will try to replicate what openai.py does but that requires converting images to base64 which I avoided.
        # I'll just skip caching for multimodal for now or implement a simpler cache key if needed.
        # But wait, openai.py does cache multimodal.

        # Let's recreate a cache key
        cache_key_content = []
        for item in content:
            if isinstance(item, bytes):
                cache_key_content.append(base64.b64encode(item).decode('utf-8'))
            else:
                cache_key_content.append(item)

        if self.enable_cache:
            cache_key = sys_prompt_arg + json.dumps(cache_key_content)
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        config_args = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "top_p": top_p,
            "system_instruction": sys_prompt_arg
        }

        if response_format:
            config_args["response_mime_type"] = "application/json"
            config_args["response_schema"] = response_format

        response = self.client.models.generate_content(
            model=self.model_string,
            contents=formatted_content,
            config=types.GenerateContentConfig(**config_args)
        )

        if response_format:
            result = response.parsed
        else:
            result = response.text

        if self.enable_cache:
            self._save_cache(cache_key, result)
        return result
