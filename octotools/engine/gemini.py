import os
import json
import base64
import typing
import platformdirs
from tenacity import retry, stop_after_attempt, wait_random_exponential
from typing import List, Union, Optional, Type
import logging

from .base import EngineLM, CachedEngine

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None

try:
    from PIL import Image
    import io
except ImportError:
    Image = None

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel

class ChatGemini(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-3-flash-preview",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        enable_cache: bool = True,
        **kwargs
    ):
        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_gemini_{model_string}.db")

            # Create image cache directory if it doesn't exist
            # Although Gemini handles images differently, keeping structure consistent
            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt

        # We don't raise error immediately if API key is missing to allow import without key
        # but usage will fail.

        if genai is None:
             raise ImportError("Please install google-genai to use Gemini models.")

        if os.getenv("GOOGLE_API_KEY"):
            self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        else:
            print("Warning: GOOGLE_API_KEY not set. Gemini models will not work.")
            self.client = None

        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        if enable_cache:
            print(f"!! Cache enabled for model: {self.model_string}")
        else:
            print(f"!! Cache disabled for model: {self.model_string}")

    def _get_mime_type(self, image_bytes: bytes) -> str:
        if Image is None:
            raise ImportError("PIL is required for mime type detection.")
        try:
            image = Image.open(io.BytesIO(image_bytes))
            return image.get_format_mimetype()
        except Exception as e:
            print(f"Error detecting mime type: {e}")
            return "image/jpeg" # Default fallback

    def _format_content(self, content: List[Union[str, bytes]]) -> List[Union[str, types.Part]]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                mime_type = self._get_mime_type(item)
                formatted_content.append(
                    types.Part.from_bytes(data=item, mime_type=mime_type)
                )
            elif isinstance(item, str):
                formatted_content.append(item)
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, response_format=None, **kwargs):
        if self.client is None:
             raise ValueError("GOOGLE_API_KEY not set.")

        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        # Prepare inputs
        formatted_content = content
        if isinstance(content, list):
            formatted_content = self._format_content(content)

        # Cache check
        if self.enable_cache:
            # We need a string key for cache.
            # For bytes, we might need to hash them or just use a placeholder if too large.
            # Currently borrowing logic from ChatOpenAI where it dumps formatted content.
            # But types.Part is not json serializable directly.
            # Let's simplify and just cache based on text parts and hash of bytes parts for now
            # or just skip caching complex multimodal for now to avoid issues,
            # BUT ChatOpenAI caches it.

            # For simplicity in this implementation, let's construct a cache key.
            cache_key_parts = [sys_prompt_arg]
            if isinstance(content, str):
                cache_key_parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, str):
                        cache_key_parts.append(item)
                    elif isinstance(item, bytes):
                        # Hash the bytes
                        import hashlib
                        cache_key_parts.append(hashlib.md5(item).hexdigest())

            if response_format:
                cache_key_parts.append(str(response_format))

            cache_key = "".join(cache_key_parts)

            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                # If we cached a Pydantic model response, it might be stored as dict/json.
                # We might need to reconstruct it if response_format is provided.
                if response_format and isinstance(cache_or_none, (str, dict)):
                     try:
                         if isinstance(cache_or_none, str):
                             data = json.loads(cache_or_none)
                         else:
                             data = cache_or_none
                         return response_format(**data)
                     except Exception:
                         pass # Failed to reconstruct, proceed to generate
                else:
                    return cache_or_none

        # Configuration
        config = types.GenerateContentConfig(
            system_instruction=sys_prompt_arg,
            temperature=kwargs.get("temperature", 0),
            max_output_tokens=kwargs.get("max_tokens", 4000),
            top_p=kwargs.get("top_p", 0.95),
        )

        if response_format:
            config.response_mime_type = "application/json"
            config.response_schema = response_format

        try:
            response = self.client.models.generate_content(
                model=self.model_string,
                contents=formatted_content,
                config=config
            )

            if response_format:
                 # If response_format was provided, the parsed object is in response.parsed
                 result = response.parsed
            else:
                 result = response.text

            if self.enable_cache:
                # Store as dict/str for caching
                to_cache = result
                if response_format and hasattr(result, "model_dump"):
                    to_cache = result.model_dump()
                self._save_cache(cache_key, to_cache)

            return result

        except Exception as e:
            print(f"Error in Gemini generate: {e}")
            raise e

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
