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
from typing import List, Union, Optional, Any, Dict

from .base import EngineLM, CachedEngine
from dotenv import load_dotenv

load_dotenv()

class ChatGemini(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-3-flash-preview",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool=True,
        enable_cache: bool=True,
        **kwargs
    ):
        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            safe_model_string = model_string.replace("/", "_")
            cache_path = os.path.join(root, f"cache_gemini_{safe_model_string}.db")

            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt

        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key is None:
             raise ValueError("Please set the GOOGLE_API_KEY environment variable if you'd like to use Gemini models.")

        self.client = genai.Client(api_key=api_key)
        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        if enable_cache:
            print(f"!! Cache enabled for model: {self.model_string}")
        else:
            print(f"!! Cache disabled for model: {self.model_string}")

    def _format_content(self, content: List[Union[str, bytes, Dict[str, Any]]]) -> List[types.Part]:
        """
        Formats the input content into a list of Gemini types.Part objects.
        Handles text, raw bytes (assumed image), and OpenAI-style dictionaries.
        """
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(types.Part.from_text(text=item))
            elif isinstance(item, bytes):
                # Default to image/jpeg for raw bytes if not specified
                parts.append(types.Part.from_bytes(data=item, mime_type="image/jpeg"))
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(types.Part.from_text(text=item["text"]))
                elif item.get("type") == "image_url":
                    url = item["image_url"]["url"]
                    if url.startswith("data:"):
                        try:
                            header, encoded = url.split(",", 1)
                            mime_type = header.split(":")[1].split(";")[0]
                            data = base64.b64decode(encoded)
                            parts.append(types.Part.from_bytes(data=data, mime_type=mime_type))
                        except Exception as e:
                            print(f"Error parsing data URL: {e}")
                            # Fallback or skip?
                            pass
                    else:
                        # For public URLs, we cannot directly use from_uri unless it's a GCS URI or we enable network access.
                        # google-genai might handle it if we pass the URL as text? No.
                        # We will assume the user has handled download or it's a supported URI.
                        # If it's a GCS URI:
                        if url.startswith("gs://"):
                            parts.append(types.Part.from_uri(file_uri=url, mime_type="image/jpeg")) # Default mime?
                        else:
                            # Attempt to handle as text URI or raise
                             raise NotImplementedError(f"Unsupported image URL format: {url[:30]}... Only data: URLs and gs:// URIs are directly supported.")
                else:
                    # Pass through other dicts if they match internal structure (unlikely)
                    pass
            elif isinstance(item, types.Part):
                 parts.append(item)
        return parts

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(
        self,
        content: Union[str, List[Union[str, bytes, Dict]]],
        system_prompt=None,
        tools: Optional[List[Any]] = None,
        response_schema: Optional[Any] = None,
        response_mime_type: Optional[str] = None,
        **kwargs
    ):
        """
        Generates content using the Gemini model.

        Args:
            content: The prompt content (str or list of parts).
            system_prompt: System instructions.
            tools: List of tools (functions or declarations) for the model to use.
            response_schema: Structured output schema.
            response_mime_type: Mime type for structured output (e.g. "application/json").
        """
        try:
            # Print retry attempt information
            attempt_number = self.generate.retry.statistics.get('attempt_number', 0) + 1
            if attempt_number > 1:
                print(f"Attempt {attempt_number} of 5")

            sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

            # Prepare config
            config_params = {}
            if tools:
                config_params['tools'] = tools
            if response_schema:
                config_params['response_schema'] = response_schema
            if response_mime_type:
                config_params['response_mime_type'] = response_mime_type
            elif response_schema:
                config_params['response_mime_type'] = "application/json"

            # Add any other kwargs to config if they match
            for k in ['temperature', 'top_p', 'top_k', 'max_output_tokens', 'stop_sequences', 'safety_settings']:
                if k in kwargs:
                    config_params[k] = kwargs[k]

            config = types.GenerateContentConfig(**config_params) if config_params else None

            # Prepare contents
            formatted_contents = []
            if isinstance(content, str):
                formatted_contents = [content] # Client accepts string list
            elif isinstance(content, list):
                formatted_contents = self._format_content(content)
            else:
                 raise ValueError(f"Unsupported content type: {type(content)}")

            # Cache check
            if self.enable_cache:
                cache_key_data = {
                    "sys": sys_prompt_arg,
                    "content": str(content), # Simple string conversion
                    "tools": str(tools) if tools else None,
                    "schema": str(response_schema) if response_schema else None
                }
                cache_key = json.dumps(cache_key_data, sort_keys=True)

                cache_or_none = self._check_cache(cache_key)
                if cache_or_none is not None:
                    return cache_or_none

            # Call API
            response = self.client.models.generate_content(
                model=self.model_string,
                contents=formatted_contents,
                config=config
            )

            # Process Response
            result = None
            if not response.candidates:
                 result = "" # or error?
            else:
                candidate = response.candidates[0]
                # Check for function calls
                function_calls = []
                for part in candidate.content.parts:
                    if part.function_call:
                        function_calls.append(part.function_call)

                if function_calls:
                    result = function_calls
                else:
                    result = response.text

            if self.enable_cache:
                self._save_cache(cache_key, result)

            return result

        except Exception as e:
            print(f"Error in Gemini generate: {str(e)}")
            return {
                "error": type(e).__name__,
                "message": str(e)
            }

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
