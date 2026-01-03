# octotools/engine/gemini.py

try:
    import google.generativeai as genai
    from google.generativeai.types import content_types
    from google.protobuf import json_format
except ImportError:
    raise ImportError("If you'd like to use Gemini models, please install the google-generativeai package by running `pip install google-generativeai`.")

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
        model_string="gemini-1.5-flash",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        enable_cache: bool=True,
        **kwargs):
        """
        :param model_string: Model name (e.g., 'gemini-1.5-flash', 'gemini-1.5-pro')
        :param system_prompt: System instruction
        :param enable_cache: Whether to enable caching
        """
        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_gemini_{model_string}.db")
            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if api_key is None:
            raise ValueError("Please set the GEMINI_API_KEY or GOOGLE_API_KEY environment variable if you'd like to use Gemini models.")

        genai.configure(api_key=api_key)

        self.model_string = model_string
        self.enable_cache = enable_cache

        if enable_cache:
            print(f"!! Cache enabled for model: {self.model_string}")
        else:
            print(f"!! Cache disabled for model: {self.model_string}")

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, tools=None, **kwargs):
        try:
            # Print retry attempt information
            attempt_number = self.generate.retry.statistics.get('attempt_number', 0) + 1
            if attempt_number > 1:
                print(f"Attempt {attempt_number} of 5")

            return self._generate_content(content, system_prompt=system_prompt, tools=tools, **kwargs)

        except Exception as e:
            print(f"Error in generate method: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {e.args}")
            return {
                "error": type(e).__name__,
                "message": str(e),
                "details": getattr(e, 'args', None)
            }

    def _format_content(self, content: Union[str, List[Union[str, bytes]]]) -> List[Any]:
        formatted_content = []

        if isinstance(content, str):
            formatted_content.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, bytes):
                    # Guess mime type or default to jpeg?
                    # The input doesn't specify mime type. OpenAI implementation assumes jpeg.
                    formatted_content.append({
                        "mime_type": "image/jpeg",
                        "data": item
                    })
                elif isinstance(item, str):
                    formatted_content.append(item)
                else:
                    raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_content(
        self,
        content: Union[str, List[Union[str, bytes]]],
        system_prompt=None,
        tools=None,
        temperature=0,
        max_tokens=4000,
        top_p=0.99,
        **kwargs
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        # Prepare content for Gemini
        gemini_content = self._format_content(content)

        # Check cache
        if self.enable_cache:
            # Create a cache key that includes tools and system prompt
            # We need to serialize tools if they are present
            tools_str = str(tools) if tools else ""
            cache_key = sys_prompt_arg + str(content) + tools_str
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        # Configure the model
        # Note: In google-generativeai, system_instruction is set on the model
        model = genai.GenerativeModel(
            model_name=self.model_string,
            system_instruction=sys_prompt_arg,
            tools=tools
        )

        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            top_p=top_p,
        )

        response = model.generate_content(
            gemini_content,
            generation_config=generation_config
        )

        # Handle response
        # Gemini response can be text or function call

        result = None

        # Check for function calls
        # A response might contain multiple parts, some text, some function calls.
        # But usually it's one or the other or mixed.
        # We need to decide how to return this.
        # EngineLM seems to expect a string or a structured dict?
        # ChatOpenAI returns string or parsed object.

        try:
            # If there are function calls, we return the first one or a list?
            # Let's inspect the parts.
            parts = response.parts
            function_calls = []
            text_parts = []

            for part in parts:
                if fn := part.function_call:
                    function_calls.append({
                        "name": fn.name,
                        "args": dict(fn.args)
                    })
                if text := part.text:
                    text_parts.append(text)

            if function_calls:
                # If we have function calls, return a structure indicating that.
                # Since the base class doesn't enforce return type, we can return a dict.
                result = {
                    "content": "".join(text_parts),
                    "function_calls": function_calls
                }
            else:
                result = response.text

        except ValueError:
            # Sometimes response.text fails if there are no text parts (e.g. only function call, or safety block)
            # If blocked by safety
            if response.prompt_feedback and response.prompt_feedback.block_reason:
                return f"Blocked: {response.prompt_feedback.block_reason}"

            # Fallback
            result = str(response)

        if self.enable_cache:
            # We can't cache complex objects easily with the current string-based cache in base.py?
            # CachedEngine._save_cache expects response to be pickle-able (it uses diskcache).
            # So returning a dict is fine.
            self._save_cache(cache_key, result)

        return result

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
