try:
    from google import genai
    from google.genai import types
except ImportError:
    raise ImportError("If you'd like to use Google Gemini models, please install the google-genai package by running `pip install google-genai`, and add 'GOOGLE_API_KEY' to your environment variables.")

import os
import json
import base64
import platformdirs
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from typing import List, Union, Callable, Optional, Type

from .base import EngineLM, CachedEngine

from dotenv import load_dotenv
load_dotenv()
from pydantic import BaseModel

class ChatGemini(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-2.0-flash", # Default to a recent model
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool=True, # Gemini is multimodal by default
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
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, response_format=None, tools: Optional[List[Callable]] = None, **kwargs):
        try:
            # Print retry attempt information
            attempt_number = self.generate.retry.statistics.get('attempt_number', 0) + 1
            if attempt_number > 1:
                print(f"Attempt {attempt_number} of 5")

            if isinstance(content, str):
                return self._generate_content(content, system_prompt=system_prompt, response_format=response_format, tools=tools, **kwargs)

            elif isinstance(content, list):
                if (not self.is_multimodal):
                    raise NotImplementedError("Multimodal generation is disabled.")

                return self._generate_content(content, system_prompt=system_prompt, response_format=response_format, tools=tools, **kwargs)

        except Exception as e:
            print(f"Error in generate method: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {e.args}")
            return {
                "error": type(e).__name__,
                "message": str(e),
                "details": getattr(e, 'args', None)
            }

    def _format_content(self, content: List[Union[str, bytes]]) -> List[Union[str, types.Part]]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                # Gemini SDK can handle bytes via Part object
                formatted_content.append(types.Part.from_bytes(data=item, mime_type="image/jpeg"))
            elif isinstance(item, str):
                formatted_content.append(item)
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_content(
        self,
        content: Union[str, List[Union[str, bytes]]],
        system_prompt=None,
        temperature=0,
        max_tokens=4000,
        top_p=0.99,
        response_format: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Callable]] = None,
        **kwargs
    ):

        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        # Prepare content for caching key
        if isinstance(content, list):
             # Simplified cache key for multimodal for now
             content_key = json.dumps([str(c)[:100] for c in content])
        else:
            content_key = content

        if self.enable_cache and not tools: # Disable cache if tools are used, as tool execution might vary
            cache_key = f"{sys_prompt_arg}{content_key}{response_format}{tools}"
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        # Prepare generation config
        config_args = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "top_p": top_p,
        }

        if system_prompt:
             config_args['system_instruction'] = sys_prompt_arg

        if response_format:
            config_args['response_mime_type'] = "application/json"
            config_args['response_schema'] = response_format

        if tools:
            config_args['tools'] = tools

        config = types.GenerateContentConfig(**config_args)

        # Format content
        if isinstance(content, list):
            formatted_content = self._format_content(content)
        else:
            formatted_content = content

        response = self.client.models.generate_content(
            model=self.model_string,
            contents=formatted_content,
            config=config
        )

        # Process response
        if response_format:
            # If response_format is provided, parse the JSON
            # Gemini SDK with response_schema should return JSON text.
            # However, if we want to return the Pydantic model instance, we need to parse it.
            # Note: response.parsed might be available if using google-genai 0.3+ with `response_schema`?
            # Let's check if response has parsed attribute or similar.
            # Based on docs, it returns text. We parse it into the model.
            try:
                if hasattr(response, 'parsed') and response.parsed:
                     result = response.parsed
                else:
                    # Fallback to text parsing
                    result = response_format.model_validate_json(response.text)
            except Exception as e:
                print(f"Failed to parse response format: {e}")
                result = response.text
        else:
             # If tools were called, we might want to return the function call or the result.
             # The standard generate expects text or structured object.
             # If function call happened, response.function_calls will be present.
             # But usually `generate` in this engine context is for single turn generation or chat.
             # If tools are provided, the user might expect the tool calls.

             if response.function_calls:
                 # If we have function calls, return them?
                 # Or return the response object?
                 # OpenAI engine returns `response.choices[0].message.content` (str) or `parsed` (obj).
                 # If tool calls, OpenAI returns message with tool_calls.

                 # Since this `generate` method is generic, let's return the `response` object if it's complex,
                 # or just text if it's text.
                 # But looking at `ChatOpenAI`, it returns `response.choices[0].message.content` which is text.
                 # If we want to support tools, we might need to return something that contains tool calls.

                 # Let's return the whole response object if tools are involved?
                 # Or better, return a structure similar to what we expect.
                 # For now, let's return the response object if it's not simple text.
                 return response

             result = response.text

        if self.enable_cache and not tools:
            self._save_cache(cache_key, result)

        return result

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
