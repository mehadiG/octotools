# Reference: https://github.com/zou-group/textgrad/blob/main/textgrad/engine/gemini.py

try:
    import google.generativeai as genai
    from google.generativeai.types import HarmCategory, HarmBlockThreshold
except ImportError:
    raise ImportError("If you'd like to use Gemini models, please install the google-generativeai package by running `pip install google-generativeai`, and add 'GOOGLE_API_KEY' to your environment variables.")

import os
import json
import base64
import platformdirs
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from typing import List, Union, Type
import typing

from .base import EngineLM, CachedEngine
from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()

class ChatGemini(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-1.5-flash",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool=False,
        enable_cache: bool=True, # disable cache for now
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

        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        # Configure the model
        self.model = genai.GenerativeModel(
            model_name=self.model_string,
            system_instruction=self.system_prompt
        )

        if enable_cache:
            print(f"!! Cache enabled for model: {self.model_string}")
        else:
            print(f"!! Cache disabled for model: {self.model_string}")

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, **kwargs):
        # Print retry attempt information
        # Note: self.generate.retry.statistics might not be accessible easily inside the method depending on tenacity version
        # but we can try-except specific errors if we want to log them before retrying,
        # however, to let tenacity retry, we must raise the exception.

        return self._generate_content(content, system_prompt=system_prompt, **kwargs)

    def _format_content(self, content: List[Union[str, bytes]]) -> List[Union[str, dict]]:
        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                # Assuming JPEG for simplicity, ideally should detect mime type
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
        self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):
        # Note: system_prompt is passed during initialization for Gemini,
        # but we can try to prepend it if changed, or recreate the model if needed.
        # However, genai.GenerativeModel is stateful regarding system_instruction.
        # For simplicity, we assume the system prompt passed in init is the main one,
        # but if a new one is provided here, we might need to handle it.
        # Since `EngineLM` interface suggests `system_prompt` can be passed to generate,
        # and OpenAI implementation uses it in messages, we should probably respect it.

        # If system_prompt is provided and different from init, we might need to adjust.
        # For now, let's prepend it to the content if it's text, or use it as is.
        # Alternatively, we can instantiate a new model object if system_prompt changes,
        # but that might be inefficient.

        # Actually, let's just stick to the initialized system prompt for now unless we want to rebuild the model.
        # Or better, we can pass it if we were creating a ChatSession, but we are doing single generation.

        # A workaround for changing system prompt per request:
        current_model = self.model
        if system_prompt and system_prompt != self.system_prompt:
             current_model = genai.GenerativeModel(
                model_name=self.model_string,
                system_instruction=system_prompt
            )

        if isinstance(content, str):
             formatted_content = [content]
        else:
             formatted_content = self._format_content(content)

        if self.enable_cache:
            cache_key = (system_prompt or self.system_prompt) + str(content) # simplified cache key
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                # If we cached a structured object (dict), we might get a string back from cache?
                # The cache stores strings. If response_format is used, we need to return the object.
                # OpenAI implementation returns parsed object if response_format is set.
                if response_format:
                     try:
                         # Attempt to parse the cached string back to the pydantic model
                         return response_format.model_validate_json(cache_or_none)
                     except:
                         pass # fallback to regeneration if parsing fails
                else:
                    return cache_or_none

        generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            top_p=top_p,
        )

        if response_format:
            generation_config.response_mime_type = "application/json"
            generation_config.response_schema = response_format

        response = current_model.generate_content(
            formatted_content,
            generation_config=generation_config,
            safety_settings={
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            }
        )

        try:
            response_text = response.text
        except ValueError:
            # If the response was blocked or is empty
            print(f"Response blocked or empty: {response.prompt_feedback}")
            raise ValueError(f"Response blocked or empty: {response.prompt_feedback}")

        if response_format:
            # Parse JSON and validate with Pydantic model
            try:
                # Clean up json block markdown if present (though response_mime_type should handle it)
                clean_text = response_text.replace("```json", "").replace("```", "").strip()
                parsed_response = response_format.model_validate_json(clean_text)

                if self.enable_cache:
                    self._save_cache(cache_key, clean_text)

                return parsed_response
            except Exception as e:
                print(f"Failed to parse structured response: {e}")
                print(f"Response text: {response_text}")
                # Raise exception to trigger retry
                raise ValueError(f"Failed to parse structured response: {e}")
        else:
            if self.enable_cache:
                self._save_cache(cache_key, response_text)
            return response_text

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
