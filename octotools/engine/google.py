# Reference: octotools/engine/openai.py

import os
import io
import hashlib
import platformdirs
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from typing import List, Union
from PIL import Image
from pydantic import BaseModel
from dotenv import load_dotenv

from .base import EngineLM, CachedEngine

load_dotenv()

class ChatGoogleAI(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-1.5-flash",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        enable_cache: bool = True,
        **kwargs
    ):
        """
        :param model_string:
        :param system_prompt:
        :param is_multimodal:
        """
        try:
            import google.generativeai as genai
            self.genai = genai
        except ImportError:
            raise ImportError("If you'd like to use Google models, please install the google-generativeai package by running `pip install google-generativeai`, and add 'GEMINI_API_KEY' to your environment variables.")

        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_google_{model_string}.db")

            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt
        if os.getenv("GEMINI_API_KEY") is None:
            raise ValueError("Please set the GEMINI_API_KEY environment variable if you'd like to use Google models.")

        self.genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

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
                if (not self.is_multimodal):
                    raise NotImplementedError("Multimodal generation is only supported for multimodal models.")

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

    def _prepare_model(self, system_prompt=None, response_format=None, temperature=0, top_p=0.99, max_tokens=4000):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        generation_config = {
            "temperature": temperature,
            "top_p": top_p,
            "max_output_tokens": max_tokens,
        }

        if response_format:
            generation_config["response_mime_type"] = "application/json"
            # If response_format is a Pydantic model, pass it as schema
            if isinstance(response_format, type) and issubclass(response_format, BaseModel):
                generation_config["response_schema"] = response_format
            else:
                generation_config["response_schema"] = response_format

        model = self.genai.GenerativeModel(
            model_name=self.model_string,
            system_instruction=sys_prompt_arg
        )
        return model, generation_config

    def _generate_text(
        self, prompt, system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        if self.enable_cache:
            cache_key = sys_prompt_arg + prompt
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        model, generation_config = self._prepare_model(sys_prompt_arg, response_format, temperature, top_p, max_tokens)

        response = model.generate_content(prompt, generation_config=generation_config)

        if response_format and isinstance(response_format, type) and issubclass(response_format, BaseModel):
            try:
                final_response = response_format.model_validate_json(response.text)
            except Exception as e:
                print(f"Failed to parse structured response: {e}")
                final_response = response.text
        else:
            final_response = response.text

        if self.enable_cache:
            self._save_cache(cache_key, final_response)
        return final_response

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)

    def _generate_multimodal(
        self, content: List[Union[str, bytes]], system_prompt=None, temperature=0, max_tokens=4000, top_p=0.99, response_format=None
    ):
        sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

        gemini_content = []
        cache_content_str = ""

        for item in content:
            if isinstance(item, str):
                gemini_content.append(item)
                cache_content_str += item
            elif isinstance(item, bytes):
                try:
                    image = Image.open(io.BytesIO(item))
                    gemini_content.append(image)
                    img_hash = hashlib.sha256(item).hexdigest()
                    cache_content_str += f"<IMAGE_HASH:{img_hash}>"
                except Exception as e:
                    print(f"Error processing image bytes: {e}")
            else:
                 raise ValueError(f"Unsupported input type: {type(item)}")

        if self.enable_cache:
            cache_key = sys_prompt_arg + cache_content_str
            cache_or_none = self._check_cache(cache_key)
            if cache_or_none is not None:
                return cache_or_none

        model, generation_config = self._prepare_model(sys_prompt_arg, response_format, temperature, top_p, max_tokens)

        response = model.generate_content(gemini_content, generation_config=generation_config)

        if response_format and isinstance(response_format, type) and issubclass(response_format, BaseModel):
            try:
                final_response = response_format.model_validate_json(response.text)
            except Exception as e:
                print(f"Failed to parse structured response: {e}")
                final_response = response.text
        else:
            final_response = response.text

        if self.enable_cache:
            self._save_cache(cache_key, final_response)
        return final_response
