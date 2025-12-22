import os
import json
import base64
import io
import platformdirs
from typing import List, Union, Optional
from tenacity import retry, stop_after_attempt, wait_random_exponential
from dotenv import load_dotenv

import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from PIL import Image

from .base import EngineLM, CachedEngine

load_dotenv()

class ChatGoogleAI(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-2.0-flash",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        enable_cache: bool = True,
        **kwargs
    ):
        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_google_{model_string}.db")

            # Use specific image cache dir if needed, mirroring OpenAI implementation
            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

        if not self.api_key:
            raise ValueError("Please set the GEMINI_API_KEY or GOOGLE_API_KEY environment variable.")

        genai.configure(api_key=self.api_key)

        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        self.safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }

        if enable_cache:
            print(f"!! Cache enabled for model: {self.model_string}")
        else:
            print(f"!! Cache disabled for model: {self.model_string}")

    @retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(5))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, **kwargs):
        # Update system prompt if provided
        current_system_prompt = system_prompt if system_prompt else self.system_prompt

        model = genai.GenerativeModel(
            model_name=self.model_string,
            system_instruction=current_system_prompt
        )

        parts = []

        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, bytes):
                    if not self.is_multimodal:
                            raise NotImplementedError("Multimodal generation is disabled for this instance.")
                    try:
                        image = Image.open(io.BytesIO(item))
                        parts.append(image)
                    except Exception as e:
                        print(f"Error processing image bytes: {e}")
                        raise e # Propagate error for retry or crash
                else:
                        print(f"Unsupported content type: {type(item)}")
                        raise ValueError(f"Unsupported content type: {type(item)}")

        response_format = kwargs.get("response_format")
        generation_config_args = {
            "temperature": kwargs.get("temperature", 0.0),
            "max_output_tokens": kwargs.get("max_tokens", 4000),
            "top_p": kwargs.get("top_p", 0.95),
        }

        if response_format:
                if hasattr(response_format, "model_json_schema"):
                    generation_config_args["response_mime_type"] = "application/json"
                    generation_config_args["response_schema"] = response_format
                else:
                    print(f"Warning: response_format provided but not a Pydantic model: {type(response_format)}")

        generation_config = genai.types.GenerationConfig(**generation_config_args)

        if self.enable_cache:
            formatted_content_for_cache = []
            if isinstance(content, list):
                    for item in content:
                        if isinstance(item, bytes):
                                formatted_content_for_cache.append(base64.b64encode(item).decode('utf-8'))
                        else:
                                formatted_content_for_cache.append(item)
            else:
                formatted_content_for_cache = content

            # Check cache
            cache_key = current_system_prompt + json.dumps(formatted_content_for_cache)
            cached_res = self._check_cache(cache_key)
            if cached_res is not None:
                return cached_res

        response = model.generate_content(
            parts,
            generation_config=generation_config,
            safety_settings=self.safety_settings
        )

        # Handle response
        if response_format and hasattr(response_format, "model_validate_json"):
            result_text = response.text
            try:
                result = response_format.model_validate_json(result_text)
                if self.enable_cache:
                    self._save_cache(cache_key, result)
                return result
            except Exception as e:
                print(f"Error parsing JSON to Pydantic model: {e}")
                # Propagate error so retry logic kicks in if needed, or caller handles it.
                # However, if it's a parsing error, retrying might solve it if the model output was malformed.
                raise e
        else:
            result_text = response.text
            if self.enable_cache:
                self._save_cache(cache_key, result_text)
            return result_text

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
