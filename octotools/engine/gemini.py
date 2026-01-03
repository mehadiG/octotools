import os
import json
import platformdirs
from typing import List, Union, Optional, Type
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from tenacity import retry, stop_after_attempt, wait_random_exponential
from pydantic import BaseModel
from dotenv import load_dotenv

from .base import EngineLM, CachedEngine

load_dotenv()

class ChatGemini(EngineLM, CachedEngine):
    def __init__(
        self,
        model_string="gemini-1.5-flash",
        system_prompt=None,
        is_multimodal: bool = False,
        enable_cache: bool = True,
        **kwargs
    ):
        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_gemini_{model_string}.db")
            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            # We don't raise here immediately to allow instantiation,
            # but generate will fail if key is missing and needed.
            # However, OpenAI implementation raises ValueError in init.
            pass

        if self.api_key:
            genai.configure(api_key=self.api_key)

        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        # Configure safety settings to be less restrictive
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

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, response_format: Optional[Type[BaseModel]] = None, **kwargs):
        if not self.api_key:
             raise ValueError("Please set the GOOGLE_API_KEY environment variable if you'd like to use Gemini models.")

        try:
             # Print retry attempt information
            if hasattr(self.generate.retry, 'statistics'):
                attempt_number = self.generate.retry.statistics.get('attempt_number', 0) + 1
                if attempt_number > 1:
                    print(f"Attempt {attempt_number} of 5")

            sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

            # Prepare content for caching key
            if isinstance(content, str):
                cache_content = content
            else:
                # Simplify list content for cache key
                cache_content = json.dumps([str(c) if not isinstance(c, bytes) else "bytes" for c in content])

            cache_key = (sys_prompt_arg or "") + cache_content + str(response_format)

            if self.enable_cache:
                cache_or_none = self._check_cache(cache_key)
                if cache_or_none is not None:
                    return cache_or_none

            # Prepare configuration
            generation_config = {
                "temperature": kwargs.get("temperature", 0),
                "max_output_tokens": kwargs.get("max_tokens", 4000),
                "top_p": kwargs.get("top_p", 0.99),
            }

            if response_format:
                 generation_config["response_mime_type"] = "application/json"
                 generation_config["response_schema"] = response_format

            model = genai.GenerativeModel(
                model_name=self.model_string,
                system_instruction=sys_prompt_arg
            )

            # Format content for Gemini
            formatted_content = []
            if isinstance(content, str):
                formatted_content = [content]
            elif isinstance(content, list):
                if not self.is_multimodal:
                     # Check if there are any bytes/images
                     if any(isinstance(x, bytes) for x in content):
                         raise NotImplementedError("Multimodal generation is only supported when is_multimodal=True.")

                for item in content:
                    if isinstance(item, str):
                        formatted_content.append(item)
                    elif isinstance(item, bytes):
                        formatted_content.append({
                            "mime_type": "image/jpeg",
                            "data": item
                        })
                    else:
                         raise ValueError(f"Unsupported input type: {type(item)}")

            response = model.generate_content(
                formatted_content,
                generation_config=generation_config,
                safety_settings=self.safety_settings
            )

            if response_format:
                try:
                    # Parse JSON response to Pydantic model
                    json_response = json.loads(response.text)
                    result = response_format(**json_response)
                except Exception as e:
                    print(f"Error parsing structured response: {e}. Raw response: {response.text}")
                    raise e
            else:
                result = response.text

            if self.enable_cache:
                self._save_cache(cache_key, result)

            return result

        except Exception as e:
            print(f"Error in generate method: {str(e)}")
            return {
                "error": type(e).__name__,
                "message": str(e)
            }

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
