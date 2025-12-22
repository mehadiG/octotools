import os
import json
import base64
import typing
import platformdirs
from tenacity import retry, stop_after_attempt, wait_random_exponential
from typing import List, Union, Dict, Any, Optional, Type
import google.generativeai as genai
from PIL import Image
import io
import pydantic

from .base import EngineLM, CachedEngine
from dotenv import load_dotenv

load_dotenv()

class ChatGemini(EngineLM, CachedEngine):
    def __init__(self, model_string="gemini-1.5-flash", system_prompt=None, is_multimodal=False, enable_cache=True, **kwargs):
        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_gemini_{model_string}.db")

            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt
        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.enable_cache = enable_cache

        if os.getenv("GOOGLE_API_KEY") is None:
            raise ValueError("Please set the GOOGLE_API_KEY environment variable if you'd like to use Gemini models.")

        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

        # We don't instantiate the model here if we want to support dynamic system prompts easily,
        # but we can keep a default one.
        self.default_model = genai.GenerativeModel(
            model_name=model_string,
            system_instruction=system_prompt
        )

        if enable_cache:
            print(f"!! Cache enabled for model: {self.model_string}")
        else:
            print(f"!! Cache disabled for model: {self.model_string}")

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(self, content: Union[str, List[Union[str, bytes]]], system_prompt=None, tools=None, response_format=None, **kwargs):
        try:
            # Handle content
            parts = []
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                if not self.is_multimodal:
                     raise NotImplementedError("Multimodal generation requires is_multimodal=True")
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, bytes):
                        # Convert bytes to PIL Image
                        try:
                            image = Image.open(io.BytesIO(item))
                            parts.append(image)
                        except Exception as e:
                            print(f"Error loading image from bytes: {e}")
                            raise e

            # Prepare configuration
            generation_config = genai.types.GenerationConfig(
                temperature=kwargs.get('temperature', 0),
                max_output_tokens=kwargs.get('max_tokens', 4000),
                top_p=kwargs.get('top_p', 0.95),
            )

            if response_format:
                 generation_config.response_mime_type = "application/json"
                 generation_config.response_schema = response_format

            # Check cache
            if self.enable_cache:
                cache_key_parts = []
                for p in parts:
                    if isinstance(p, str):
                        cache_key_parts.append(p)
                    elif isinstance(p, Image.Image):
                        # Convert back to bytes/base64 for hash
                        buffered = io.BytesIO()
                        p.save(buffered, format="JPEG")
                        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                        cache_key_parts.append(img_str)

                # Include tools and response_format in cache key if possible
                tools_key = str(tools) if tools else ""
                fmt_key = str(response_format) if response_format else ""

                cache_key = (system_prompt or self.system_prompt or "") + str(cache_key_parts) + tools_key + fmt_key
                cached_response = self._check_cache(cache_key)
                if cached_response:
                    return cached_response

            # Instantiate model with correct configuration
            # If system_prompt is different, or tools are provided, we create a new model instance
            # or use the default one if it matches.

            current_system_prompt = system_prompt if system_prompt is not None else self.system_prompt

            # Since tools and system_instruction are set at init, we likely need a new instance
            # whenever these differ from default.

            model = genai.GenerativeModel(
                model_name=self.model_string,
                system_instruction=current_system_prompt,
                tools=tools
            )

            response = model.generate_content(
                parts,
                generation_config=generation_config
            )

            final_response = None

            # Check for function calls
            if hasattr(response, 'parts'):
                 for part in response.parts:
                    if fn := part.function_call:
                        # Return function call info
                        args = dict(fn.args)
                        # We return a dict that resembles what might be expected,
                        # but typically generate returns the string response.
                        # If tools were used, the caller expects to handle the tool call.
                        # We return the function call as a dictionary.
                        final_response = {
                            "function_call": {
                                "name": fn.name,
                                "arguments": json.dumps(args) # Return arguments as JSON string
                            }
                        }
                        break

            if final_response is None:
                try:
                    final_response = response.text
                except ValueError:
                    # Could happen if the response was blocked by safety filters
                    print(f"Gemini response was blocked or empty. Feedback: {response.prompt_feedback}")
                    return {"error": "blocked", "details": str(response.prompt_feedback)}

            if self.enable_cache and final_response:
                # If it's a dict (function call), we might not want to cache it the same way,
                # or we rely on pickle in CachedEngine.
                self._save_cache(cache_key, final_response)

            # If response_format is provided and final_response is a string (JSON), parse it.
            if response_format and isinstance(final_response, str):
                try:
                    # Clean up JSON string if necessary (sometimes markdown blocks are included)
                    json_str = final_response.strip()
                    if json_str.startswith("```json"):
                        json_str = json_str[7:]
                    if json_str.startswith("```"):
                        json_str = json_str[3:]
                    if json_str.endswith("```"):
                        json_str = json_str[:-3]

                    parsed_response = response_format.model_validate_json(json_str.strip())
                    return parsed_response
                except Exception as e:
                    print(f"Error parsing structured response: {e}")
                    # Return raw string if parsing fails, or re-raise?
                    # Caller expects Pydantic object.
                    raise e

            return final_response

        except Exception as e:
            print(f"Error in Gemini generate: {e}")
            # print(f"Error type: {type(e).__name__}")
            # print(f"Error details: {e.args}")
            return {
                "error": type(e).__name__,
                "message": str(e),
                "details": getattr(e, 'args', None)
            }

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
