import os
import json
import base64
import platformdirs
from tenacity import retry, stop_after_attempt, wait_random_exponential
from typing import List, Union, Optional, Any, Dict
from pydantic import BaseModel

from .base import EngineLM, CachedEngine

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

class ChatGemini(EngineLM, CachedEngine):
    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string="gemini-2.0-flash",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        is_multimodal: bool = False,
        enable_cache: bool = True,
        **kwargs
    ):
        if genai is None:
             raise ImportError("If you'd like to use Gemini models, please install the google-genai package by running `pip install google-genai`.")

        if enable_cache:
            root = platformdirs.user_cache_dir("octotools")
            cache_path = os.path.join(root, f"cache_gemini_{model_string}.db")

            self.image_cache_dir = os.path.join(root, "image_cache")
            os.makedirs(self.image_cache_dir, exist_ok=True)

            super().__init__(cache_path=cache_path)

        self.system_prompt = system_prompt
        if os.getenv("GEMINI_API_KEY") is None:
            raise ValueError("Please set the GEMINI_API_KEY environment variable if you'd like to use Gemini models.")

        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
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

            sys_prompt_arg = system_prompt if system_prompt else self.system_prompt

            # Format content
            formatted_content = self._format_content(content)

            temperature = kwargs.get('temperature', 0)
            max_tokens = kwargs.get('max_tokens', 4000)
            top_p = kwargs.get('top_p', 0.95)
            response_format = kwargs.get('response_format')
            tools = kwargs.get('tools')

            # Check cache
            if self.enable_cache:
                cache_key = sys_prompt_arg + str(formatted_content)
                if response_format:
                     cache_key += str(response_format)
                if tools:
                     cache_key += str(tools)

                cache_or_none = self._check_cache(cache_key)
                if cache_or_none is not None:
                    return cache_or_none

            config_params = {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
                "top_p": top_p,
            }

            if response_format:
                 config_params["response_mime_type"] = "application/json"
                 config_params["response_schema"] = response_format

            if tools:
                adapted_tools = self._adapt_tools(tools)
                if adapted_tools:
                    config_params["tools"] = adapted_tools

            config = types.GenerateContentConfig(**config_params)

            if sys_prompt_arg:
                 config.system_instruction = sys_prompt_arg

            response = self.client.models.generate_content(
                model=self.model_string,
                contents=formatted_content,
                config=config
            )

            result = None

            if response_format:
                 result = response.parsed
                 if result is None:
                     # If parsing failed or was refused, we should probably raise an error or try to parse text manually
                     # But if SDK returns None for parsed, it usually means refusal or structure mismatch.
                     if response.text:
                         # Try to rely on text
                         try:
                             # If response_format is a Pydantic model, we can try to parse the text.
                             if isinstance(response_format, type) and issubclass(response_format, BaseModel):
                                 result = response_format.model_validate_json(response.text)
                             else:
                                 result = json.loads(response.text)
                         except Exception:
                             pass

                     if result is None:
                        raise ValueError("Failed to generate structured response matching the schema.")

            # If result is still None, try to get text or function call
            if result is None:
                # Accessing text might fail if it's a function call and no text was generated.
                try:
                    result = response.text
                except Exception:
                    # Check for function calls manually
                    if response.candidates and response.candidates[0].content.parts:
                        for part in response.candidates[0].content.parts:
                            if part.function_call:
                                result = part.function_call
                                break

            if self.enable_cache and result is not None:
                self._save_cache(cache_key, result)

            return result

        except Exception as e:
            print(f"Error in generate method: {str(e)}")
            # Return error dict or raise? ChatOpenAI returns error dict.
            return {
                "error": type(e).__name__,
                "message": str(e)
            }

    def _format_content(self, content: Union[str, List[Union[str, bytes]]]) -> Union[str, List["types.Part"]]:
        if isinstance(content, str):
            return content

        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                formatted_content.append(types.Part.from_bytes(data=item, mime_type="image/jpeg"))
            elif isinstance(item, str):
                formatted_content.append(types.Part.from_text(text=item))
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _adapt_tools(self, tools: List[Any]) -> Optional[List[Any]]:
        if not tools:
            return None

        # Check if tools are already in Gemini format (Tool objects or callables)
        # We need to be careful with types import check
        if types and (isinstance(tools[0], (types.Tool, types.FunctionDeclaration)) or callable(tools[0])):
            return tools

        # Assume OpenAI format: [{"type": "function", "function": {...}}]
        function_declarations = []
        for tool in tools:
            if isinstance(tool, dict) and tool.get("type") == "function" and "function" in tool:
                fn = tool["function"]
                if types:
                    fd = types.FunctionDeclaration(
                        name=fn.get("name"),
                        description=fn.get("description"),
                        parameters=fn.get("parameters")
                    )
                    function_declarations.append(fd)

        if function_declarations and types:
            return [types.Tool(function_declarations=function_declarations)]

        return tools

    def __call__(self, prompt, **kwargs):
        return self.generate(prompt, **kwargs)
