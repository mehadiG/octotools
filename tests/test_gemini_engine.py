import unittest
from unittest.mock import MagicMock, patch
import sys
import os

# Ensure we can import octotools
sys.path.append(os.getcwd())

try:
    from octotools.engine.gemini import ChatGemini
    from google.genai import types
except ImportError as e:
    print(f"Import failed: {e}")
    ChatGemini = None

@unittest.skipIf(ChatGemini is None, "google-genai not installed or import failed")
class TestChatGemini(unittest.TestCase):
    def setUp(self):
        self.api_key_patcher = patch.dict(os.environ, {"GOOGLE_API_KEY": "fake_key"})
        self.api_key_patcher.start()

        # Mock genai.Client
        self.client_patcher = patch("octotools.engine.gemini.genai.Client")
        self.mock_client_class = self.client_patcher.start()
        self.mock_client = self.mock_client_class.return_value

    def tearDown(self):
        self.api_key_patcher.stop()
        self.client_patcher.stop()

    def test_init(self):
        engine = ChatGemini(model_string="gemini-test", enable_cache=False)
        self.assertEqual(engine.model_string, "gemini-test")
        self.mock_client_class.assert_called_with(api_key="fake_key")

    def test_generate_text(self):
        engine = ChatGemini(enable_cache=False)

        # Mock response
        mock_response = MagicMock()
        mock_response.text = "Hello, world!"
        # Candidates structure
        mock_candidate = MagicMock()
        mock_part = MagicMock()
        mock_part.function_call = None
        mock_candidate.content.parts = [mock_part]
        mock_response.candidates = [mock_candidate]

        self.mock_client.models.generate_content.return_value = mock_response

        response = engine.generate("Hello")
        self.assertEqual(response, "Hello, world!")

        # Verify call
        self.mock_client.models.generate_content.assert_called()
        call_args = self.mock_client.models.generate_content.call_args
        self.assertEqual(call_args.kwargs['contents'], ["Hello"])

    def test_generate_multimodal(self):
        engine = ChatGemini(enable_cache=False)

        # Mock response
        mock_response = MagicMock()
        mock_response.text = "I see a cat."
        mock_candidate = MagicMock()
        mock_part = MagicMock()
        mock_part.function_call = None
        mock_candidate.content.parts = [mock_part]
        mock_response.candidates = [mock_candidate]

        self.mock_client.models.generate_content.return_value = mock_response

        content = [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}
        ]

        response = engine.generate(content)
        self.assertEqual(response, "I see a cat.")

        # Verify conversion
        call_args = self.mock_client.models.generate_content.call_args
        contents = call_args.kwargs['contents']
        self.assertEqual(len(contents), 2)
        # Check types indirectly
        self.assertTrue(hasattr(contents[0], 'text') or hasattr(contents[0], 'inline_data'))

    def test_generate_with_tools(self):
        engine = ChatGemini(enable_cache=False)

        # Mock response with function call
        mock_response = MagicMock()

        # Mock function call object
        mock_fc = MagicMock()
        mock_fc.name = "get_weather"
        mock_fc.args = {"location": "San Francisco"}

        mock_part = MagicMock()
        mock_part.function_call = mock_fc

        mock_candidate = MagicMock()
        mock_candidate.content.parts = [mock_part]

        mock_response.candidates = [mock_candidate]
        mock_response.text = None

        self.mock_client.models.generate_content.return_value = mock_response

        tools = [{"function_declarations": [{"name": "get_weather"}]}]

        response = engine.generate("What's the weather?", tools=tools)

        self.assertIsInstance(response, list)
        self.assertEqual(response[0], mock_fc)

        # Verify config passed
        call_args = self.mock_client.models.generate_content.call_args
        config = call_args.kwargs['config']
        # google-genai converts dicts to Tool objects, so we check if the conversion happened
        self.assertIsNotNone(config.tools)
        self.assertEqual(len(config.tools), 1)
        # Access the first tool's function declarations
        self.assertEqual(config.tools[0].function_declarations[0].name, "get_weather")

if __name__ == '__main__':
    unittest.main()
