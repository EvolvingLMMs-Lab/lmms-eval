"""Return if two ASCII art images depict the same thing."""

from numbers import Number

import requests
from metrics.scoring.common.conversions import ascii_text_to_image
from metrics.scoring.vlm_as_judge import OpenAIVLMJudger

from lmms_eval.api.chat_response import require_chat_message_text


class AsciiArtVLMJudger(OpenAIVLMJudger):
    """A GPT-4o judge for assessing if two ASCII art images depict the same thing."""

    def __init__(self, metric_config, model="gpt-4o-2024-11-20"):
        self.eval_prompt = 'Determine if the following two ASCII art images depict the same object. Your answer should be either "yes" or "no", but without the quotation marks.'
        super().__init__(
            metric_config,
            model,
        )

    def encode_image(self, image):
        """Encode an image into base64 and return its mime type."""
        mime_type = "image/jpeg"
        image_format = "JPEG"

        if image.mode == "RGBA":
            image = self._rgba_to_rgb(image)

        if self.resize and max(image.size) > self.max_side:
            image = self._resize_image(image)
            encoded_image = self._encode_image(image, image_format)
        else:
            encoded_image = self._encode_image(image, image_format)

        return encoded_image, mime_type

    def create_image_content(self, image):
        base64_image, mime_type = self.encode_image(image)
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{base64_image}"},
        }

    def prepare_eval_prompt(self, images):
        """Prepare the evaluation prompt."""
        content = []
        for image_path in images:
            content.append(self.create_image_content(image_path))

        content.append({"type": "text", "text": self.eval_prompt})
        return content

    def query(self, images):
        """Query GPT4o to determine if the ASCII images show the same thing."""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        context = self.prepare_eval_prompt(images)

        query_payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": context}],
            "temperature": 0.0,
        }

        response_data = None
        while response_data is None:
            try:
                response = requests.post(
                    self.url,
                    headers=headers,
                    json=query_payload,
                )
                response_ = response.json()
            except (requests.exceptions.JSONDecodeError, requests.exceptions.ConnectionError) as e:
                print(f"Error in requests: {e}")
                print("Retry...")
                continue

            if "error" in response_:
                error_info = response_["error"]
                print(f"Got error with type: {error_info['type']}. Message: {error_info['message']}")
                print("Retry...")
            else:
                response_data = response_
                break

        usage = response_data.get("usage")
        total_tokens = usage.get("total_tokens", "N/A") if isinstance(usage, dict) else "N/A"

        message_content = ""
        choices = response_data.get("choices") if response_data else None
        if choices and isinstance(choices[0], dict) and "message" in choices[0]:
            message_content = require_chat_message_text({"choices": choices})
            print(f"gpt-4o judge results: {message_content}; tokens:{total_tokens}")
        else:
            print("gpt-4o judge query failed...")

        return message_content


class AsciiArtVLMJudgeScore:
    """Compute the cosine similarity between two pieces of ASCII art."""

    def __init__(self, metric_config):
        self.model = AsciiArtVLMJudger(metric_config)

    def match(self, response, correct_answer) -> Number:
        """Compute the cosine similarity between two pieces of ASCII art."""
        if not isinstance(response, str) or not isinstance(correct_answer, str):
            return 0
        if not response:
            return 0
        response_image = ascii_text_to_image(response, 224, 224)
        correct_answer_image = ascii_text_to_image(correct_answer, 224, 224)

        eval_results = self.model.query([response_image, correct_answer_image])
        return 1 if "yes" in eval_results.lower() else 0
