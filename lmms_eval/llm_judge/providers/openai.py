import os
import time
from typing import Any, Dict, List, Optional, Union

import requests
from loguru import logger as eval_logger
from PIL import Image

from lmms_eval.api.chat_response import require_chat_message_text
from lmms_eval.models.model_utils.media_encoder import encode_image_to_base64
from lmms_eval.models.model_utils.usage_metrics import log_usage, split_completion_tokens

from ..base import ServerInterface
from ..openai_endpoint import resolve_openai_api_base
from ..protocol import Request, Response, ServerConfig


def _is_reasoning_model(model_name: str) -> bool:
    """Reasoning models (gpt-5*, gpt-6*, o1/o3/o4*) require max_completion_tokens and reject an explicit temperature."""
    return model_name.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def build_sampling_kwargs(config: ServerConfig) -> Dict[str, Any]:
    """Token-limit and temperature kwargs for a chat.completions payload.

    Reasoning models use max_completion_tokens and reject a non-default temperature
    (the API returns 400), so temperature is omitted for them.
    """
    if _is_reasoning_model(config.model_name):
        return {"max_completion_tokens": config.max_tokens}
    return {"max_tokens": config.max_tokens, "temperature": config.temperature}


class OpenAIProvider(ServerInterface):
    """OpenAI API implementation of the Judge interface"""

    def __init__(self, config: Optional[ServerConfig] = None):
        super().__init__(config)
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.base_url = resolve_openai_api_base()

        # Initialize OpenAI client
        try:
            from openai import OpenAI

            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            self.use_client = True
        except ImportError:
            eval_logger.warning("OpenAI client not available, falling back to requests")
            self.use_client = False

    def is_available(self) -> bool:
        return bool(self.api_key)

    def _extra_body(self, config: ServerConfig) -> Dict[str, Any]:
        """Provider-specific request fields; subclasses for OpenAI-compatible APIs override this."""
        return {}

    def evaluate(self, request: Request) -> Response:
        """Evaluate using OpenAI API"""
        if not self.is_available():
            raise ValueError("OpenAI API key not configured")

        config = request.config or self.config
        messages = self.prepare_messages(request)

        # Handle images if present
        if request.images:
            messages = self._add_images_to_messages(messages, request.images)

        # Prepare payload
        payload = {
            "model": config.model_name,
            "messages": messages,
            **build_sampling_kwargs(config),
        }

        if config.top_p is not None:
            payload["top_p"] = config.top_p

        if config.response_format == "json":
            payload["response_format"] = {"type": "json_object"}

        extra_body = self._extra_body(config)
        if extra_body:
            # The SDK rejects unknown kwargs, so extra fields travel in extra_body; plain HTTP takes them top-level.
            if self.use_client:
                payload["extra_body"] = extra_body
            else:
                payload.update(extra_body)

        # Make API call with retries
        for attempt in range(config.num_retries):
            try:
                if self.use_client:
                    response = self.client.chat.completions.create(**payload)
                    content = require_chat_message_text(response)
                    model_used = response.model
                    usage = response.usage.model_dump() if hasattr(response.usage, "model_dump") else None
                    raw_response = response
                else:
                    response = self._make_request(payload, config.timeout)
                    content = require_chat_message_text(response)
                    model_used = response["model"]
                    usage = response.get("usage")
                    raw_response = response

                # Log usage for token tracking
                if self.use_client and hasattr(response, "usage") and response.usage:
                    output_tokens, reasoning_tokens = split_completion_tokens(response.usage)
                    log_usage(
                        model_name=model_used or config.model_name,
                        task_name=None,
                        input_tokens=getattr(response.usage, "prompt_tokens", 0) or 0,
                        output_tokens=output_tokens,
                        reasoning_tokens=reasoning_tokens,
                        source="judge",
                    )
                elif not self.use_client and isinstance(usage, dict):
                    output_tokens, reasoning_tokens = split_completion_tokens(usage)
                    log_usage(
                        model_name=model_used or config.model_name,
                        task_name=None,
                        input_tokens=usage.get("prompt_tokens", 0) or 0,
                        output_tokens=output_tokens,
                        reasoning_tokens=reasoning_tokens,
                        source="judge",
                    )

                return Response(content=content.strip(), model_used=model_used, usage=usage, raw_response=raw_response)

            except Exception as e:
                eval_logger.warning(f"Attempt {attempt + 1}/{config.num_retries} failed: {str(e)}")
                if attempt < config.num_retries - 1:
                    time.sleep(config.retry_delay)
                else:
                    eval_logger.error(f"All {config.num_retries} attempts failed")
                    raise

    def _make_request(self, payload: Dict, timeout: int) -> Dict:
        """Make HTTP request to OpenAI API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        url = self.base_url.rstrip("/") + "/chat/completions"
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()

    def _add_images_to_messages(self, messages: List[Dict], images: List[Union[str, bytes, Image.Image]]) -> List[Dict]:
        """Add images to the last user message"""
        # Find the last user message
        for i in range(len(messages) - 1, -1, -1):
            if messages[i]["role"] == "user":
                # Convert content to list format if needed
                if isinstance(messages[i]["content"], str):
                    messages[i]["content"] = [{"type": "text", "text": messages[i]["content"]}]

                # Add images
                for image in images:
                    if isinstance(image, Image.Image):
                        # PIL Image object
                        base64_image = encode_image_to_base64(image, image_format="JPEG", convert_rgb=True, quality=85)
                        messages[i]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})
                    elif isinstance(image, str):
                        # File path
                        base64_image = self._encode_image(image)
                        messages[i]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})
                    elif isinstance(image, bytes):
                        # Already base64 encoded
                        messages[i]["content"].append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image.decode()}"}})
                break

        return messages

    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64"""
        return encode_image_to_base64(
            image_path,
            image_format="JPEG",
            convert_rgb=True,
            quality=85,
            use_path_cache=True,
        )
