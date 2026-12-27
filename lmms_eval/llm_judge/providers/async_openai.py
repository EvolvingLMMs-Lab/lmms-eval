import asyncio
import os
from typing import Any, Dict, List, Optional, Union

import aiohttp
from loguru import logger as eval_logger
from PIL import Image

from lmms_eval.api.chat_response import require_chat_message_text
from lmms_eval.models.model_utils.usage_metrics import log_usage, split_completion_tokens

from ..base import AsyncServerInterface
from ..openai_endpoint import resolve_openai_api_base
from ..protocol import Request, Response, ServerConfig
from .openai import OpenAIProvider, build_sampling_kwargs


class AsyncOpenAIProvider(AsyncServerInterface):
    """Async OpenAI API implementation of the Judge interface"""

    def __init__(self, config: Optional[ServerConfig] = None):
        super().__init__(config)
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = resolve_openai_api_base()
        self.api_url = base_url.rstrip("/") + "/chat/completions"

        # Try to use async OpenAI client if available
        self.use_async_client = False
        try:
            from openai import AsyncOpenAI

            self.async_client = AsyncOpenAI(api_key=self.api_key, base_url=base_url)
            self.use_async_client = True
        except ImportError:
            eval_logger.warning("AsyncOpenAI client not available, using aiohttp")

    def is_available(self) -> bool:
        return bool(self.api_key)

    def _extra_body(self, config: ServerConfig) -> Dict[str, Any]:
        """Provider-specific request fields; subclasses for OpenAI-compatible APIs override this."""
        return {}

    async def evaluate_async(self, request: Request) -> Response:
        """Evaluate using OpenAI API asynchronously"""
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
            if self.use_async_client:
                payload["extra_body"] = extra_body
            else:
                payload.update(extra_body)

        # Make API call with retries
        async with self.semaphore:
            for attempt in range(config.num_retries):
                try:
                    if self.use_async_client:
                        response = await self.async_client.chat.completions.create(**payload)
                        content = require_chat_message_text(response)
                        model_used = response.model
                        usage = response.usage.model_dump() if hasattr(response.usage, "model_dump") else None
                        raw_response = response
                    else:
                        response = await self._make_async_request(payload, config.timeout)
                        content = require_chat_message_text(response)
                        model_used = response["model"]
                        usage = response.get("usage")
                        raw_response = response

                    # Log usage for token tracking
                    if self.use_async_client and hasattr(response, "usage") and response.usage:
                        output_tokens, reasoning_tokens = split_completion_tokens(response.usage)
                        log_usage(
                            model_name=model_used or config.model_name,
                            task_name=None,
                            input_tokens=getattr(response.usage, "prompt_tokens", 0) or 0,
                            output_tokens=output_tokens,
                            reasoning_tokens=reasoning_tokens,
                            source="judge",
                        )
                    elif not self.use_async_client and isinstance(usage, dict):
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
                        await asyncio.sleep(config.retry_delay)
                    else:
                        eval_logger.error(f"All {config.num_retries} attempts failed")
                        raise

    async def _make_async_request(self, payload: Dict, timeout: int) -> Dict:
        """Make async HTTP request to OpenAI API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(self.api_url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                response.raise_for_status()
                return await response.json()

    def _add_images_to_messages(self, messages: List[Dict], images: List[Union[str, bytes, Image.Image]]) -> List[Dict]:
        """Add images to messages - reuse from base implementation"""
        return OpenAIProvider._add_images_to_messages(self, messages, images)

    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64 - reuse from base implementation"""
        return OpenAIProvider._encode_image(self, image_path)
