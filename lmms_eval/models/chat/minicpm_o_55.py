"""minicpm_o_55 — MiniCPM-o 5.5 chat-style wrapper.

See ``_chat_base.ChatMixin`` for the shared chat request loop.  Unlike the
MiniCPM-o 4.5 chat wrapper, this preserves the full multi-turn message list:
each ``user`` / ``assistant`` / ``system`` turn keeps its role and its media
and text stay in order, which lets lmms-eval run multi-image interleaved
benchmarks (for example MuirBench/MMAD) and multi-turn conversations.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.api.registry import register_model
from lmms_eval.models.chat._chat_base import ChatMixin
from lmms_eval.models.simple.minicpm_o_55 import MiniCPM_O_55 as MiniCPM_O_55Simple
from lmms_eval.protocol import ChatMessages


@register_model("minicpm_o_55_chat")
class MiniCPM_O_55Chat(ChatMixin, MiniCPM_O_55Simple):
    """MiniCPM-o 5.5 that consumes chat-style ``doc_to_messages`` prompts."""

    def _messages_from_chat(self, chat_messages: ChatMessages) -> Tuple[List[Dict], bool, bool]:
        msgs: List[Dict] = []
        has_audio = False
        has_video = False
        for message in chat_messages.messages:
            items: List = []
            for content in message.content:
                if content.type == "text":
                    items.append(self._strip_image_markers(content.text))
                elif content.type in ("image", "audio", "video"):
                    converted, media_audio, media_video = self._convert_media_item(content.url, kind_hint=content.type)
                    items.extend(converted)
                    has_audio = has_audio or media_audio
                    has_video = has_video or media_video
            if not items:
                payload = ""
            elif all(isinstance(item, str) for item in items):
                payload = "\n".join(items)
            else:
                payload = items
            msgs.append({"role": message.role, "content": payload})
        if not msgs:
            raise ValueError("MiniCPM_O_55Chat received an empty conversation")
        return msgs, has_audio, has_video

    def _infer_one(self, chat_messages: ChatMessages, gen_kwargs: dict) -> str:
        msgs, has_audio, has_video = self._messages_from_chat(chat_messages)
        # A chat conversation may carry media only in an earlier turn, so the
        # audio/video flags are tracked across the whole history and drive
        # omni_mode/max_slice_nums for the current generation.
        response = self._call_chat(msgs, gen_kwargs, has_audio=has_audio, has_video=has_video)
        until = self._until_from_gen_kwargs(gen_kwargs, self.eot_token_id, self.tokenizer)
        return self._truncate_until(response, until)

    def generate_until_multi_round(self, requests) -> List[List[str]]:
        """Multi-round generation for chat-layout ``doc_to_messages`` requests.

        Chat models receive 6-tuple requests
        ``(ctx, doc_to_messages, gen_kwargs, doc_id, task, split)``.  The task's
        message callback is invoked with ``round_idx/previous_output`` and
        returns ``(messages, terminal, updated_outputs, info)`` (as produced by
        ``ConfigurableMessagesTask._auto_doc_to_messages``).
        """

        from lmms_eval.protocol import ChatMessages

        results: List[List[str]] = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        failed = 0
        for request in requests:
            if len(request.args) != 6:
                raise ValueError(f"MiniCPM_O_55Chat generate_until_multi_round expects 6 chat request arguments, got {len(request.args)}")
            context, doc_to_messages, all_gen_kwargs, doc_id, task, split = request.args
            gen_kwargs = dict(all_gen_kwargs)
            raise_on_error = bool(gen_kwargs.get("raise_on_error", False))
            max_rounds = int(gen_kwargs.get("max_rounds", 64))
            until = self._until_from_gen_kwargs(gen_kwargs, self.eot_token_id, self.tokenizer)
            doc = self.task_dict[task][split][doc_id]
            round_outputs: List[str] = []
            previous_round_info = None
            try:
                messages = doc_to_messages(doc)
            except Exception as e:
                if raise_on_error:
                    raise
                failed += 1
                eval_logger.error(f"Error building messages for multi-round request: {e}")
                results.append([])
                pbar.update(1)
                continue
            for round_idx in range(max_rounds):
                if round_idx > 0:
                    try:
                        payload = doc_to_messages(
                            doc,
                            round_idx=round_idx,
                            previous_output=list(round_outputs),
                            previous_round_info=previous_round_info,
                        )
                    except TypeError:
                        payload = doc_to_messages(doc, round_idx=round_idx, previous_output=list(round_outputs))
                    if isinstance(payload, tuple) and len(payload) == 4:
                        messages, terminal, updated_outputs, previous_round_info = payload
                        if updated_outputs is not None:
                            round_outputs = list(updated_outputs)
                        if terminal:
                            break
                        if messages is None:
                            break
                    elif isinstance(payload, list):
                        messages = payload
                    else:
                        break

                try:
                    chat_messages = ChatMessages(messages=messages)
                    answer = self._infer_one(chat_messages, gen_kwargs)
                    answer = self._truncate_until(answer, until)
                except Exception as e:
                    if raise_on_error:
                        raise
                    failed += 1
                    eval_logger.error(f"Error in generating multi-round chat request (round {round_idx}): {e}")
                    answer = ""
                round_outputs.append(answer)

            results.append(round_outputs)
            self.cache_hook.add_partial("generate_until_multi_round", (str(context), gen_kwargs), round_outputs)
            pbar.update(1)
        pbar.close()
        if failed:
            eval_logger.warning(f"MiniCPM_O_55Chat: {failed} multi-round generation failure(s) returned as empty answers; set raise_on_error: true to stop at the first failure.")
        return results

