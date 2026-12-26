import re

from loguru import logger as eval_logger

from lmms_eval.llm_judge import Request

EVALUATION_PROMPT_TEMPLATE_SIMPLE_V1 = """Text Caption: {caption}
From 0 to 100, how much do you rate for this Text Caption in terms of the correct and comprehensive description of the image?
Do not dominant the rating by a single attribute such as recognition correctness, but a overall rating on the object/scene appearance, position, pose, action, shape, etc., and contents in the background. 
Do not consider the appropriateness or sensitive descriptors, such as "middle-aged western man", judge based on if it has correct specifications of the object and scenes in image.
Provide a few lines for explanation and the rate number at last after "Final Score:"."""

_FINAL_SCORE = re.compile(r"final score(?:\s*\([^)]*\))?\W*(\d+)", re.IGNORECASE)


def score_image_description(server, config, doc, caption):
    """Rate a description from 0 to 100. These datasets have no reference answer, so the judge looks at the image."""
    prompt = EVALUATION_PROMPT_TEMPLATE_SIMPLE_V1.format(caption=caption)
    try:
        response = server.evaluate(Request(messages=[{"role": "user", "content": prompt}], images=[doc["image"]], config=config))
    except Exception as e:
        eval_logger.error(f"Error getting judge response for question {doc['question_id']}: {e}")
        return 0

    scores = _FINAL_SCORE.findall(response.content or "")
    if not scores:
        eval_logger.error(f"No final score in the judge response for question {doc['question_id']}: {response.content!r}")
        return 0
    return min(int(scores[-1]), 100)


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        return doc["question"]
    question = doc["question"]
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    return f"{pre_prompt}{question}{post_prompt}"
