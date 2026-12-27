import base64
import os
import re
import sys
from io import BytesIO
from typing import Any, Dict, List

from loguru import logger as eval_logger
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

from lmms_eval.api.chat_response import require_chat_message_text

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)


def _image_tag_numbers(sample: dict) -> List[str]:
    """Return the N of every ``<image_N>`` tag in the question and then the options, once each, in order of first appearance.

    32 of the 1019 rows tag some or all of their images only in the options (graphs to choose from), so the question alone misses them.
    """
    options = sample.get("options") or []
    if isinstance(options, dict):
        options = list(options.values())
    elif not isinstance(options, list):
        options = [options]
    text = "\n".join([str(sample.get("question", ""))] + [str(option) for option in options])
    return list(dict.fromkeys(re.findall(r"<image_(\d+)>", text)))


def doc_to_visual(sample: dict) -> list:
    visual_list = []

    if "image" in sample:
        img_val = sample.get("image")
        if img_val:
            if img_val.startswith("data:image"):
                img_val = re.sub(r"^data:image/[^;]+;base64,", "", img_val)
            img = Image.open(BytesIO(base64.b64decode(img_val)))
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            visual_list.append(img)

    for num in _image_tag_numbers(sample):
        img_col = f"image_{num}"
        img_val = sample.get(img_col)
        if img_val:
            if img_val.startswith("data:image"):
                img_val = re.sub(r"^data:image/[^;]+;base64,", "", img_val)
            img = Image.open(BytesIO(base64.b64decode(img_val)))
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            visual_list.append(img)

    return visual_list


def pil_to_base64_url(img: Image.Image) -> str:
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_b64}"


def doc_to_text(sample: Dict[str, Any], lmms_kwargs: Dict[str, Any] = None) -> str:
    pre_prompt = lmms_kwargs.get("pre_prompt", "") if lmms_kwargs else ""
    post_prompt = lmms_kwargs.get("post_prompt", "") if lmms_kwargs else ""
    question = str(sample.get("question", "")).strip()

    options = sample.get("options", [])
    if isinstance(options, dict):
        options = list(options.values())
    elif options is None:  # fill-in-the-blank rows have no options
        options = []
    elif not isinstance(options, list):
        options = [str(options)]

    options_text = ""
    if options:
        letters = ["A", "B", "C", "D"]
        options_text = "\n".join(f"{letters[i]}: {opt}" for i, opt in enumerate(options) if i < len(letters))

    return f"{pre_prompt}\n{question}\n{options_text}\n{post_prompt}".strip()


def doc_to_messages(sample: Dict[str, Any], lmms_eval_specific_kwargs: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    text_content = doc_to_text(sample, lmms_eval_specific_kwargs)
    image_list = doc_to_visual(sample)

    content = [{"type": "text", "text": text_content}]

    for img in image_list:
        content.append({"type": "image", "url": img})

    return [{"role": "user", "content": content}]


def process_results(sample: Dict[str, Any], outputs: List[str], *args, **kwargs) -> Dict[str, Dict[str, Any]]:
    """Return the question, reference answer and reply under the ``mmesci`` metric so that ``mmesci_agg`` judges them."""
    return {
        "mmesci": {
            "sample_id": sample["id"],
            "question": doc_to_text(sample),
            "target": str(sample.get("answer", "")).strip(),
            "prediction": outputs[0].strip() if outputs else "",
        }
    }


def mmesci_agg(results: List[Dict[str, Any]]) -> float:
    """Ask the judge server whether each reply matches its reference answer and return the accuracy in percent.

    A sample the judge cannot grade counts as incorrect, so judge failures lower the score instead of shrinking the denominator.
    """
    if not results:
        return 0.0

    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = os.getenv("PORT", "8001")
    TIMEOUT = float(os.getenv("TIMEOUT", "600"))

    sys_prompt_of_judger = (
        "You are a strict and impartial judge. "
        "Based on the original question, the standard answer, and the AI assistant's response provided by the user, "
        "determine whether the AI assistant's response is correct. "
        "If there is any difference in meaning between the AI's response and the standard answer, reply with 'incorrect'. "
        "If the meanings are the same, reply with 'correct'. "
        "Important: Do not answer the original question, and do not provide reasoning or explanation. Only respond with 'correct' or 'incorrect'."
    )

    api_key = os.environ.get("OPENAI_API_KEY", "sk-local")
    client = OpenAI(api_key=api_key, base_url=f"http://{HOST}:{PORT}/v1")

    correct = 0
    ungraded = 0
    for item in tqdm(results, desc="Judging samples"):
        judge_prompt = f"""## Original Question: {item["question"]}

    ## Standard Answer: {item["target"]}

    ## AI Assistant's Response: {item["prediction"]}

    ## NOTE: Do not answer the original question, and do not provide reasoning or explanation. Only respond with 'correct' or 'incorrect'.

    ## Your respond:
    """

        try:
            messages = []
            if sys_prompt_of_judger:
                messages.append({"role": "system", "content": sys_prompt_of_judger})
            messages.append({"role": "user", "content": judge_prompt})
            resp = client.chat.completions.create(
                model=os.getenv("MODEL_NAME"),
                messages=messages,
                temperature=0.0,
                max_tokens=8,
                timeout=TIMEOUT,
            )
            judge_result = require_chat_message_text(resp).strip().strip(".").lower()
        except Exception as e:
            eval_logger.error(f"MME-SCI judge failed for sample_id={item['sample_id']}: {e}")
            judge_result = "error"

        if judge_result == "correct":
            correct += 1
        elif judge_result != "incorrect":
            ungraded += 1

    if ungraded:
        eval_logger.warning(f"MME-SCI: the judge could not grade {ungraded} of {len(results)} samples; they count as incorrect.")
    return correct / len(results) * 100
