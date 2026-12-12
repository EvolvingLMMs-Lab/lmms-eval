"""MindCube chat input must carry the sample's images.

The MindCube task yaml sets ``doc_to_messages``, so every chat backend builds its request from
``mindcube_doc_to_messages``. That function placed images only at ``<image>`` markers, but no
``input_prompt`` in ``oscarqjh/MindCube_lmmseval`` has one, so chat models got the text alone.
Images without a marker now go before the text, in dataset order; marker prompts keep their layout.
Images are told apart by pixel colour.
"""

from pathlib import Path

from PIL import Image

from lmms_eval.protocol import ChatMessages
from lmms_eval.tasks.mindcube import utils
from lmms_eval.utils import load_yaml_config

COLORS = ["red", "green", "blue", "yellow"]
PIXELS = [(255, 0, 0), (0, 128, 0), (0, 0, 255), (255, 255, 0)]
# Shape of a real tiny/rotation input_prompt (abridged): three views, no <image> marker anywhere.
PROMPT = (
    "[Task]\nYour task is to analyze the spatial arrangement of objects in the scene by examining the provided images, "
    "which show the scene from different viewpoints.\n[Question]\nThese three images (image 1, 2, and 3) show the same scene "
    "from three different viewpoints. Based on these three images: If I am standing at the same spot and facing the same "
    "direction as shown in image 3, then I turn 180 degrees around, what is to my right? A. Door B. Two chairs C. Chair and white board"
)
TASK_DIR = Path(utils.__file__).parent


def _doc(n_images=3, prompt=PROMPT):
    return {
        "id": "rotation_group000_q3_6",
        "input_prompt": prompt,
        "question": prompt,
        "gt_answer": "A",
        "images": [Image.new("RGB", (4, 4), color) for color in COLORS[:n_images]],
    }


def _task_kwargs():
    # A model without its own entry (openai, qwen2_5_vl, ...) gets the yaml dict as is (ConfigurableTask.__init__).
    return load_yaml_config(str(TASK_DIR / "_default_template_yaml"))["lmms_eval_specific_kwargs"]


def _content(doc, kwargs=None):
    (message,) = utils.mindcube_doc_to_messages(doc, kwargs)
    return message["content"]


def _pixels(content):
    return [item["url"].getpixel((0, 0)) for item in content if item["type"] == "image"]


def test_prompt_without_markers_sends_every_image_before_the_text():
    content = _content(_doc(), _task_kwargs())

    assert [item["type"] for item in content] == ["image", "image", "image", "text"]
    assert _pixels(content) == PIXELS[:3]
    assert content[-1]["text"] == PROMPT


def test_openai_payload_has_one_image_url_per_view():
    openai_messages = ChatMessages(messages=utils.mindcube_doc_to_messages(_doc(), _task_kwargs())).to_openai_messages()

    blocks = openai_messages[0]["content"]
    assert [block["type"] for block in blocks] == ["image_url", "image_url", "image_url", "text"]
    assert all(block["image_url"]["url"].startswith("data:image/png;base64,") for block in blocks[:3])


def test_marker_prompt_keeps_images_at_their_markers():
    content = _content(_doc(n_images=2, prompt="First view <image> then second view <image> which is left?"))

    assert [item["type"] for item in content] == ["text", "image", "text", "image", "text"]
    assert _pixels(content) == PIXELS[:2]
    assert content[-1]["text"] == "which is left?"


def test_images_past_the_last_marker_follow_the_text_in_order():
    content = _content(_doc(n_images=3, prompt="Look at <image> and the other views."))

    assert [item["type"] for item in content] == ["text", "image", "text", "image", "image"]
    assert _pixels(content) == PIXELS[:3]


def test_more_markers_than_images_keeps_every_image_and_leaves_no_marker_text():
    content = _content(_doc(n_images=1, prompt="First <image> second <image> which is left?"))

    assert [item["type"] for item in content] == ["text", "image", "text", "text"]
    assert _pixels(content) == PIXELS[:1]
    assert not any("<image>" in item.get("text", "") for item in content)


def test_pre_and_post_prompt_stay_with_the_text_after_the_images():
    content = _content(_doc(n_images=2, prompt="Which is left?"), {"pre_prompt": "Look closely. ", "post_prompt": " Answer with a letter."})

    assert [item["type"] for item in content] == ["image", "image", "text"]
    assert content[-1]["text"] == "Look closely. Which is left? Answer with a letter."


def test_neo_ov_layout_is_unchanged():
    content = _content(_doc(), _task_kwargs()["neo_ov"])

    assert [item.get("text", "IMG") for item in content] == ["Image-1: ", "IMG", "Image-2: ", "IMG", "Image-3: ", "IMG", f"{PROMPT}\nAnswer the question directly."]


def test_task_yamls_wire_the_chat_hook():
    for name in ("mindcube_tiny", "mindcube_tiny_rotation", "mindcube_full_among", "mindcube_full_around"):
        config = load_yaml_config(str(TASK_DIR / f"{name}.yaml"))
        assert config["doc_to_messages"].__name__ == "mindcube_doc_to_messages", name


def test_well_formed_answer_keeps_its_score():
    doc = _doc()
    right = utils.mindcube_process_results(doc, ["<answer>A. Door</answer>"])
    wrong = utils.mindcube_process_results(doc, ["<answer>B. Two chairs</answer>"])

    assert utils.mindcube_aggregate_results([right["overall_accuracy"], wrong["overall_accuracy"]]) == 0.5
    assert utils.mindcube_aggregate_rotation_results([right["rotation_accuracy"]]) == 1.0
