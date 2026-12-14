"""Adapters for the official single-needle MMNeedle evaluation."""

from collections.abc import Iterable
from typing import Any

from PIL import Image


def mmneedle_doc_to_text(doc: dict[str, Any]) -> str:
    """Render the reference instruction and the single target caption."""
    # https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/needle.py#L278-L282
    length = doc["sequence_length"]
    rows, cols = doc["grid_rows"], doc["grid_cols"]
    images = "images" if length > 1 else "image"
    subimages = "subimages" if rows > 1 else "subimage"
    (caption,) = doc["needle_captions"]
    return (
        f"Given {length} {images} indexed from 1 to {length}, each divided into {rows}*{cols} {subimages}, "
        "identify the subimage that best matches the provided caption. Respond with 'index, row, column' and nothing else. "
        "For example, '1, 2, 3' indicates the subimage in the first image, second row, and third column. "
        f"If no match is found, respond only with '-1'.\nCaption: {caption}"
    )


def mmneedle_doc_to_visual(doc: dict[str, Any]) -> list[Image.Image]:
    """Load each stitched image in the order stored in the annotation."""
    images = []
    for path in doc["haystack_images"]:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def mmneedle_doc_to_messages(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the single user turn with the haystack before the caption."""
    # https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/needle.py#L86-L99
    content = [{"type": "image", "url": image} for image in mmneedle_doc_to_visual(doc)]
    content.append({"type": "text", "text": mmneedle_doc_to_text(doc)})
    return [{"role": "user", "content": content}]


def mmneedle_doc_to_target(doc: dict[str, Any]) -> str:
    """Convert a zero-based needle location to its expected response."""
    # https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/needle.py#L299-L301
    (location,) = doc["needle_locations"]
    if location["image_index"] == -1:
        return "-1"
    return ", ".join(str(location[key] + 1) for key in ("image_index", "row", "col"))


class MMNeedleResponseFilter:
    """Keep the first generation, distinguishing an absent response from an empty string."""

    def apply(self, resps: Iterable[list[str | None]], docs: Iterable[dict[str, Any]] | None) -> Iterable[list[str]]:
        """Select one generation per request and omit missing generations."""
        # ConfigurableTask strips each selected string. An empty list skips a missing generation
        # without conflating it with [""], which the reference evaluator includes.
        for responses in resps:
            yield [responses[0]] if responses and responses[0] is not None else []


def mmneedle_process_results(doc: dict[str, Any], results: list[str | None]) -> dict[str, float]:
    """Return scores on the reference percentage scale for the sample's polarity."""
    # https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack/blob/8ae086cbfe54421da220e54077f4254e1069c56b/evaluate.py#L33-L99
    if not results or results[0] is None:
        return {}
    prediction = results[0].replace("\n", "").strip().strip(".").strip()
    target = mmneedle_doc_to_target(doc)
    if target == "-1":
        return {"negative_existence": 100.0 * (prediction == "-1")}

    # The reference compares the first comma-space-delimited field even for incomplete answers.
    # Only the three positive metrics receive these samples, so each mean has its own denominator.
    return {
        "positive_existence": 100.0 * (prediction != "-1"),
        "positive_index": 100.0 * (prediction.split(", ", 1)[0] == target.split(", ", 1)[0]),
        "positive_exact": 100.0 * (prediction == target),
    }
