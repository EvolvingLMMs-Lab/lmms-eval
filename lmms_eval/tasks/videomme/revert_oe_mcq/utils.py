# VideoMME Revert OE MCQ Setting Utils
# Convert MCQ to open-ended question (remove options)

import re


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Build open-ended question text (without options)."""
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "\nPlease answer the question with a short answer.")

    question = doc["question"]
    full_prompt = f"{pre_prompt}{question}{post_prompt}"
    return full_prompt


def doc_to_target(doc):
    """Get the content of the correct answer as target."""
    answer = doc["answer"]
    options = doc["options"]

    # Get answer index (A=0, B=1, etc.)
    answer_idx = ord(answer.upper()) - ord("A")

    if 0 <= answer_idx < len(options):
        opt = options[answer_idx]
        # Extract content after "X. "
        if ". " in opt:
            return opt.split(". ", 1)[1].strip()
        return opt.strip()

    return answer


def _normalize_text(text):
    """Normalize text for comparison."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _contains_words(text, phrase):
    """Whether `phrase` occurs in `text` as whole words (so "3" is not found in "13")."""
    return bool(phrase) and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def _option_text(option):
    return option.split(". ", 1)[1].strip() if ". " in option else option.strip()


def _is_correct(pred_normalized, target_normalized, other_options):
    if not pred_normalized or not target_normalized:
        return False
    if _contains_words(pred_normalized, target_normalized):
        # A reply that also names another option, one that is not part of the answer, hedges between options.
        return not any(_contains_words(pred_normalized, option) and not _contains_words(target_normalized, option) for option in other_options)
    if _contains_words(target_normalized, pred_normalized):
        # A shortened answer counts only when it has a word of 3+ characters or a number and is found in no other option,
        # so it points to the answer alone. An empty reply or "a" is part of nearly every answer.
        return any(len(word) > 2 or word.isdigit() for word in pred_normalized.split()) and not any(_contains_words(option, pred_normalized) for option in other_options)
    return False


def process_results(doc, results):
    """Process results for open-ended format."""
    if not results:
        return {"acc_score": 0.0}

    target = doc_to_target(doc)
    target_normalized = _normalize_text(target)
    answer_idx = ord(doc["answer"].upper()) - ord("A")
    other_options = [_normalize_text(_option_text(option)) for i, option in enumerate(doc["options"]) if i != answer_idx]
    other_options = [option for option in other_options if option and option != target_normalized]

    acc_score = 0.0
    for pred in results:
        if _is_correct(_normalize_text(pred), target_normalized, other_options):
            acc_score += 1.0

    return {"acc_score": acc_score / len(results)}
