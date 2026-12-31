import os
import re
import string
import sys
import threading
from pathlib import Path
from typing import Any, Dict

import yaml
from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer
from lmms_eval.verifiers import VerificationPipeline
from lmms_eval.verifiers.extractors import StripReasoningExtractor
from lmms_eval.verifiers.openai import OpenAIVerifier

hf_home = os.getenv("HF_HOME", "~/.cache/huggingface")

base_cache_dir = os.path.expanduser(hf_home)


with open(Path(__file__).parent / "mmvu_val.yaml", "r") as f:
    raw_data_val = f.readlines()
    safe_data_val = []
    for i, line in enumerate(raw_data_val):
        # remove function definition since yaml load cannot handle it
        if "!function" not in line:
            safe_data_val.append(line)
cache_name_val = yaml.safe_load("".join(safe_data_val))["dataset_kwargs"]["cache_dir"]
cache_dir_val = os.path.join(base_cache_dir, cache_name_val)

# Lazy pipeline singleton for GPT-based open-ended evaluation
_pipeline = None
_pipeline_lock = threading.Lock()


def _get_pipeline() -> VerificationPipeline:
    """Lazy initialization of verification pipeline for open-ended GPT judge."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:  # double-check
                API_TYPE = os.getenv("API_TYPE", "openai")
                MODEL_VERSION = os.getenv("MODEL_VERSION", "gpt-4o-2024-11-20")
                _pipeline = VerificationPipeline(
                    extractors=[StripReasoningExtractor()],
                    verifier=OpenAIVerifier(
                        model=MODEL_VERSION,
                        api_type=API_TYPE,
                        judge_type="binary",
                        custom_prompt="""You are a strict evaluator assessing answer correctness. You must output 1 for fully correct answers and 0 for any other case.

# Evaluation Rules for Open-Ended Questions
- The model prediction may contain reasoning, focus on extracting the final answer.
- Score 1 if the prediction matches the answer semantically, even if in different format.
- For mathematical notation, treat equivalent forms as correct (e.g., O(n²) = O(n^2), n² = n^2).
- Score 0 for partially correct answers or answers with extra incorrect information.
- Ignore minor differences in formatting, capitalization, or spacing.
- Treat numerical answers as correct if they match within reasonable precision.
- For questions requiring units, both value and unit must be correct.

Return only "1" or "0" with no additional text or formatting.

Question: {question}
Correct Answer: {ground_truth}
Model Prediction: {prediction}""",
                        response_format="binary",
                    ),
                )
    return _pipeline


def mmvu_doc_to_visual_val(doc):
    video_path = doc["video_path"]
    video_path = os.path.join(cache_dir_val, video_path)
    if os.path.exists(video_path):
        video_path = video_path
    else:
        sys.exit(f"video path:{video_path} does not exist, please check")
    return [video_path]


multiple_choice_prompt = """
Question:{question}
A: {a}
B: {b}
C: {c}
D: {d}
E: {e}
Visual Information: processed video
Do not generate any intermediate reasoning process. Answer directly with the option letter from the
given choices.
"""

open_ended_prompt = """
Question:{question}
Visual Information: processed video
Do not generate any intermediate reasoning process. Directly output the final answer.
"""

multiple_choice_prompt_cot = """
Question:{question}
A: {a}
B: {b}
C: {c}
D: {d}
E: {e}
Visual Information: processed video
Answer the given multiple-choice question step by step. Begin by explaining your reasoning process
clearly. Conclude by stating the final answer using the following format: "Therefore, the final answer
is: $LETTER" (without quotes), where $LETTER is one of the options. Think step by step before
answering.
"""

open_ended_prompt_cot = """
Question:{question}
Visual Information: processed video
Answer the given question step by step. Begin by explaining your reasoning process clearly. Conclude
by stating the final answer using the following format: "Therefore, the final answer is: "Answer:
$ANSWER" (without quotes), where $ANSWER is the final answer of the question. Think step by
step before answering.
"""


def mmvu_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question_type = doc["question_type"]
    if question_type == "multiple-choice":
        question = doc["question"]
        choices = doc["choices"]
        full_prompt = multiple_choice_prompt.format(question=question, a=choices["A"], b=choices["B"], c=choices["C"], d=choices["D"], e=choices["E"])
    else:
        question = doc["question"]
        full_prompt = open_ended_prompt.format(question=question)
    return full_prompt


def mmvu_doc_to_text_cot(doc, lmms_eval_specific_kwargs=None):
    question_type = doc["question_type"]
    if question_type == "multiple-choice":
        question = doc["question"]
        choices = doc["choices"]
        full_prompt = multiple_choice_prompt_cot.format(question=question, a=choices["A"], b=choices["B"], c=choices["C"], d=choices["D"], e=choices["E"])
    else:
        question = doc["question"]
        full_prompt = open_ended_prompt_cot.format(question=question)
    return full_prompt


def construct_question_prompt(doc):
    """Construct the question prompt for evaluation"""
    question_type = doc["question_type"]
    if question_type == "multiple-choice":
        choices = doc["choices"]
        return f"""Question: {doc["question"]}
A: {choices["A"]}
B: {choices["B"]}
C: {choices["C"]}
D: {choices["D"]}
E: {choices["E"]}"""
    else:
        return f"Question: {doc['question']}"


def normalize_math_notation(text: str) -> str:
    """Normalize mathematical notation for comparison (e.g., n² -> n^2, n³ -> n^3)"""
    # Convert superscript numbers to caret notation
    superscript_map = {"²": "^2", "³": "^3", "¹": "^1", "⁰": "^0", "⁴": "^4", "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9"}
    normalized = text
    for sup, caret in superscript_map.items():
        normalized = normalized.replace(sup, caret)
    return normalized


_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Words that reject an answer or leave it open.
_UNSETTLED = re.compile(r"\b(?:not|no|nor|never|neither|none|cannot|without|unlike|except|instead|rather|incorrect|wrong|false|or|either|maybe|perhaps|possibly)\b|n['’]t\b")


def _normalize_text(text: str) -> str:
    return " ".join(normalize_math_notation(text.strip().lower()).split())


def _final_statement(prediction: str) -> str:
    """Return the last sentence of the last line, normalized like the answer and without bold or code marks."""
    lines = [line for line in prediction.splitlines() if line.strip()]
    return _normalize_text(re.sub(r"\*\*|__|`", "", re.split(r"(?<=[.!?])\s+", lines[-1].strip())[-1])) if lines else ""


def _same_numbers_and_text(left: str, right: str) -> bool:
    """Return whether two texts differ only in how their numbers are written, as in "2.4 m/s" and "2.40 m/s"."""
    left_numbers, right_numbers = _NUMBER.findall(left), _NUMBER.findall(right)
    return bool(right_numbers) and _NUMBER.sub("#", left) == _NUMBER.sub("#", right) and all(float(a) == float(b) for a, b in zip(left_numbers, right_numbers))


def _extract_choice(doc: Dict[str, Any], prediction: str) -> str:
    """Return the one option a reply states as its answer, or "" if it states none."""
    letter = extract_final_mcq_answer(prediction, list(doc["choices"]))
    if letter:
        return letter
    # A reply may give the option text instead of its letter. Only a reply that is
    # nothing but that text counts, so "It is not mitosis" does not pick mitosis.
    # Strip whitespace again after the punctuation: option text such as "... directions ." or "( x = 1 )" leaves a space there.
    reply = prediction.strip().strip(string.punctuation).strip().lower()
    matches = [key for key, text in doc["choices"].items() if text.strip().strip(string.punctuation).strip().lower() == reply]
    return matches[0] if len(matches) == 1 else ""


def evaluate_with_rule_based(doc: Dict[str, Any], prediction: str) -> bool:
    """Rule-based evaluation - returns True if correct, False otherwise"""
    answer = doc["answer"]
    question_type = doc["question_type"]

    if question_type == "multiple-choice":
        return _extract_choice(doc, str(prediction)) == str(answer).strip().upper()
    else:
        # Rule-based evaluation for open-ended questions
        # Lower case, one space between words, normalized mathematical notation (e.g., n² -> n^2)
        pred_clean = _normalize_text(str(prediction))
        answer_clean = _normalize_text(str(answer))

        # An empty reply is never an answer. Left to the checks below, "" would count as a
        # substring of every reference and "all words match" would hold vacuously.
        if not pred_clean:
            return False

        # Method 1: Exact match (after normalization)
        if pred_clean == answer_clean:
            return True

        # Method 2: Same text up to the way numbers are written ("2.4 m/s" and "2.40 m/s"). All numbers
        # and the text around them, such as the unit, have to agree.
        if _same_numbers_and_text(pred_clean, answer_clean):
            return True

        # The checks below credit a reply that states the answer inside a sentence. They read only the
        # final statement, as the reasoning before it may name other candidates. A statement that rejects
        # something or offers alternatives ("not mitosis", "mitosis or meiosis") is left to the GPT judge.
        statement = _final_statement(str(prediction))

        # Method 3: The answer stands in the statement as whole words
        # This handles cases like: answer="Depth-First Search (DFS)", prediction="The algorithm is depth-first search (DFS)."
        match = re.search(rf"(?<![\w.,/^*+-]){re.escape(answer_clean)}(?![\w/^*]|[.,+-]\w)", statement)
        if match:
            return not _UNSETTLED.search(statement[: match.start()] + " " + statement[match.end() :])

        # A prediction that is only a fragment of the answer ("a", "of", "high" for "High-pass filter") is
        # not accepted here. It falls through to the GPT judge, which decides whether it is equivalent.

        if _UNSETTLED.search(statement):
            return False

        # Method 4: Word-level matching for short answers (2-5 words)
        answer_words = [w.strip(string.punctuation) for w in answer_clean.split() if w.strip(string.punctuation)]
        pred_words = [w.strip(string.punctuation) for w in statement.split() if w.strip(string.punctuation)]

        if 2 <= len(answer_words) <= 5:
            # Check if all answer words appear in the statement (order-independent). Words of 1-2 characters
            # are ignored unless they hold a digit: "17 bits" is not "16 bits", and "Boy 4" is not "Boy 3".
            significant_words = [word for word in answer_words if len(word) > 2 or any(c.isdigit() for c in word)]
            if any(len(word) > 2 and not any(c.isdigit() for c in word) for word in significant_words) and all(word in pred_words for word in significant_words):
                return True

        # Method 5: Special handling for mathematical complexity notation (O(n²) vs O(n^2))
        # Extract O() notation patterns
        pred_o_match = re.search(r"O\s*\([^)]+\)", statement, re.IGNORECASE)
        answer_o_match = re.search(r"O\s*\([^)]+\)", answer_clean, re.IGNORECASE)
        if pred_o_match and answer_o_match:
            pred_o_content = normalize_math_notation(pred_o_match.group(0).lower())
            answer_o_content = normalize_math_notation(answer_o_match.group(0).lower())
            if pred_o_content == answer_o_content:
                return True

        return False


def evaluate_with_llm_judge(doc: Dict[str, Any], prediction: str) -> tuple[bool, str]:
    """
    Hybrid evaluation: first try rule-based, if rule-based returns False, use GPT judge only for open-ended questions.
    For multiple-choice questions, only use rule-based evaluation.
    Returns: (is_correct, evaluation_method) where evaluation_method is "rule-based" or "gpt-based"
    """
    # First try rule-based evaluation
    rule_correct = evaluate_with_rule_based(doc, prediction)

    # If rule-based says it's correct, return immediately
    if rule_correct:
        return True, "rule-based"

    # Get question type
    question_type = doc["question_type"]

    # For multiple-choice questions, only use rule-based evaluation
    # Don't use GPT judge for multiple-choice questions
    if question_type == "multiple-choice":
        return False, "rule-based"

    # For open-ended questions, if rule-based says it's incorrect, try GPT judge for semantic equivalence
    # This handles cases like "O(n²)" vs "O(n^2)" where rule-based might be too strict
    try:
        pipeline = _get_pipeline()
        formatted_question = construct_question_prompt(doc)
        answer = doc["answer"]
        full_answer = str(answer)

        result = pipeline(question=formatted_question, prediction=prediction, ground_truth=full_answer)
        return result.is_correct, "gpt-based"

    except Exception as e:
        eval_logger.error(f"Error getting GPT judge response: {e}")
        # Fall back to rule-based result if GPT fails
        return rule_correct, "rule-based"


def extract_category(doc):
    category = doc["video_path"].split("/")[-2]
    return category


def mmvu_process_results(doc, results):
    """
    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name (in this case videomme score), value: metric value
    """
    # Handle the case where results[0] might be a list or a string
    pred = results[0]
    if isinstance(pred, list):
        pred_ans = pred[0] if pred else ""
    else:
        pred_ans = pred

    # Ensure pred_ans is a string
    pred_ans = str(pred_ans)

    category = extract_category(doc)

    # Use hybrid evaluation: rule-based first, then GPT if needed
    correct, eval_method = evaluate_with_llm_judge(doc, pred_ans)

    # Extract predicted answer for logging (best effort)
    if doc["question_type"] == "multiple-choice":
        extracted_answer = _extract_choice(doc, pred_ans) or "N/A"
    else:
        # For open-ended, just use the prediction as-is (truncated for logging)
        extracted_answer = pred_ans[:100] + "..." if len(pred_ans) > 100 else pred_ans

    data_dict = {"question_id": doc["id"], "category": category, "pred_answer": extracted_answer, "answer": doc["answer"], "correct": int(correct), "eval_method": eval_method}  # "rule-based" or "gpt-based"

    return {"accuracy": data_dict}


def mmvu_aggregate_results_val(results):
    """
    Args:
        results: a list of values returned by process_results
    Returns:
        A score
    """

    TASK_MAP = {
        "Biology": "Science",
        "Chemistry": "Science",
        "Modern_Physics": "Science",
        "Astronomy": "Science",
        "Geography": "Science",
        "Materials_Science": "Science",
        "Neurobiology": "Science",
        "Electromagnetism": "Science",
        "Thermodynamics": "Science",
        "Mechanics": "Science",
        "Civil_Engineering": "Engineering",
        "Electrical_Engineering": "Engineering",
        "Mechanical_Engineering": "Engineering",
        "Biomedical_Engineering": "Engineering",
        "Electronics_and_Communication": "Engineering",
        "Computer_Science": "Engineering",
        "Clinical_Medicine": "Healthcare",
        "Basic_Medicine": "Healthcare",
        "Preventive_Medicine": "Healthcare",
        "Pharmacy": "Healthcare",
        "Dentistry": "Healthcare",
        "Art": "Humanities_and_Social_Science",
        "Literature": "Humanities_and_Social_Science",
        "History": "Humanities_and_Social_Science",
        "Law": "Humanities_and_Social_Science",
        "Economics": "Humanities_and_Social_Science",
        "Management": "Humanities_and_Social_Science",
    }

    TASK_TYPES = list(set(TASK_MAP.values()))

    category2score = {}
    for task_type in TASK_TYPES:
        category2score[task_type] = {"correct": 0, "answered": 0}

    for result in results:
        category = result["category"]
        if category in TASK_MAP:
            category = TASK_MAP[category]
            category2score[category]["answered"] += 1
            category2score[category]["correct"] += result.get("correct", False)
    category_scores = {}

    for category in TASK_TYPES:
        total_correct = category2score[category]["correct"]
        total_answered = category2score[category]["answered"]
        accuracy = 100 * total_correct / total_answered if total_answered > 0 else 0
        category_scores[category] = accuracy

    total_correct = sum(category2score[category]["correct"] for category in TASK_TYPES)
    total_answered = sum(category2score[category]["answered"] for category in TASK_TYPES)
    accuracy = 100 * total_correct / total_answered if total_answered > 0 else 0
    eval_logger.info("=" * 50)
    eval_logger.info(f"Average Accuracy: {accuracy:.2f}%")
    eval_logger.info("Categorical accuracy: ")
    for key, value in category_scores.items():
        eval_logger.info(f"{key} accuracy: {value:.2f}%")
    eval_logger.info("=" * 50)
    return accuracy
