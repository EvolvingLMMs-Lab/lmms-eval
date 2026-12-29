import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer, extract_mcq_answer
from lmms_eval.tasks._task_utils.mmmu_mcq_utils import (
    get_multi_choice_info as shared_get_multi_choice_info,
)

with open(Path(__file__).parent / "_default_template_yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for i, line in enumerate(raw_data):
        # remove function definition since yaml load cannot handle it
        if "!function" not in line:
            safe_data.append(line)

    config = yaml.safe_load("".join(safe_data))

# We will unzip all the zip files
# To HF HOME cache dir
# And load it here
HF_HOME = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))
cache_dir = config["dataset_kwargs"]["cache_dir"]
cache_dir = os.path.join(HF_HOME, cache_dir)


# Define the mapping for subjects to their respective directories
def get_cache_dir(subject):
    if subject in ["Art", "Art_Theory", "Design", "Music"]:
        return "Art"
    elif subject in ["Biology", "Chemistry", "Geography", "Math", "Physics"]:
        return "Science"
    elif subject in ["History", "Literature", "Sociology", "Psychology"]:
        return "Humanities"
    elif subject in ["Agriculture", "Architecture_and_Engineering", "Computer_Science", "Electronics", "Energy_and_Power", "Materials", "Mechanical_Engineering"]:
        return "Engineering"
    elif subject in ["Basic_Medical_Science", "Clinical_Medicine", "Diagnostics_and_Laboratory_Medicine", "Pharmacy", "Public_Health"]:
        return "Medicine"
    elif subject in ["Accounting", "Economics", "Finance", "Manage", "Marketing"]:
        return "Business"
    else:
        raise ValueError(f"Subject {subject} not recognized.")


def videommmu_doc_to_visual(doc):
    # Extract the subject between the first and last underscores
    subject = "_".join(doc["id"].split("_")[1:-1])

    # Get the appropriate cache directory based on the subject
    videommmu_cache_dir = os.path.join(HF_HOME, cache_dir, get_cache_dir(subject))

    video_path = doc["id"] + ".mp4"
    video_path = os.path.join(videommmu_cache_dir, video_path)

    if os.path.exists(video_path):
        video_path = video_path
    else:
        sys.exit(f"video path:{video_path} does not exist, please check")

    return [video_path]


def videommmu_doc_to_visual_question_only(doc):
    video_path = doc["id"] + "_image" + ".mp4"
    question_only_cache_dir = os.path.join(cache_dir, "question_only")
    video_path = os.path.join(question_only_cache_dir, video_path)

    if os.path.exists(video_path):
        video_path = video_path
    else:
        sys.exit(f"video path:{video_path} does not exist, please check")

    return [video_path]


# This is the place to format the input
def videommmu_doc_to_text_adaptation(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
    question = doc["question"]

    if doc["question_type"] == "multiple-choice":
        pre_prompt += lmms_eval_specific_kwargs["mcq_prompt"]
        parsed_options = parse_options(doc["options"])
        question += "\n" + parsed_options
        post_prompt = lmms_eval_specific_kwargs.get("mcq_post_prompt", "")
        return f"{pre_prompt}{question}{post_prompt}"
    else:
        pre_prompt += lmms_eval_specific_kwargs["open_ended_prompt"]
        return f"{pre_prompt}{question}"


def videommmu_doc_to_text_no_preprompt(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    question = doc["question"]
    parsed_options = parse_options(doc["options"])
    question += "\n" + parsed_options

    return f"{question}"


def videommmu_doc_to_text_perception_comprehension(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
    post_prompt = lmms_eval_specific_kwargs.get("perception_and_comprehension_prompt", "")
    mcq_post = lmms_eval_specific_kwargs.get("mcq_post_prompt", "")
    question = doc["question"]
    parsed_options = parse_options(doc["options"])
    question += "\n" + parsed_options

    return f"{question}{post_prompt}{mcq_post}"


def parse_options(options):
    # Define the option letters based on the number of options
    option_letters = [chr(ord("A") + i) for i in range(len(options))]

    # Check if the options are already appended with letters
    if all(option.startswith(f"{letter}.") for option, letter in zip(options, option_letters)):
        return "\n".join(options)

    # Otherwise, append option letters
    choices_str = "\n".join([f"{option_letter}. {option}" for option_letter, option in zip(option_letters, options)])
    return choices_str


def option_texts(options):
    """Return the options without their labels. One Perception row is stored as "A. ...", "B. ..."."""
    labels = [f"{chr(ord('A') + i)}." for i in range(len(options))]
    if all(option.startswith(label) for option, label in zip(options, labels)):
        return [option[len(label) :].strip() for option, label in zip(options, labels)]
    return list(options)


def videommmu_doc_to_answer(doc):
    return doc["answer"]


# process results for each individual instance
def videommmu_process_results(doc, results):
    pred = results[0]

    question_type = doc.get("question_type", "None")
    if question_type == "multiple-choice":
        index2ans, all_choices = get_multi_choice_info((doc["options"]))
        parsed_pred = parse_multi_choice_response(pred, all_choices, index2ans)
    else:
        parsed_pred = parse_open_response(pred)

    mmmu_acc = {"id": doc["id"], "subdomain": extract_subset_name(doc["id"]), "question_type": question_type, "answer": doc["answer"], "parsed_pred": parsed_pred}
    return {"mmmu_acc": mmmu_acc}


# return subset name
def extract_subset_name(input_string):
    # Define a regex pattern to match "validation_" at the beginning and "_<number>" at the end
    split = input_string.split("_")[0]
    pattern = re.compile(rf"^{split}_(.+?)_\d+$")
    match = pattern.search(input_string)
    if match:
        return match.group(1)
    else:
        raise ValueError(f'No match found in "{input_string}"')


def videommmu_aggregate_results(results):
    evaluation_result = {}
    subset_to_eval_samples = defaultdict(list)

    # Filter out results where parsed_pred is "API Error"
    valid_results = [result for result in results if result["parsed_pred"] != "API Error"]

    for result in valid_results:
        subset_to_eval_samples[result["subdomain"]].append(result)

    for subset, sub_eval_samples in subset_to_eval_samples.items():
        judge_dict, metric_dict = evaluate_videommmu(sub_eval_samples)
        metric_dict.update({"num_example": len(sub_eval_samples)})
        evaluation_result[subset] = metric_dict

    printable_results = {}
    for domain, in_domain_cats in DOMAIN_CAT2SUB_CAT.items():
        in_domain_cat_results = {}
        for cat_name in in_domain_cats:
            if cat_name in evaluation_result.keys():
                in_domain_cat_results[cat_name] = evaluation_result[cat_name]
        in_domain_ins_acc = calculate_ins_level_acc(in_domain_cat_results)
        in_domain_data_num = sum([cat_results["num_example"] for cat_results in in_domain_cat_results.values()])
        printable_results["Overall-" + domain] = {
            "num": int(in_domain_data_num),
            "acc": round(in_domain_ins_acc, 5),
        }
        # Add subcategory
        for cat_name, cat_results in in_domain_cat_results.items():
            printable_results[cat_name] = {
                "num": int(cat_results["num_example"]),
                "acc": round(cat_results["acc"], 5),
            }
    all_ins_acc = calculate_ins_level_acc(evaluation_result)
    printable_results["Overall"] = {
        "num": sum([cat_results["num_example"] for cat_results in evaluation_result.values()]),
        "acc": round(all_ins_acc, 5),
    }
    print(printable_results)
    return printable_results["Overall"]["acc"]


##################
# Helper functions.
##################


# Calculate the instruction level accuracy for given Subject results
def calculate_ins_level_acc(results):
    acc = 0
    ins_num = 0
    for cat_results in results.values():
        acc += cat_results["acc"] * cat_results["num_example"]
        ins_num += cat_results["num_example"]
    if ins_num == 0:
        return 0
    return acc / ins_num


DOMAIN_CAT2SUB_CAT = {
    "Art and Design": ["Art", "Art_Theory", "Design", "Music"],
    "Business": ["Accounting", "Economics", "Finance", "Manage", "Marketing"],
    "Science": [
        "Biology",
        "Chemistry",
        "Geography",
        "Math",
        "Physics",
    ],
    "Health and Medicine": [
        "Basic_Medical_Science",
        "Clinical_Medicine",
        "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy",
        "Public_Health",
    ],
    "Humanities and Social Science": [
        "History",
        "Literature",
        "Sociology",
        "Psychology",
    ],
    "Tech and Engineering": [
        "Agriculture",
        "Architecture_and_Engineering",
        "Computer_Science",
        "Electronics",
        "Energy_and_Power",
        "Materials",
        "Mechanical_Engineering",
    ],
}


# Evaluate a multiple choice instance.
def eval_multi_choice(gold_i, pred_i):
    correct = False

    # only they are exactly the same, we consider it as correct
    if isinstance(gold_i, list):
        for answer in gold_i:
            if answer == pred_i:
                correct = True
                break
    else:  # gold_i is a string
        if gold_i == pred_i:
            correct = True
    return correct


# Evaluate an open question instance
def eval_open(gold_i, pred_i):
    correct = False
    if isinstance(gold_i, list):
        # use float to avoid trivial matches
        norm_answers = []
        for answer in gold_i:
            norm_answers.extend(normalize_str(answer))
    else:
        norm_answers = normalize_str(gold_i)
    for pred in pred_i:  # pred is already normalized in parse response phase
        if isinstance(pred, str):  # if it's a string, then find if ans in the pred_i
            for norm_ans in norm_answers:
                # only see if the string answer in the string pred
                if isinstance(norm_ans, str) and norm_ans in pred:
                    if not correct:
                        correct = True
                    break
        else:  # it's a float number
            if pred in norm_answers:
                if not correct:
                    correct = True
                break
    return correct


# Batch evaluation for multiple choice and open questions.
def evaluate_videommmu(samples):
    pred_correct = 0
    judge_dict = dict()
    for sample in samples:
        gold_i = sample["answer"]
        pred_i = sample["parsed_pred"]
        if sample["question_type"] == "multiple-choice":
            correct = eval_multi_choice(gold_i, pred_i)
        elif sample["question_type"] == "perception":
            correct = eval_multi_choice(gold_i, pred_i)
        else:  # open question
            correct = eval_open(gold_i, pred_i)

        if correct:
            judge_dict[sample["id"]] = "Correct"
            pred_correct += 1
        else:
            judge_dict[sample["id"]] = "Wrong"

    if len(samples) == 0:
        return {"acc": 0}
    return judge_dict, {"acc": pred_correct / len(samples)}


def _extract_from_reasoning(response, all_choices):
    """Extract the most likely answer from a long reasoning chain.

    When the model generates verbose reasoning without a clear conclusion,
    scan for which option is discussed most favorably using weighted signals:
    - Explicit conclusions: "the answer is X", "correct answer is X" (weight 10)
    - Favorable mentions: "X is correct", "option X" near positive context (weight 3)
    - Option letter near key indicators: "therefore", "so", "thus" (weight 5)
    - Raw frequency in the last third of output (weight 1)
    """
    scores = {ch: 0.0 for ch in all_choices}
    resp_lower = response.lower()

    # 1. Explicit answer statements (highest weight)
    for ch in all_choices:
        _ch_lower = ch.lower()
        patterns = [
            rf"(?:the\s+)?answer\s+is\s+{ch}(?:\b|\.)",
            rf"correct\s+answer\s+is\s+{ch}(?:\b|\.)",
            rf"(?:therefore|thus|hence|so),?\s+{ch}(?:\b|\.)",
            rf"(?:i\s+(?:choose|select|pick))\s+{ch}(?:\b|\.)",
        ]
        for pat in patterns:
            for m in re.finditer(pat, resp_lower):
                # Later matches get a small bonus (recency)
                recency = 1.0 + m.start() / max(len(resp_lower), 1)
                scores[ch] += 10.0 * recency

    # 2. Option discussed near conclusion indicators (medium weight)
    indicators = ["therefore", "thus", "hence", "so the", "this means", "which gives", "we get", "the result is", "confirms"]
    for indicator in indicators:
        idx = resp_lower.rfind(indicator)
        if idx == -1:
            continue
        # Look for option letters within 200 chars after indicator
        window = response[idx : idx + 200]
        for ch in all_choices:
            if ch in window:
                scores[ch] += 5.0

    # 3. Favorable context patterns (lower weight)
    for ch in all_choices:
        # "option X" mentions
        scores[ch] += len(re.findall(rf"option\s+{ch}\b", resp_lower)) * 2.0
        # "X." at start of a line (model listing its reasoning about X)
        scores[ch] += len(re.findall(rf"^\s*{ch}\.", response, re.MULTILINE)) * 1.5

    # 4. Frequency in last third (tiebreaker)
    last_third = response[len(response) * 2 // 3 :]
    for ch in all_choices:
        count = len(re.findall(rf"\b{ch}\b", last_third))
        scores[ch] += count * 0.5

    # Pick the highest scoring option
    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best
    return None


def parse_multi_choice_response(response, all_choices, index2ans):
    """
    Parse the prediction from the generated response.
    Return the predicted index e.g., A, B, C, D.

    Uses the shared MCQ extractor for robust extraction across all output formats.
    Falls back to the legacy parser if the shared extractor is unavailable.
    """
    result = extract_final_mcq_answer(response, all_choices) or extract_mcq_answer(response, all_choices)
    if result:
        return result
    return "No Answer Found."


# Exact all forms of numbers from a string with regex.
def extract_numbers(string):
    # Pattern for numbers with commas
    pattern_commas = r"-?\b\d{1,3}(?:,\d{3})+\b"
    # Pattern for scientific notation
    pattern_scientific = r"-?\d+(?:\.\d+)?[eE][+-]?\d+"
    # Pattern for simple numbers without commas
    pattern_simple = r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])"

    # Extract numbers with commas
    numbers_with_commas = re.findall(pattern_commas, string)
    # Extract numbers in scientific notation
    numbers_scientific = re.findall(pattern_scientific, string)
    # Extract simple numbers without commas
    numbers_simple = re.findall(pattern_simple, string)

    # Combine all extracted numbersz
    all_numbers = numbers_with_commas + numbers_scientific + numbers_simple
    return all_numbers


# Check if the given string a number.
def check_is_number(string):
    try:
        float(string.replace(",", ""))
        return True
    except ValueError:
        # check if there's comma inside
        return False


# Normalize the str to lower case and make them float numbers if possible.
def normalize_str(string):
    # check if characters in the string
    # if number, numerize it.
    string = string.strip()

    is_number = check_is_number(string)

    if is_number:
        string = string.replace(",", "")
        string = float(string)
        # leave 2 decimal
        string = round(string, 2)
        return [string]
    else:  # it's likely to be a string
        # lower it
        string = string.lower()
        if len(string) == 1:
            return [" " + string, string + " "]  # avoid trivial matches
        return [string]


def parse_open_response(response):
    """
    Parse the prediction from the generated response.
    Return a list of predicted strings or numbers.
    """
    if response == "API Error" or response == "":
        return "API Error"

    # content = content.strip("\n").strip(".").strip(" ")
    def get_key_subresponses(response):
        key_responses = []
        response = response.strip().strip(".").lower()
        sub_responses = re.split(r"\.\s(?=[A-Z])|\n", response)
        indicators_of_keys = [
            # Common explanation or conclusion phrases
            "could be ",
            "so ",
            "is ",
            "thus ",
            "therefore ",
            "final ",
            "answer ",
            "result ",
            "are ",
            "in total ",
            "total ",
            "identify ",
            "recognize ",
            "calculated as ",
            "counted as ",
            "measured as ",
            "observed as ",
            "concluded as ",
            "found to be ",
            "equals ",
            "determined to be ",
            "number of ",
            "value is ",
            "adds up to ",
            "have ",
            "has ",
        ]

        key_responses = []
        for index, resp in enumerate(sub_responses):
            # if last one, accept it's an equation (the entire response can be just one sentence with equation)
            if index == len(sub_responses) - 1:
                indicators_of_keys.extend(["="])
            shortest_key_response = None  # the shortest response that may contain the answer (tail part of the response)
            for indicator in indicators_of_keys:
                if indicator in resp:
                    if not shortest_key_response:
                        shortest_key_response = resp.split(indicator)[-1].strip()
                    else:
                        if len(resp.split(indicator)[-1].strip()) < len(shortest_key_response):
                            shortest_key_response = resp.split(indicator)[-1].strip()
                    # key_responses.append(resp.split(indicator)[1].strip())

            if shortest_key_response:
                # and it's not trivial
                if shortest_key_response.strip() not in [
                    ":",
                    ",",
                    ".",
                    "!",
                    "?",
                    ";",
                    ":",
                    "'",
                ]:
                    key_responses.append(shortest_key_response)
        if len(key_responses) == 0:  # did not found any
            return [response]
        return key_responses

    key_responses = get_key_subresponses(response)

    pred_list = key_responses.copy()  # keep the original string response
    for resp in key_responses:
        pred_list.extend(extract_numbers(resp))

    tmp_pred_list = []
    for i in range(len(pred_list)):
        tmp_pred_list.extend(normalize_str(pred_list[i]))
    pred_list = tmp_pred_list

    # remove duplicates
    pred_list = list(set(pred_list))

    return pred_list


def get_multi_choice_info(options):
    """
    Given the list of options for multiple choice question
    Return the index2ans and all_choices
    """

    return shared_get_multi_choice_info(options)
