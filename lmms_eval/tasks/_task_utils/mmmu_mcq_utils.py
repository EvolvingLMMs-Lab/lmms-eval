import random
import re

import numpy as np

from lmms_eval.tasks._task_utils.mcq_extract import extract_final_mcq_answer


def get_multi_choice_info(options, start_chr="A"):
    all_choices = []
    index2ans = {}
    for i, option in enumerate(options):
        choice = chr(ord(start_chr) + i)
        index2ans[choice] = option
        all_choices.append(choice)
    return index2ans, all_choices


def _last_spaced_letter(response, choice):
    """Last position of ``choice`` before a space and not inside a word: "\\nB because" and "答え:B です" count, "DNA " does not."""
    return max((match.start() for match in re.finditer(rf"(?<![A-Za-z]){choice} ", response)), default=-1)


def parse_mmmu_multi_choice_response(response, all_choices, index2ans):
    final_answer = extract_final_mcq_answer(response, all_choices)
    if final_answer:
        return final_answer

    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "

    index_ans = True
    ans_with_brack = False
    ans_with_period = False
    candidates = []

    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:
            if _last_spaced_letter(response, choice) != -1:
                candidates.append(choice)

    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice}." in response:
                candidates.append(choice)
                ans_with_period = True

    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False

    if len(candidates) == 0:
        pred_index = random.choice(all_choices)
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            elif ans_with_period:
                for can in candidates:
                    start_indexes.append(response.rfind(f"{can}."))
            else:
                for can in candidates:
                    start_indexes.append(_last_spaced_letter(response, can))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        pred_index = candidates[0]

    return pred_index


def parse_mmmu_pro_multi_choice_response(response, all_choices, index2ans):
    """
    Official MMMU-Pro parser: read the last 'Answer:' line first, then fall back to the MMMU heuristic.
    https://github.com/MMMU-Benchmark/MMMU/blob/268471d0d488258990025331c7528359c324aa25/mmmu-pro/evaluate.py#L213-L289
    """
    last_answer_pos = response.rfind("Answer:")
    if last_answer_pos != -1:
        # Extract the string after "Answer:"
        answer_str = response[last_answer_pos + len("Answer:") :].strip()

        # Find a unique match in the options
        matching_options = [option for option in all_choices if option in answer_str]

        # If a unique match is found, return that option
        if len(matching_options) == 1:
            return matching_options[0]

    return parse_mmmu_multi_choice_response(response, all_choices, index2ans)


def parse_jmmmu_multi_choice_response(response, all_choices, index2ans):
    final_answer = extract_final_mcq_answer(response, all_choices)
    if final_answer:
        return final_answer

    for char in [",", ".", "!", "?", ";", ":", "'", "、", "。", "！", "？", "；", "："]:
        response = response.strip(char)
    response = " " + response + " "

    japanese_char_pattern = r"[\u3040-\u30FF\u4E00-\u9FFF]"
    index_ans = True
    ans_with_brack = False
    ans_with_japanese = False
    ans_with_period = False
    candidates = []

    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:
            if _last_spaced_letter(response, choice) != -1:
                candidates.append(choice)

    if len(candidates) == 0:
        for choice in all_choices:
            pattern = rf"{japanese_char_pattern}{choice}{japanese_char_pattern}"
            if re.search(pattern, response):
                candidates.append(choice)
                ans_with_japanese = True

    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice}." in response:
                candidates.append(choice)
                ans_with_period = True

    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False

    if len(candidates) == 0:
        pred_index = random.choice(all_choices)
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            elif ans_with_japanese:
                for can in candidates:
                    matches = list(re.finditer(rf"{japanese_char_pattern}{can}{japanese_char_pattern}", response))
                    start_indexes.append(matches[-1].start() if matches else -1)
            elif ans_with_period:
                for can in candidates:
                    start_indexes.append(response.rfind(f"{can}."))
            else:
                for can in candidates:
                    start_indexes.append(_last_spaced_letter(response, can))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        pred_index = candidates[0]

    return pred_index


def parse_videommmu_multi_choice_response(response, all_choices, index2ans):
    final_answer = extract_final_mcq_answer(response, all_choices)
    if final_answer:
        return final_answer

    if response == "API Error" or response == "":
        return "API Error"

    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "

    index_ans = True
    ans_with_brack = False
    ans_with_period = False
    ans_with_colon = False
    candidates = []

    for choice in all_choices:
        if f"{choice}." in response:
            candidates.append(choice)
            ans_with_period = True

    for choice in all_choices:
        if f"{choice}:" in response:
            candidates.append(choice)
            ans_with_colon = True

    if len(candidates) == 0:
        for choice in all_choices:
            if f"({choice})" in response:
                candidates.append(choice)
                ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice} " in response:
                candidates.append(choice)

    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False

    if len(candidates) == 0:
        pred_index = "No Answer Found."
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_period:
                for can in candidates:
                    start_indexes.append(response.rfind(f"{can}."))
            elif ans_with_colon:
                for can in candidates:
                    start_indexes.append(response.rfind(f"{can}:"))
            elif ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            else:
                for can in candidates:
                    start_indexes.append(response.rfind(f" {can} "))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        pred_index = candidates[0]

    return pred_index


def parse_jmmmu_pro_multi_choice_response(response, all_choices):
    if not isinstance(response, str) or not response.strip():
        return "X"

    fullwidth_map = {chr(ord("Ａ") + i): chr(ord("A") + i) for i in range(26)}
    fullwidth_map.update({chr(ord("ａ") + i): chr(ord("a") + i) for i in range(26)})
    normalized = response.translate(str.maketrans(fullwidth_map))

    final_answer = extract_final_mcq_answer(normalized, all_choices)
    if final_answer:
        return final_answer

    option_line_re = re.compile(
        r"""^\s*
            (?:[-*・>\u2022]\s*)?
            [A-Z]
            [\.\)\u3001\u3002：:]
        """,
        re.VERBOSE,
    )

    explicit_re = re.compile(
        r"""(?x)
        (?:
            (?:正解|答え|解答)(?:は)?\s*[:：]?\s*(?:選択肢\s*)?
          | (?<![A-Za-z0-9_])(?i:(?:(?:final|correct)\s+)?(?:answer|solution|ans))(?:\*{1,2}|_{1,2})?\s*(?:(?i:is)(?![A-Za-z0-9_])|[:：=])(?:\*{1,2}|_{1,2})?\s*(?:(?i:option)\s+)?
        )
        ([【\[\(\*_-]*)
        ([A-Za-z])
        ([】\]\)\*_-]*)
        (?![A-Za-z0-9_])
        """
    )

    standalone_letter_re = re.compile(
        r"""(?x)
        (?<![A-Za-z0-9_])
        ([【\[\(\*]*)
        ([A-Z])
        ([】\]\)\*]*)
        (?![A-Za-z0-9_]|-[A-Za-z]|'[A-Za-z])
        """
    )

    def _is_article_or_pronoun(letter, wrapped, tail):
        return not wrapped and letter in ("A", "a", "I") and bool(re.match(r"\s+[A-Za-z]", tail))

    def _last_explicit(text):
        last_match = None
        for match in explicit_re.finditer(text):
            wrapped = bool(match.group(1) or match.group(3))
            letter = match.group(2)
            tail = text[match.end() :]
            if _is_article_or_pronoun(letter, wrapped, tail):
                continue
            last_match = letter.upper()
        return last_match

    def _last_standalone_letter(lines):
        candidates = []
        for line in lines:
            if option_line_re.match(line):
                continue
            for match in standalone_letter_re.finditer(line):
                wrapped = bool(match.group(1) or match.group(3))
                letter = match.group(2)
                tail = line[match.end() :]
                if _is_article_or_pronoun(letter, wrapped, tail):
                    continue
                if match.start() > 0 and line[match.start() - 1] in ("-", "'"):
                    continue
                candidates.append(letter)
        return candidates[-1] if candidates else None

    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    if not lines:
        return "X"

    parsed_letter = _last_explicit(normalized) or _last_standalone_letter(lines)
    if parsed_letter and parsed_letter in all_choices:
        return parsed_letter

    return "X"
