import os

from lmms_eval.tasks.asr_wer_utils import (
    EvaluationTokenizer as SharedEvaluationTokenizer,
)
from lmms_eval.tasks.asr_wer_utils import compute_wer as shared_compute_wer
from lmms_eval.tasks.asr_wer_utils import remove_sp as shared_remove_sp
from lmms_eval.tasks.gigaspeech.whisper_normalizer.basic import BasicTextNormalizer
from lmms_eval.tasks.gigaspeech.whisper_normalizer.english import EnglishTextNormalizer

# ImportError: To support decoding audio files, please install 'librosa' and 'soundfile'.
english_normalizer = EnglishTextNormalizer()

basic_normalizer = BasicTextNormalizer()

dir_name = os.path.dirname(os.path.abspath(__file__))

SPECIAL_TOKENS = {
    "<COMMA>": ",",
    "<PERIOD>": ".",
    "<QUESTION>": "?",
    "<EXCLAMATION>": "!",
}


def gigaspeech_doc_to_audio(doc):
    return [doc["audio"]]


def gigaspeech_doc_to_text(doc, lmms_eval_specific_kwargs):
    pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
    post_prompt = lmms_eval_specific_kwargs["post_prompt"]
    return f"{pre_prompt}Please recognize the speech and only output the recognized content:{post_prompt}"


def gigaspeech_process_result(doc, result):
    pred = result[0] if len(result) > 0 else ""
    gt = doc["gt"]
    for token, replaced in SPECIAL_TOKENS.items():
        gt = gt.replace(token, replaced)
    data_dict = {"gt": gt, "pred": pred}

    return {"wer": data_dict}


def gigaspeech_xl_process_result(doc, result):
    pred = result[0] if len(result) > 0 else ""
    gt = doc["text"]
    for token, replaced in SPECIAL_TOKENS.items():
        gt = gt.replace(token, replaced)
    data_dict = {"gt": gt, "pred": pred}

    return {"wer": data_dict}


PUNCS = "!,.?;:"


def remove_sp(text):
    return shared_remove_sp(text, "", puncs=PUNCS)


EvaluationTokenizer = SharedEvaluationTokenizer

# `conversational_filler` from the official scorer.
CONVERSATIONAL_FILLERS = frozenset(["UH", "UHH", "UM", "EH", "MM", "HM", "AH", "HUH", "HA", "ER", "OOF", "HEE", "ACH", "EEE", "EW"])


def drop_conversational_fillers(text):
    """Drop the GigaSpeech conversational fillers from raw text, as the official scorer does.

    Like `asr_text_post_processing` in
    https://github.com/SpeechColab/GigaSpeech/blob/44289e4bb6d65291456cf94de495ea83668d1df1/utils/gigaspeech_scoring.py#L11-L26
    it turns hyphens into spaces, splits on whitespace and drops the tokens equal to a
    filler, ignoring case: "UH-HUH" goes, "ER/ICU" and "AHEAD" stay. It must run
    before the Whisper normaliser, which would split "ER/ICU" into "er icu". Unlike the
    scorer, whose hypotheses carry no punctuation, a filler followed by punctuation ("Ah,",
    "Say ah.", "Huh?") goes too: the references lose their fillers, so a reply that
    transcribes one with its punctuation would otherwise be charged an insertion. The scorer's
    other non-scoring words (<UNK>, <SIL>, <MUSIC>, <NOISE>, <OTHER> and the punctuation
    tags) are dropped by the normaliser's bracket rule.
    """
    return " ".join(word for word in text.replace("-", " ").split() if word.strip(PUNCS + '"').upper() not in CONVERSATIONAL_FILLERS)


def compute_wer(refs, hyps):
    return shared_compute_wer(
        refs,
        hyps,
        "en",
        english_languages={"en"},
        english_normalizer=english_normalizer,
    )


def gigaspeech_wer(results, args):
    refs, hyps = [], []
    for result in results:
        gt = drop_conversational_fillers(result["gt"])
        response = drop_conversational_fillers(result["pred"])
        gt = remove_sp(gt)
        response = remove_sp(response)
        refs.append(gt)
        hyps.append(response)
    wer = compute_wer(refs, hyps)
    # print(f"source: {source}  cnt: {len(refs)} wer: {wer:.4f}")
    return wer * 100
