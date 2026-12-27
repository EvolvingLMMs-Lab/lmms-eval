"""Europarl, AMI and VoxPopuli WER do not cut a transcript at its apostrophes or at a quotation inside it."""

import pytest

from lmms_eval.tasks.ami.utils import ami_process_results_asr
from lmms_eval.tasks.ami.utils import extract_transcription as ami_extract
from lmms_eval.tasks.europal_asr.utils import europal_asr_process_results_asr
from lmms_eval.tasks.europal_asr.utils import extract_transcription as europal_extract
from lmms_eval.tasks.voxpopuli.utils import extract_transcription as voxpopuli_extract
from lmms_eval.tasks.voxpopuli.utils import voxpopuli_process_results_asr

# Public lmms-lab-audio/europal-asr validation rows (text_verbatim).
# validation_000029: two apostrophes far apart; on main the reply was cut to the text between them (WER 0.5).
EUROPARL_029 = (
    "Dear friend, Mister Štefanec. I'm uh addressing to you as a close friend. Why do you think all these products were found of lower quality, "
    "products of lower quality were found only in central eastern Europe? Don't you think so that the uh central eastern European citizens "
    "should have the same rights like the citizens of other countries of the European Union?"
)
# validation_000065: another clip, used as a wrong reply.
EUROPARL_065 = (
    "Thank you uh Commissioner. I must say that uh, uh for a Chair of the plenary, it's a pleasure to chair such a debate, which uh shows such a "
    "broad consensus. I must say it's it's a very pleasant feeling which not always the Chair has the possibility to experience and also the "
    "alignment of uh the alignment that the Commissioner has spoken about. The debate is closed."
)
# validation_000084: a quotation ("Magnitsky Legislation") inside the speech, plus apostrophes.
EUROPARL_084 = (
    'I want to raise the question why the Greens wouldn\'t support to name this legislation the "Magnitsky Legislation" not only because it does '
    "a symbolic meaning, which is obvious, but because it's a way of defining why we have this legislation why we need to have this in place, "
    "and to send a signal to them who use criminality in order to make themselves rich at on behalf of their own people. Why couldn't you "
    "support to give this legislation the proper name?"
)
# validation_000004 (excerpt): a single-quoted name, 'Justice for Colombia', inside the speech.
EUROPARL_004 = (
    "Thank you, President. I worked for peace and human rights in Colombia for all the time I have been a Member of the European Parliament, "
    "and I am proud to be part of the NGO 'Justice for Colombia'. I think we should know with deep sadness the result in the referendum on the "
    "Colombian peace deal."
)
# Public edinburghcstr/ami ihm test row AMI_EN2002a_H03_MEE071_0125645_0125768.
AMI_ROW = "THAT'S PRETTY BIZARRE ISN'T IT"
# Public facebook/voxpopuli en test row 20180612-0900-PLENARY-en_20180612-16:07:56_11 (normalized_text).
VOXPOPULI_ROW = "let's go for a new deal. let's go for a real deal."


def _europarl_wer(reference, reply):
    return europal_asr_process_results_asr({"text_verbatim": reference}, [reply])["wer"]


@pytest.mark.parametrize("reference", [EUROPARL_029, EUROPARL_084, EUROPARL_004, EUROPARL_065])
def test_europarl_exact_transcript_scores_zero(reference):
    assert europal_extract(reference) == reference
    assert _europarl_wer(reference, reference) == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        f'"{EUROPARL_029}"',
        f"'{EUROPARL_029}'",
        f'Sure! "{EUROPARL_029}" Let me know if you need anything else.',
        f"The speaker says: '{EUROPARL_029}'",
        f'Here is the transcription: "{EUROPARL_029}"',
    ],
)
def test_europarl_quoted_reply_is_unwrapped(reply):
    assert _europarl_wer(EUROPARL_029, reply) == 0.0


def test_europarl_wrong_replies_still_fail():
    assert _europarl_wer(EUROPARL_029, "") == 1.0
    assert _europarl_wer(EUROPARL_029, EUROPARL_065) > 0.8
    assert _europarl_wer(EUROPARL_029, f'Sure! "{EUROPARL_065}"') > 0.8


def test_short_quotations_are_not_joined_into_one_span():
    reply = "They remind us 'never again'. " + "Filler words to make the reply long enough. " * 3 + "We say 'never again'."
    assert europal_extract(reply) == reply


def test_ami_exact_transcript_scores_zero():
    assert ami_extract(AMI_ROW) == AMI_ROW
    assert ami_process_results_asr({"text": AMI_ROW}, [AMI_ROW])["wer"] == 0.0
    assert ami_process_results_asr({"text": AMI_ROW}, [f'The transcription of the audio is: "{AMI_ROW}".'])["wer"] == 0.0


def test_voxpopuli_exact_transcript_scores_zero():
    assert voxpopuli_extract(VOXPOPULI_ROW) == VOXPOPULI_ROW
    assert voxpopuli_process_results_asr({"normalized_text": VOXPOPULI_ROW}, [VOXPOPULI_ROW])["wer"] == 0.0
    assert voxpopuli_process_results_asr({"normalized_text": VOXPOPULI_ROW}, [f'Sure! "{VOXPOPULI_ROW}"'])["wer"] == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        f'Here is the transcription of the audio you provided: "{VOXPOPULI_ROW}"',
        f"Here is the transcription of the audio you provided: '{VOXPOPULI_ROW}'",
        f'Sure thing, here you go: "{VOXPOPULI_ROW}" I hope this helps, let me know if you would like me to translate it.',
    ],
)
def test_short_transcript_after_a_chatty_lead_in_is_unwrapped(reply):
    assert voxpopuli_extract(reply) == VOXPOPULI_ROW
    assert voxpopuli_process_results_asr({"normalized_text": VOXPOPULI_ROW}, [reply])["wer"] == 0.0
    assert europal_extract(reply) == VOXPOPULI_ROW
    assert ami_extract(reply) == VOXPOPULI_ROW


@pytest.mark.parametrize(
    "speech",
    [
        'My Group agreed with Mister Juncker when he said: "we don\'t need a European solution to everything" and this is still the case, so Europe should act.',
        'Mr. Takala, Rule 190 says: "Text adopted by Parliament shall be subject to legal linguistic finalisation and the responsibility of the President." As far as I understand, this has been done on this text.',
    ],
)
def test_quotation_after_a_colon_inside_a_speech_is_kept(speech):
    reply = (speech + " So legal linguistic changes are fine and should be done with every text. " * 6).strip()
    for extract in (europal_extract, ami_extract, voxpopuli_extract):
        assert extract(reply) == reply
