"""GigaSpeech WER drops the official non-scoring fillers before scoring, as the official scorer does."""

import pytest

# The ASR task utils import the `audio` extra (more_itertools); the hermetic CPU job only collects tests without it.
pytest.importorskip("more_itertools")

from lmms_eval.tasks.gigaspeech.utils import gigaspeech_process_result, gigaspeech_wer
from lmms_eval.tasks.librispeech.utils import compute_wer as librispeech_compute_wer
from lmms_eval.tasks.tedlium.utils import compute_wer as tedlium_compute_wer

# Public dev rows 16 (YOU1000000044_S0001700) and 3 (YOU1000000029_S0000012).
DEV_16 = "I SEE LOTS OF PEOPLE HAVE AH DRONES HERE <COMMA> AH MAVERICK AH AS WELL <PERIOD>"
DEV_3 = "AND LOOK AT THE PERCENTAGE OF REPORTS <PERIOD>"
# Public test row 19487 (YOU1000000174_S0000027), 29 scoring words.
TEST_19487 = "NORMALLY THESE PATIENTS WOULD BE IN THE ICU UPSTAIRS BUT ALL OF THOSE BEDS ARE FULL WE CREATED AN ADDITIONAL TEN BEDS OUTSIDE OF ICU THOSE ARE ALL FULL <PERIOD>"
# Public dev rows 6295 (POD1000000048_S0000231), 889 (POD1000000010_S0000022) and 890 (POD1000000048_S0000121).
DEV_6295 = "ANY ONE AH ONE ONE VACANCY THAT THAT COMES TO MIND IS AH FOR THE POLICY RESEARCHER POSITION AT DEEPMIND <PERIOD> SO THEY'RE CURRENTLY HIRING FOR FOR SOMEONE TO SPECIFICALLY LOOK AT A I POLICY <PERIOD>"
DEV_889 = "AH <PERIOD>"
DEV_890 = "SO I THINK IF IF BASED ON READING THOSE SORTS OF THINGS <COMMA> THIS IS CLEARLY SOMETHING YOU'RE INTERESTED IN <COMMA> THEN AH THE OBVIOUS NEXT STEP IS JUST TO GET IN TOUCH WITH PEOPLE AH WHO ARE WORKING ON THESE ISSUES AND AND ASK AND YOU KNOW INDICATE WHAT YOUR INTERESTS ARE <PERIOD>"


def _wer(*pairs):
    return gigaspeech_wer([gigaspeech_process_result({"gt": gt}, [reply])["wer"] for gt, reply in pairs], None)


@pytest.mark.parametrize(
    ("gt", "reply"),
    [
        # Every scoring word, no "AH": scored 21.43 (3 deletions of 14) before the fix.
        (DEV_16, "I see lots of people have drones here, Maverick as well."),
        # Fillers in the reply only are dropped too, so they are not insertions; the scorer splits "uh-huh" at the hyphen.
        (DEV_3, "ah and look at the percentage of eh reports uh-huh"),
        # The filler sat between number words: "ONE AH ONE ONE" must read as "one one one", like the reply.
        (DEV_6295, "Any one one one vacancy that that comes to mind is for the policy researcher position at DeepMind. So they're currently hiring for for someone to specifically look at A I policy."),
    ],
)
def test_fillers_are_dropped_from_reference_and_reply(gt, reply):
    assert _wer((gt, reply)) == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        # Models write punctuated text; the references lost their fillers, so a filler with punctuation attached is dropped too.
        "Say ah.",
        "Say, ah!",
        'Say, "ah."',
        "Say ah?",
        "Ah, say",
        "Say Ah;",
    ],
)
def test_a_reply_filler_with_punctuation_is_dropped(reply):
    assert _wer(("SAY AH <PERIOD>", reply)) == 0.0


def test_punctuated_fillers_in_a_longer_reply_are_dropped():
    assert _wer(("OOF <COMMA> THAT HURT <PERIOD>", "Oof, that hurt.")) == 0.0
    assert _wer(("HUH <QUESTIONMARK> WHAT <QUESTIONMARK>", "Huh? What?")) == 0.0
    assert _wer(("HA HA HA THAT IS FUNNY <PERIOD>", "Ha ha ha, that is funny.")) == 0.0


def test_a_punctuated_filler_does_not_hide_a_scoring_word():
    # Only the filler goes; "AHEAD." stays a scoring word.
    assert _wer(("SAY AH <PERIOD>", "Say ahead.")) == 100.0
    assert _wer(("GO AHEAD <PERIOD>", "Go ah, ahead.")) == 0.0
    assert _wer(("GO AHEAD <PERIOD>", "Go.")) == 50.0


def test_words_that_contain_a_filler_are_still_scored():
    # Whole-token match only: "UHURU", "UMBRELLA" and "AHEAD" are scoring words.
    assert _wer(("UHURU UMBRELLA AHEAD <PERIOD>", "uhuru umbrella ahead")) == 0.0
    assert _wer(("UHURU UMBRELLA AHEAD <PERIOD>", "ah um eh")) == 100.0


@pytest.mark.parametrize(
    ("reply", "errors"),
    [
        # The official scorer keeps "ER/ICU" whole; filtering after the normaliser split it and
        # dropped "er", so the inserted word was not charged (0.0 instead of main's 1/29).
        ("normally these patients would be in the ER/ICU upstairs but all of those beds are full we created an additional ten beds outside of ICU those are all full", 1),
        # "ER'S" is kept too; the normaliser then reads it as "er is" (2 errors, as on main), not just "is".
        ("normally these patients would be in the ER'S upstairs but all of those beds are full we created an additional ten beds outside of ICU those are all full", 2),
    ],
)
def test_a_filler_inside_a_longer_token_is_still_charged(reply, errors):
    assert _wer((TEST_19487, reply)) == pytest.approx(100 * errors / 29)


def test_a_batch_whose_first_reference_is_only_a_filler_still_aggregates():
    # `--offset 889 --limit 2` on gigaspeech_dev: row 889 is empty once "AH" is dropped.
    reply_890 = "So I think if if based on reading those sorts of things, this is clearly something you're interested in, then the obvious next step is just to get in touch with people who are working on these issues and and ask and you know indicate what your interests are."
    assert _wer((DEV_889, "ah"), (DEV_890, reply_890)) == 0.0


def test_a_reply_without_fillers_scores_as_before():
    # Dev row 3 has no fillers: an exact reply stays 0.0 and one wrong word of seven stays 1/7.
    assert _wer((DEV_3, "And look at the percentage of reports.")) == 0.0
    assert _wer((DEV_3, "And look at the percentage of records.")) == pytest.approx(100 / 7)


def test_librispeech_still_scores_fillers():
    # The filler rule is GigaSpeech's only; LibriSpeech keeps its own scoring.
    assert librispeech_compute_wer(["I SEE AH DRONES"], ["i see drones"], "en") == pytest.approx(0.25)


@pytest.mark.parametrize("compute_wer", [librispeech_compute_wer, tedlium_compute_wer])
def test_other_asr_tasks_keep_their_scores_and_accept_an_empty_first_reference(compute_wer):
    # The shared debug print no longer indexes an empty first reference; the scores are those of main.
    assert compute_wer(["I SEE AH DRONES", "MORE TEXT HERE"], ["i see drones", "more text"], "en") == pytest.approx(2 / 7)
    assert compute_wer(["", "I SEE AH DRONES"], ["thank you", "i see drones"], "en") == pytest.approx(3 / 4)
