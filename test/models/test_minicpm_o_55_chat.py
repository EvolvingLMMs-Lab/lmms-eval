import inspect
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

from lmms_eval.api.model import lmms
from lmms_eval.models import get_model, get_model_manifest
from lmms_eval.models.chat.minicpm_o_55 import MiniCPM_O_55Chat
from lmms_eval.models.simple.minicpm_o_55 import MiniCPM_O_55
from lmms_eval.protocol import ChatMessages


class _RecordingModel:
    def __init__(self, response="answer", fail=False):
        self.calls = []
        self.response = response
        self.fail = fail

    def chat(self, **kwargs):
        if self.fail:
            raise RuntimeError("chat failed")
        self.calls.append(kwargs)
        return self.response


def _wrapper(cls, model, **overrides):
    wrapper = cls.__new__(cls)
    lmms.__init__(wrapper)
    wrapper._model = model
    wrapper._tokenizer = NS(encode=lambda text: text.split(), decode=lambda _ids: "</s>", eos_token_id=0)
    wrapper._config = NS(max_position_embeddings=32768)
    wrapper._max_length = 32768
    wrapper.batch_size_per_gpu = 1
    wrapper.system_prompt = None
    wrapper.init_vision = True
    wrapper.init_audio = True
    wrapper.init_tts = False
    wrapper.generate_audio = False
    wrapper.enable_thinking = False
    wrapper.use_tts_template = False
    wrapper.max_slice_nums = None
    wrapper.max_inp_length = 32768
    wrapper.stack_frames = 1
    wrapper.use_ffmpeg = False
    wrapper.use_audio_in_video = True
    for key, value in overrides.items():
        setattr(wrapper, key, value)
    return wrapper


def _request(gen_kwargs, visual=None, multi_round_callback=None, doc_id=0):
    if multi_round_callback is not None:
        args = ("initial context", gen_kwargs, lambda _doc: visual, multi_round_callback, doc_id, "task", "test")
    else:
        args = ("question", gen_kwargs, lambda _doc: visual, doc_id, "task", "test")
    return NS(args=args)


class TestMiniCPMO55Registration:
    def test_registry_resolves_chat_by_default_and_simple_when_forced(self):
        manifest = get_model_manifest("minicpm_o_55")
        assert manifest.simple_class_path == "lmms_eval.models.simple.minicpm_o_55.MiniCPM_O_55"
        assert manifest.chat_class_path == "lmms_eval.models.chat.minicpm_o_55.MiniCPM_O_55Chat"
        assert get_model("minicpm_o_55") is MiniCPM_O_55Chat
        assert get_model("minicpm_o_55", force_simple=True) is MiniCPM_O_55

    def test_message_task_maps_audio_decoder_and_audio_dict(self):
        from lmms_eval.api.task import ConfigurableMessagesTask

        class AudioDecoder:
            pass

        audio = {"array": np.zeros(8, dtype=np.float32), "sampling_rate": 16000}
        assert ConfigurableMessagesTask._visual_to_content(audio)["type"] == "audio"
        assert ConfigurableMessagesTask._visual_to_content(AudioDecoder())["type"] == "audio"
        assert ConfigurableMessagesTask._visual_to_content({"type": "audio", "url": "a.wav"}) == {"type": "audio", "url": "a.wav"}

    def test_defaults_target_minicpm_o_5_5(self):
        params = inspect.signature(MiniCPM_O_55.__init__).parameters
        assert params["pretrained"].default == "openbmb/MiniCPM-o-5_5"
        assert params["device_map"].default == "cuda"
        assert params["init_vision"].default is True
        assert params["init_audio"].default is True
        assert params["init_tts"].default is False
        assert params["enable_thinking"].default is False
        assert params["max_inp_length"].default == 32768


class TestMiniCPMO55Media:
    def test_images_and_audio_keep_order(self):
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel())
        image = Image.new("RGB", (8, 8), "red")
        audio = {"array": np.zeros(160, dtype=np.float32), "sampling_rate": 16000}
        content, has_audio, has_video = wrapper.build_media_content([audio, image])
        assert has_audio is True
        assert has_video is False
        assert isinstance(content[0], np.ndarray)
        assert content[0].dtype == np.float32
        assert isinstance(content[1], Image.Image)

    def test_video_interleaves_frames_and_audio_and_pairs_short_side(self, monkeypatch):
        frames = [Image.new("RGB", (4, 4), (i, 0, 0)) for i in range(2)]
        audios = [np.full(16000, 0.1, dtype=np.float32) for _ in range(3)]
        loader = lambda path, **kwargs: (frames, audios, None)  # noqa: E731
        monkeypatch.setattr("lmms_eval.models.simple.minicpm_o_55._load_minicpmo_utils", lambda: loader)
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel())
        content, has_audio, has_video = wrapper.build_media_content(["clip.mp4"])
        assert has_audio and has_video
        assert len(content) == 4
        assert isinstance(content[0], Image.Image) and isinstance(content[1], np.ndarray)
        assert isinstance(content[2], Image.Image) and isinstance(content[3], np.ndarray)

    def test_silent_video_stays_frames_only(self, monkeypatch):
        frames = [Image.new("RGB", (4, 4), (i, 0, 0)) for i in range(2)]
        loader = lambda path, **kwargs: (frames, None, None)  # noqa: E731
        monkeypatch.setattr("lmms_eval.models.simple.minicpm_o_55._load_minicpmo_utils", lambda: loader)
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel())
        content, has_audio, has_video = wrapper.build_media_content(["silent.mp4"])
        assert has_video is True
        assert has_audio is False
        assert len(content) == 2

    def test_audio_file_path_is_loaded_when_init_audio(self, monkeypatch):
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel())
        monkeypatch.setattr(wrapper, "_load_audio", lambda path: np.zeros(160, dtype=np.float32))
        content, has_audio, _ = wrapper.build_media_content(["sample.wav"])
        assert has_audio is True
        assert len(content) == 1
        assert isinstance(content[0], np.ndarray)

    def test_audio_decoder_samples_data_attribute_is_supported(self):
        class AudioDecoder:
            def get_all_samples(self):
                return NS(data=np.zeros((1, 160), dtype=np.float32), sample_rate=16000)

        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel())
        content, has_audio, _ = wrapper.build_media_content([AudioDecoder()])
        assert has_audio is True
        assert content[0].shape == (160,)

    def test_audio_is_skipped_when_init_audio_false(self):
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel(), init_audio=False)
        content, has_audio, _ = wrapper.build_media_content([{"array": np.zeros(8), "sampling_rate": 16000}])
        assert content == []
        assert has_audio is False


class TestMiniCPMO55Chat:
    def test_chat_preserves_multi_turn_roles_and_interleaved_media(self):
        model = _RecordingModel("answer")
        wrapper = _wrapper(MiniCPM_O_55Chat, model)
        image = Image.new("RGB", (8, 8), "blue")
        audio = {"array": np.zeros(160, dtype=np.float32), "sampling_rate": 16000}
        messages = ChatMessages(
            messages=[
                {"role": "user", "content": [{"type": "image", "url": image}, {"type": "text", "text": "first"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
                {"role": "user", "content": [{"type": "audio", "url": audio}, {"type": "text", "text": "second"}]},
            ]
        )
        answer = wrapper._infer_one(messages, {"max_new_tokens": 8, "temperature": 0, "do_sample": False})
        assert answer == "answer"
        call = model.calls[0]
        msgs = call["msgs"]
        assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
        assert isinstance(msgs[0]["content"][0], Image.Image)
        assert msgs[0]["content"][1] == "first"
        assert msgs[1]["content"] == "reply"
        assert isinstance(msgs[2]["content"][0], np.ndarray)
        assert msgs[2]["content"][1] == "second"
        assert call["omni_mode"] is True
        assert call["use_tts_template"] is True
        assert call["max_slice_nums"] == 1
        assert call["max_inp_length"] == 32768
        assert call["enable_thinking"] is False
        assert call["do_sample"] is False

    def test_chat_strips_unpaired_image_markers_from_text(self):
        model = _RecordingModel("answer")
        wrapper = _wrapper(MiniCPM_O_55Chat, model)
        image = Image.new("RGB", (8, 8), "purple")
        messages = ChatMessages(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "url": image},
                        {"type": "text", "text": "<image> describe <image> this <image> image"},
                    ],
                }
            ]
        )
        wrapper._infer_one(messages, {"max_new_tokens": 8})
        payload = model.calls[0]["msgs"][0]["content"]
        assert isinstance(payload[0], Image.Image)
        assert "<image>" not in payload[1]
        assert "</image>" not in payload[1]

    def test_simple_request_strips_image_markers(self):
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel())
        image = Image.new("RGB", (8, 8), "orange")
        msgs, _, _ = wrapper._messages_for_simple_request([image], "<image> what is shown <image>")
        assert isinstance(msgs[0]["content"][0], Image.Image)
        assert msgs[0]["content"][1] == " what is shown "

    def test_tools_are_forwarded_and_thinking_obeys_gen_kwargs(self):
        model = _RecordingModel("answer")
        wrapper = _wrapper(MiniCPM_O_55Chat, model)
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
        messages = ChatMessages(messages=[{"role": "user", "content": [{"type": "text", "text": "weather?"}]}])
        wrapper._infer_one(messages, {"max_new_tokens": 32, "enable_thinking": True, "tools": tools})
        call = model.calls[0]
        assert call["tools"] == tools
        assert call["enable_thinking"] is True
        assert "omni_mode" not in call


class TestMiniCPMO55Generation:
    def test_generate_until_truncates_and_passes_media(self):
        model = _RecordingModel("yes<stop>trailing")
        wrapper = _wrapper(MiniCPM_O_55, model)
        wrapper.task_dict = {"task": {"test": {0: {}}}}
        image = Image.new("RGB", (8, 8), "green")
        out = wrapper.generate_until([_request({"max_new_tokens": 8, "until": ["<stop>"]}, visual=[image])])
        assert out == ["yes"]
        call = model.calls[0]
        assert isinstance(call["msgs"][0]["content"][0], Image.Image)
        assert call["msgs"][0]["content"][1] == "question"
        assert call["max_new_tokens"] == 8

    def test_generate_until_errors_can_raise_or_return_empty(self):
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel(fail=True))
        wrapper.task_dict = {"task": {"test": {0: {}, 1: {}}}}
        assert wrapper.generate_until([_request({"max_new_tokens": 8}, doc_id=0)]) == [""]
        try:
            wrapper.generate_until([_request({"max_new_tokens": 8, "raise_on_error": True}, doc_id=1)])
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError")

    def test_generate_until_multi_round_runs_until_terminal(self):
        answers = iter(["round0 answer", "round1 answer"])

        class _MultiRoundModel(_RecordingModel):
            def chat(self, **kwargs):
                self.calls.append(kwargs)
                return next(answers)

        model = _MultiRoundModel()
        wrapper = _wrapper(MiniCPM_O_55, model)
        doc = {"id": "doc0"}
        wrapper.task_dict = {"task": {"test": {0: doc}}}
        seen = []

        def doc_to_text(doc, previous_output=None, round_idx=None, previous_round_info=None):
            seen.append((round_idx, list(previous_output or [])))
            if round_idx == 1:
                return [], "second prompt " + previous_output[-1], False, previous_output, {"state": 1}
            return None, None, True, previous_output, None

        out = wrapper.generate_until_multi_round([_request({"max_new_tokens": 8}, visual=[], multi_round_callback=doc_to_text)])
        assert out == [["round0 answer", "round1 answer"]]
        assert seen == [(1, ["round0 answer"]), (2, ["round0 answer", "round1 answer"])]
        context = model.calls[1]["msgs"][0]["content"][-1]
        assert context == "second prompt round0 answer"

    def test_build_chat_kwargs_video_uses_single_slice_and_limits(self):
        wrapper = _wrapper(MiniCPM_O_55, _RecordingModel())
        kwargs = wrapper._build_chat_kwargs(
            [{"role": "user", "content": ["q"]}],
            {"max_new_tokens": 16, "temperature": 0.2, "top_p": 0.9},
            has_audio=False,
            has_video=True,
        )
        assert kwargs["do_sample"] is True
        assert kwargs["temperature"] == 0.2
        assert kwargs["top_p"] == 0.9
        assert kwargs["max_slice_nums"] == 1
        assert kwargs["max_inp_length"] == 32768
        assert "omni_mode" not in kwargs

    def test_chat_generate_until_multi_round_uses_doc_to_messages_round_protocol(self):
        from lmms_eval.api.instance import Instance

        answers = iter(["first chat answer", "second chat answer"])

        class _MultiRoundModel(_RecordingModel):
            def chat(self, **kwargs):
                self.calls.append(kwargs)
                return next(answers)

        model = _MultiRoundModel()
        wrapper = _wrapper(MiniCPM_O_55Chat, model)
        doc = {"id": "doc0"}
        wrapper.task_dict = {"task": {"test": {0: doc}}}
        rounds = []

        def doc_to_messages(doc, round_idx=None, previous_output=None, previous_round_info=None):
            rounds.append((round_idx, list(previous_output or [])))
            if round_idx is None:
                return [{"role": "user", "content": [{"type": "text", "text": "initial"}]}]
            if round_idx == 1:
                return [{"role": "user", "content": [{"type": "text", "text": "second " + previous_output[-1]}]}], False, previous_output, None
            return None, True, previous_output, None

        request = Instance(
            request_type="generate_until_multi_round",
            arguments=("ctx", doc_to_messages, {"max_new_tokens": 8}, 0, "task", "test"),
            idx=0,
            metadata={"task": "task", "doc_id": 0, "repeats": 1},
        )
        out = wrapper.generate_until_multi_round([request])
        assert out == [["first chat answer", "second chat answer"]]
        assert rounds == [(None, []), (1, ["first chat answer"]), (2, ["first chat answer", "second chat answer"])]
        assert model.calls[0]["msgs"][0]["content"] == "initial"
        assert model.calls[1]["msgs"][0]["content"] == "second first chat answer"
