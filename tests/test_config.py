import json
from pathlib import Path

import pytest

from server.config import ConfigError, Settings
from server.farm import ProfileError, load_profile, parse_profile


def test_defaults_are_valid() -> None:
    s = Settings.from_env({})
    assert s.data_source == "demo" and s.llm_model == "qwen3.5:4b-text"
    assert s.piper_voice.is_absolute()


@pytest.mark.parametrize(
    "env",
    [
        {"DATA_SOURCE": "chain"},  # needs RPC_URL and CONTRACT_ADDRESS
        {"LLM_BACKEND": "magic"},
        {"VOICE_GENDER": "robot"},
        {"SPEECH_RATE": "5"},
        {"NUM_CTX": "abc"},
        {"WHISPER_DEVICE": "tpu"},
        {"TTS_DEVICE": "npu"},
        {"TTS_GPU_MEM_MB": "64"},
    ],
)
def test_invalid_settings(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        Settings.from_env(env)


def test_profile_validation(tmp_path: Path) -> None:
    good = {"farmer_name": "सीता", "fields": [
        {"field_id": "F1", "name_hi": "खेत", "baseline": {"n": 1, "p": 1, "k": 1}}]}  # fmt: skip
    assert parse_profile(good).farmer_name == "सीता"
    with pytest.raises(ProfileError, match="baseline"):
        parse_profile({"farmer_name": "x", "fields": [
            {"field_id": "F1", "name_hi": "खेत", "baseline": {"n": 1}}]})  # fmt: skip
    with pytest.raises(ProfileError, match="unique"):
        parse_profile({**good, "fields": good["fields"] * 2})
    path = tmp_path / "p.json"
    path.write_text("{oops")
    with pytest.raises(ProfileError, match="not valid JSON"):
        load_profile(path)
    path.write_text(json.dumps(good))
    assert load_profile(path).fields[0].field_id == "F1"


def test_whisper_model_paths_resolve_from_project_folder() -> None:
    s = Settings.from_env({"WHISPER_MODEL": "models/whisper/x"})
    assert Path(s.whisper_model).is_absolute()
    assert Settings.from_env({"WHISPER_MODEL": "small"}).whisper_model == "small"


def test_vocabulary_hint_lists_farm_words() -> None:
    from server.main import vocabulary_hint

    root = Path(__file__).resolve().parent.parent
    hint = vocabulary_hint(load_profile(root / "config" / "farm_profile.json"))
    assert "मूंगफली" in hint and "धीरे बोलो" in hint and "पोटैशियम" in hint


def test_voice_gpu_settings_keep_memory_small() -> None:
    from server.tts import cuda_session_options

    options = cuda_session_options(768)
    assert options["gpu_mem_limit"] == str(768 * 1024 * 1024)
    assert options["arena_extend_strategy"] == "kSameAsRequested"
    assert options["cudnn_conv_algo_search"] == "HEURISTIC"
    assert options["cudnn_conv_use_max_workspace"] == "0"
    s = Settings.from_env({})
    assert s.tts_device == "auto" and s.tts_gpu_mem_mb == 768


def test_localhost_becomes_ipv4_for_the_model_url() -> None:
    assert Settings.from_env({}).llm_base_url == "http://127.0.0.1:11436"
    s = Settings.from_env({"LLM_BASE_URL": "http://localhost:11436/"})
    assert s.llm_base_url == "http://127.0.0.1:11436"
    remote = Settings.from_env({"LLM_BASE_URL": "https://localhost.example.com/v1"})
    assert remote.llm_base_url == "https://localhost.example.com/v1"
