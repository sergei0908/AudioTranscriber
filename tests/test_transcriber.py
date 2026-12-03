import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from app import transcriber


def test_transcribe_joins_trimmed_segments() -> None:
    model = Mock()
    segments = (
        SimpleNamespace(text=text)
        for text in ("  First sentence.\n", "\tSecond sentence. ")
    )
    model.transcribe.return_value = (segments, None)

    with patch.object(transcriber, "_get_model", return_value=model):
        result = transcriber.transcribe("recording.ogg", language="en")

    assert result == "First sentence. Second sentence."
    model.transcribe.assert_called_once_with(
        "recording.ogg", language="en", vad_filter=True
    )


def test_transcribe_returns_empty_text_when_no_segments_are_found() -> None:
    model = Mock()
    model.transcribe.return_value = (iter(()), None)

    with patch.object(transcriber, "_get_model", return_value=model):
        result = transcriber.transcribe("silence.ogg")

    assert result == ""
    model.transcribe.assert_called_once_with(
        "silence.ogg", language=None, vad_filter=True
    )


def test_transcribe_propagates_errors_from_lazy_segments() -> None:
    def segments() -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(text="Partial transcription.")
        raise RuntimeError("Audio decoding failed")

    model = Mock()
    model.transcribe.return_value = (segments(), None)

    with (
        patch.object(transcriber, "_get_model", return_value=model),
        pytest.raises(RuntimeError, match="Audio decoding failed"),
    ):
        transcriber.transcribe("broken.ogg")


def test_get_model_initializes_whisper_once() -> None:
    model_factory = Mock()
    fake_whisper = SimpleNamespace(WhisperModel=model_factory)
    transcriber._get_model.cache_clear()

    try:
        with (
            patch.dict(sys.modules, {"faster_whisper": fake_whisper}),
            patch.object(transcriber, "_add_cuda_dlls") as add_cuda_dlls,
        ):
            first = transcriber._get_model()
            second = transcriber._get_model()
    finally:
        transcriber._get_model.cache_clear()

    assert first is second is model_factory.return_value
    model_factory.assert_called_once_with(
        transcriber.MODEL_SIZE, device="cuda", compute_type="float16"
    )
    add_cuda_dlls.assert_called_once_with()


def test_add_cuda_dlls_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    cublas_root = Path("cublas_package")
    cudnn_root = Path("cudnn_package")
    cublas_bin = cublas_root / "cublas" / "bin"
    cudnn_bin = cudnn_root / "cudnn" / "bin"
    existing_dirs = {cublas_bin, cudnn_bin}
    fake_nvidia = SimpleNamespace(__path__=[str(cublas_root), str(cudnn_root)])
    fake_os = SimpleNamespace(
        add_dll_directory=Mock(), environ={"PATH": "original"}, pathsep=";"
    )
    monkeypatch.setitem(sys.modules, "nvidia", fake_nvidia)
    monkeypatch.setattr(transcriber, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(transcriber, "os", fake_os)

    with patch.object(
        Path, "is_dir", autospec=True, side_effect=existing_dirs.__contains__
    ):
        transcriber._add_cuda_dlls()

    assert fake_os.add_dll_directory.call_args_list == [
        call(str(cublas_bin)),
        call(str(cudnn_bin)),
    ]
    assert fake_os.environ["PATH"] == f"{cudnn_bin};{cublas_bin};original"
