"""Silent video URLs are handled without an error traceback [REH]."""

from types import SimpleNamespace

import pytest

import bot.router as router_mod
from bot.exceptions import NoAudioStreamError
from bot.router import Router


class _Logger:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.errors: list[str] = []

    def info(self, msg: str, *args, **kwargs) -> None:
        self.infos.append(msg)

    def warning(self, msg: str, *args, **kwargs) -> None:
        self.infos.append(msg)

    def error(self, msg: str, *args, **kwargs) -> None:
        self.errors.append(msg)


def _fake_self(notes: str | None) -> SimpleNamespace:
    async def still_notes(error, message) -> str | None:
        return notes

    return SimpleNamespace(logger=_Logger(), config={}, _silent_video_still_notes=still_notes)


@pytest.mark.asyncio
async def test_silent_video_uses_still_frame(monkeypatch) -> None:
    async def raise_no_audio(url: str) -> dict:
        raise NoAudioStreamError("No audio stream in media: en.mp4")

    monkeypatch.setattr(router_mod, "hear_infer_from_url", raise_no_audio)
    fake_self = _fake_self("Video still frame (visual context; the video has NO audio): a cat")
    classified = SimpleNamespace(content_type="video/mp4", filename="en.mp4")

    result = await Router._handle_video_file_url(fake_self, "https://example.com/en.mp4", classified, SimpleNamespace())

    assert "SILENT VIDEO" in result
    assert "a cat" in result
    assert fake_self.logger.errors == []
    assert any("no_audio" in name for name in fake_self.logger.infos)


@pytest.mark.asyncio
async def test_silent_video_without_still_is_a_plain_reply(monkeypatch) -> None:
    async def raise_no_audio(url: str) -> dict:
        raise NoAudioStreamError("No audio stream in media: en.mp4")

    monkeypatch.setattr(router_mod, "hear_infer_from_url", raise_no_audio)
    fake_self = _fake_self(None)
    classified = SimpleNamespace(content_type="video/mp4", filename="en.mp4")

    result = await Router._handle_video_file_url(fake_self, "https://example.com/en.mp4", classified, None)

    assert "no audio track" in result.lower()
    assert fake_self.logger.errors == []
