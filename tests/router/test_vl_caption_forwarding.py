"""Regression: the user's caption must reach the VL call, not only the text stage."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from bot.router import Router


def _make_router() -> Router:
    router = object.__new__(Router)
    router.logger = MagicMock()
    router._get_system_prompt = lambda key, default=None: "GENERIC VL PROMPT" if key == "vl_prompt" else (default or "")
    return router


@pytest.mark.asyncio
async def test_user_caption_is_forwarded_to_vl_prompt(monkeypatch) -> None:
    import bot.brain as brain_mod
    import bot.see as see_mod

    vl_prompts: list[str] = []
    text_inputs: list[str] = []

    async def fake_see_infer(image_path, prompt=None, model_override=None):
        vl_prompts.append(prompt)
        return SimpleNamespace(content="a pint glass shattering; headline reads 'ANDY BURNHAM TO BAN ...'", error=None)

    async def fake_brain_infer(text_input, context=None, **_kwargs):
        text_inputs.append(text_input)
        return "ok"

    monkeypatch.setattr(see_mod, "see_infer", fake_see_infer)
    monkeypatch.setattr(brain_mod, "brain_infer", fake_brain_infer)

    router = _make_router()
    await router._unified_vl_to_text_pipeline(["/tmp/x.jpg"], "what does the headline say?", "what does the headline say?")

    assert vl_prompts, "VL was never called"
    assert "what does the headline say?" in vl_prompts[0]
    assert "GENERIC VL PROMPT" in vl_prompts[0]
    assert "User message: what does the headline say?" in text_inputs[0]


@pytest.mark.asyncio
async def test_no_caption_keeps_generic_vl_prompt(monkeypatch) -> None:
    import bot.brain as brain_mod
    import bot.see as see_mod

    vl_prompts: list[str] = []

    async def fake_see_infer(image_path, prompt=None, model_override=None):
        vl_prompts.append(prompt)
        return SimpleNamespace(content="a cat", error=None)

    async def fake_brain_infer(text_input, context=None, **_kwargs):
        return "ok"

    monkeypatch.setattr(see_mod, "see_infer", fake_see_infer)
    monkeypatch.setattr(brain_mod, "brain_infer", fake_brain_infer)

    router = _make_router()
    await router._unified_vl_to_text_pipeline(["/tmp/x.jpg"], "", "Thoughts?")

    assert vl_prompts == ["GENERIC VL PROMPT"]


def test_tweet_intent_still_forwards_caption() -> None:
    """A tweet screenshot caption is usually the request to read the post. [REH][IV]"""
    prompt = Router._vl_prompt_with_caption("BASE", "what does the post say?", "tweet")
    assert "what does the post say?" in prompt


def test_perception_prompt_leads_with_text_transcription() -> None:
    prompt = Router._perception_vl_prompt("this true nigga")
    assert prompt.startswith("PERCEPTION MODE - TEXT FIRST.")
    assert "transcribe the main body text in full" in prompt
    assert "this true nigga" in prompt


@pytest.mark.asyncio
async def test_perception_notes_keep_full_transcription(monkeypatch) -> None:
    """Silent perception must send a transcription prompt, not the bare caption.

    The old flow passed the Discord caption as the whole VL user prompt and
    then kept only the first five lines, so a tweet screenshot lost its body.
    """
    import bot.modality as modality_mod
    import bot.router as router_mod
    from bot.utils import file_utils

    captured: dict[str, str] = {}
    body = "Body line that must survive perception sanitization."

    async def fake_download(url, path):
        with open(path, "wb") as handle:
            handle.write(b"\xff\xd8\xff\xd9")
        return True

    async def fake_see_infer(image_path, prompt=None, model_override=None):
        captured["prompt"] = prompt or ""
        return SimpleNamespace(
            content="\n".join(
                [
                    "Header line one.",
                    "Header line two.",
                    "Header line three.",
                    "Header line four.",
                    "Header line five.",
                    body,
                ]
            ),
            error=None,
        )

    monkeypatch.setattr(modality_mod, "collect_image_urls_from_message", lambda _msg: ["https://example.com/x.jpg"])
    monkeypatch.setattr(file_utils, "download_robust_image", fake_download)
    monkeypatch.setattr(router_mod, "see_infer", fake_see_infer)

    router = _make_router()
    router.config = {
        "VL_NOTES_TIMEOUT_S": 5.0,
        "VL_NOTES_MAX_CHARS": 2000,
        "VL_STRIP_REASONING": True,
    }
    message = SimpleNamespace(reference=None)

    notes, reason = await router._run_perception_notes(message, "this true nigga")

    assert reason is None
    assert "transcribe the main body text in full" in captured["prompt"]
    assert "this true nigga" in captured["prompt"]
    assert body in notes
