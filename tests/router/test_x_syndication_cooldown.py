"""Transient X syndication errors get a short cooldown [PA][REH]."""

from types import SimpleNamespace

from bot.router import (
    SYNDICATION_ERROR_COOLDOWN_S,
    Router,
)


def _fake() -> SimpleNamespace:
    return SimpleNamespace(_syn_error_until={})


def test_cooldown_blocks_then_expires() -> None:
    fake = _fake()
    Router._note_syndication_error(fake, "tweet-1", 100.0)

    assert Router._syndication_in_error_cooldown(fake, "tweet-1", 100.0 + 1) is True
    assert Router._syndication_in_error_cooldown(fake, "tweet-1", 100.0 + SYNDICATION_ERROR_COOLDOWN_S + 1) is False
    assert fake._syn_error_until == {}


def test_skip_generic_fallback_when_both_fast_paths_miss() -> None:
    fake = SimpleNamespace(config={})
    assert Router._skip_x_generic_fallback(fake, "123", None, None) is True
    assert Router._skip_x_generic_fallback(fake, "123", {"text": "hi"}, None) is False
    assert Router._skip_x_generic_fallback(fake, "123", None, object()) is False
    assert Router._skip_x_generic_fallback(fake, None, None, None) is False


def test_skip_generic_fallback_can_be_disabled() -> None:
    fake = SimpleNamespace(config={"X_SKIP_GENERIC_ON_SYNDICATION_MISS": False})
    assert Router._skip_x_generic_fallback(fake, "123", None, None) is False


def test_cooldown_is_per_tweet_and_bounded() -> None:
    fake = _fake()
    Router._note_syndication_error(fake, "a", 100.0)
    Router._note_syndication_error(fake, "b", 100.0)

    assert Router._syndication_in_error_cooldown(fake, "a", 101.0) is True
    assert Router._syndication_in_error_cooldown(fake, "b", 101.0) is True
    assert Router._syndication_in_error_cooldown(fake, "c", 101.0) is False
