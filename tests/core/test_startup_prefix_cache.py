"""Prefix construction is cached and still follows env changes [PA]."""

from types import SimpleNamespace

from bot.core.startup import _PREFIX_CACHE, get_prefix


class _Bot:
    def __init__(self, uid: int) -> None:
        self.user = SimpleNamespace(id=uid)


def test_get_prefix_is_cached_and_copies(monkeypatch) -> None:
    monkeypatch.setenv("BOT_PREFIX", "!,?")
    _PREFIX_CACHE.clear()
    bot = _Bot(42)
    message = SimpleNamespace(guild=None)

    first = get_prefix(bot, message)
    second = get_prefix(bot, message)

    assert first == second
    assert first is not second  # callers may mutate their own list
    assert first.count("<@42> !") == 1
    assert "!" in first and "?" in first
    assert len(_PREFIX_CACHE) == 1


def test_get_prefix_rebuilds_when_env_changes(monkeypatch) -> None:
    monkeypatch.setenv("BOT_PREFIX", "!")
    _PREFIX_CACHE.clear()
    bot = _Bot(42)
    message = SimpleNamespace(guild=None)

    before = get_prefix(bot, message)
    monkeypatch.setenv("BOT_PREFIX", "$")
    after = get_prefix(bot, message)

    assert "!" in before and "!" not in after
    assert "$" in after
    assert len(_PREFIX_CACHE) == 2
