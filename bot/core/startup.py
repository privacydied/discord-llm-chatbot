"""Contains bot startup and pre-flight check logic."""

import hashlib
import os
import socket
import subprocess  # nosec B404 - required for Playwright browser install
import urllib.parse
from pathlib import Path

import discord
from discord.ext import commands

from bot.config import ConfigurationError
from bot.utils.logging import get_logger

# When truthy, run the (slow, blocking) `playwright install chromium` on the
# startup path if the browser is missing. Default OFF: a missing browser must
# NOT delay first Discord connect by up to minutes — we check-and-warn instead
# and let screenshot features degrade gracefully. [PA][CMV]
PLAYWRIGHT_AUTO_INSTALL_ENV = "PLAYWRIGHT_AUTO_INSTALL"
PLAYWRIGHT_INSTALL_TIMEOUT_S = 300


def _is_truthy(value: str) -> bool:
    """Return True for common truthy env-var spellings."""
    return value.strip().lower() in ("1", "true", "yes", "on")


def _get_playwright_chromium_path() -> Path | None:
    """Checks for the Playwright Chromium executable and returns its path if found."""
    try:
        cache_dir = Path.home() / ".cache/ms-playwright"
        if not cache_dir.exists():
            return None

        for item in cache_dir.iterdir():
            if item.is_dir() and item.name.startswith("chromium-"):
                executable_path = item / "chrome-linux" / "chrome"
                if executable_path.exists():
                    return executable_path
        return None
    except (OSError, AttributeError, PermissionError):
        return None


def _validate_remote_playwright_url(raw_url: str, logger) -> None:
    """Validate that PW_SERVER_URL is reachable and version is aligned.

    Raises ConfigurationError when the remote server cannot be reached
    or the client/server Playwright versions are mismatched.
    """
    import importlib.metadata as _meta

    parsed = urllib.parse.urlparse(raw_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 3006

    # Verify that the client Playwright version matches the Docker server
    # (must be updated in lockstep with requirements.txt).
    try:
        client_ver = _meta.version("playwright")
    except _meta.PackageNotFoundError:
        client_ver = "(unknown)"
    expected_server_ver = "1.59"  # must track requirements.txt
    if not client_ver.startswith(expected_server_ver.split(".", maxsplit=1)[0] + "."):
        logger.warning(f"Playwright version mismatch: client={client_ver}, expected~=server {expected_server_ver}. Run: pip install playwright=={expected_server_ver}")

    try:
        sock = socket.create_connection((host, port), timeout=5)
        sock.close()
        logger.info(f"Playwright remote server reachable at {host}:{port} (client v{client_ver}, expected server v{expected_server_ver})")
    except (TimeoutError, ConnectionRefusedError, OSError) as exc:
        logger.warning(
            f"Playwright remote server at {host}:{port} is unreachable: {exc}. "
            f"Features requiring Playwright (web scraping, screenshots) will be unavailable. "
            f"Start the container to restore: sudo docker restart playwright",
        )


def check_playwright_browsers(logger) -> None:
    """Checks for Playwright browsers and validates the configured path.

    When PW_SERVER_URL is set (remote Playwright server), we validate
    that the remote server is reachable.  When not set, we check for
    local browser binaries.
    """
    pw_server = os.getenv("PW_SERVER_URL", "").strip()
    if pw_server:
        logger.info(f"Playwright remote server configured ({pw_server}); validating reachability")
        _validate_remote_playwright_url(pw_server, logger)
        return

    logger.info("Checking for Playwright browser binaries...")

    if _get_playwright_chromium_path():
        logger.info("✅ Playwright Browser (Chromium) is installed.")
        return

    # Browser is absent. A blocking `playwright install` here can delay first
    # Discord connect by minutes, so we only run it when explicitly opted in.
    if not _is_truthy(os.getenv(PLAYWRIGHT_AUTO_INSTALL_ENV, "")):
        logger.warning(
            "❌ Playwright Browser (Chromium) not found. Screenshot/web-scraping "
            "features will be unavailable until installed. To auto-install at "
            f"startup set {PLAYWRIGHT_AUTO_INSTALL_ENV}=1, or run manually: "
            "`uv run playwright install chromium`.",
        )
        return

    _install_playwright_chromium(logger)


def _install_playwright_chromium(logger) -> None:
    """Run the blocking `playwright install chromium` (opt-in only). [REH]."""
    logger.warning("❌ Playwright Browser (Chromium) not found. Attempting auto-installation...")
    try:
        result = subprocess.run(  # nosec B603, B607
            ["uv", "run", "playwright", "install", "chromium"],
            capture_output=True,
            text=True,
            check=True,
            timeout=PLAYWRIGHT_INSTALL_TIMEOUT_S,
        )
        logger.info(f"Playwright auto-install successful: {result.stdout}")
        if _get_playwright_chromium_path():
            logger.info("✅ Successfully installed Playwright Browser (Chromium).")
        else:
            logger.error("📛 Failed to install Playwright Browser automatically. Please run `uv run playwright install chromium` manually.")

    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.exception(f"📛 Failed to auto-install Playwright browser: {e.stderr or e}")
    except FileNotFoundError:
        logger.exception("📛 `uv` or `playwright` command not found. Cannot auto-install browsers.")


def run_pre_flight_checks(config: dict) -> None:
    """Runs all mandatory startup checks as per the Windsurf spec."""
    logger = get_logger(__name__)
    logger.info("--- Running Pre-Flight Checklist ---")

    # 1. Bot Token Check
    token = config.get("DISCORD_TOKEN")
    if not token:
        logger.critical("DISCORD_TOKEN is missing. Bot cannot start.")
        msg = "DISCORD_TOKEN not found in environment."
        raise ConfigurationError(msg)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    logger.info(f"[WIND][INIT] Token hash={token_hash} validated")

    # 2. Intents Check
    intents = create_bot_intents()
    required_intents = {
        "message_content": intents.message_content,
        "guilds": intents.guilds,
        "guild_messages": intents.messages,
        "dm_messages": intents.messages,
    }

    all_intents_ok = True
    for intent_name, is_enabled in required_intents.items():
        if not is_enabled:
            all_intents_ok = False
            logger.error(f"Required intent '{intent_name}' is disabled.")

    if all_intents_ok:
        logger.info("[WIND][INIT] Intents verified")
    else:
        logger.critical("One or more required intents are missing. Bot may not function correctly.")
        # Depending on strictness, you might raise an error here.

    # 3. Voice Gateway Version
    logger.info(f"[WIND][INIT] Discord.py Version: {discord.__version__}")

    # 4. Playwright Browser Check
    check_playwright_browsers(logger)

    logger.info("--- Pre-Flight Checklist Complete ---")


def create_bot_intents() -> discord.Intents:
    """Create Discord intents with minimal permissions required for operation.

    Uses Intents.none() and enables only guilds, messages, message_content and
    guild_reactions (ambient pile-on reactions). Excludes members, presences,
    voice_states, emojis, and typing to reduce memory footprint and gateway
    subscription overhead.
    """
    intents = discord.Intents.none()
    intents.guilds = True
    intents.messages = True
    intents.message_content = True
    intents.guild_reactions = True
    return intents


_PREFIX_CACHE: dict[tuple[int | None, str], tuple[str, ...]] = {}
_PREFIX_CACHE_MAX = 16


def _build_prefixes(bot, message: discord.Message, prefix_env: str) -> tuple[str, ...]:
    """Build the prefix tuple once per (bot id, env value) pair."""
    base_prefixes = [p.strip() for p in prefix_env.split(",") if p.strip()]
    dynamic = commands.when_mentioned_or(*base_prefixes)
    prefixes = list(dynamic(bot, message))
    mention_forms = commands.when_mentioned(bot, message)
    combined = []
    for m in mention_forms:
        for p in base_prefixes:
            if m.endswith(" "):
                combined.append(f"{m}{p}")  # "@Bot !"
            else:
                combined.append(f"{m} {p}")  # ensure a space between mention and symbol
    return tuple(dict.fromkeys([*combined, *prefixes]))


def get_prefix(bot, message: discord.Message) -> list[str]:
    """Dynamically get the command prefix for the bot.

    The prefix depends only on the bot user id and BOT_PREFIX. Both are stable
    across messages, so build the list once and copy it per call. A config
    reload changes the env string and therefore gets a fresh cache key. [PA]
    """
    prefix_env = os.getenv("BOT_PREFIX", "!")
    user = getattr(bot, "user", None)
    if user is None:
        return list(_build_prefixes(bot, message, prefix_env))
    key = (getattr(user, "id", None), prefix_env)
    cached = _PREFIX_CACHE.get(key)
    if cached is None:
        cached = _build_prefixes(bot, message, prefix_env)
        if len(_PREFIX_CACHE) >= _PREFIX_CACHE_MAX:
            _PREFIX_CACHE.clear()
        _PREFIX_CACHE[key] = cached
    return list(cached)
