"""Utils package with lazy submodule loading [PA].

Importing ``bot.utils.logging`` used to drag in ``httpx`` and ``aiohttp``
because this package star-imported ``external_api`` and ``file_utils`` at
module load. That added roughly 280 ms to every process start. Submodules now
load on first use; the public names stay available.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "download_file": "file_utils",
    "download_robust_image": "file_utils",
    "is_text_file": "file_utils",
    "external_screenshot": "external_api",
    "format_mentions": "mention_utils",
    "extract_user_ids_from_mentions": "mention_utils",
    "deduplicate_mentions_in_text": "mention_utils",
    "ensure_single_mention": "mention_utils",
}

__all__ = ["download_file", "is_text_file"]


def __getattr__(name: str) -> Any:
    """Load an exported helper from its submodule on first access."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value = getattr(import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value  # cache for later accesses
    return value


def __dir__() -> list[str]:
    """Keep dir() and tab completion working with the lazy exports."""
    return sorted(set(globals()) | set(_EXPORTS))
