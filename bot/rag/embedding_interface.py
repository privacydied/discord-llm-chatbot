"""Abstract interface for embedding models with pluggable implementations."""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bot.utils.logging import get_logger

if TYPE_CHECKING:
    import numpy as np

logger = get_logger(__name__)

# Global state to prevent spam logging
_rag_misconfig_warned = False
_rag_legacy_mode = False

# Global async lock and cache for SentenceTransformer models to prevent race conditions
_model_locks: dict[str, asyncio.Lock] = {}
_model_cache: dict[str, Any] = {}
_initialization_status: dict[str, bool] = {}

# Bounded LRU cache for single-text query embeddings [PA]. Identical query text
# (same model) otherwise re-runs the full transformer forward pass every call.
# Keyed on (model_name, exact stripped text) -- NOT lowercased, since some models
# are case-sensitive and lowercasing would change embedding semantics.
EMBED_CACHE_MAX = 2048
_embed_single_cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()


class EmbeddingInterface(ABC):
    """Abstract base class for embedding model implementations."""

    def __init__(self, model_name: str, normalize: bool = True) -> None:
        self.model_name = model_name
        self.normalize = normalize
        self.embedding_dim: int | None = None

    @abstractmethod
    async def encode(self, texts: str | list[str]) -> np.ndarray:
        """Encode text(s) into embedding vector(s).

        Args:
            texts: Single text string or list of text strings

        Returns:
            numpy array of shape (n_texts, embedding_dim)

        """

    @abstractmethod
    async def get_embedding_dimension(self) -> int:
        """Get the dimensionality of embeddings produced by this model."""

    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Apply L2 normalization to embeddings."""
        if not self.normalize:
            return embeddings

        # numpy is loaded only when an embedding is actually computed. It used
        # to be imported at module load, which added ~1 s to every bot start.
        import numpy as np

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms

    async def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text, backed by a bounded LRU cache [PA].

        Returns a copy of the cached vector so callers that mutate the array in
        place cannot corrupt the shared cache entry.
        """
        key = (self.model_name, text.strip())

        cached = _embed_single_cache.get(key)
        if cached is not None:
            _embed_single_cache.move_to_end(key)  # mark most-recently used
            return cached.copy()

        # Miss: compute (concurrent identical misses may both compute -- harmless,
        # the last write simply wins; the dict itself is never left inconsistent).
        result = await self.encode([text])
        vector = result[0]

        _embed_single_cache[key] = vector
        _embed_single_cache.move_to_end(key)
        while len(_embed_single_cache) > EMBED_CACHE_MAX:
            _embed_single_cache.popitem(last=False)  # evict least-recently used

        return vector.copy()


class SentenceTransformerEmbedding(EmbeddingInterface):
    """Sentence-transformers implementation of embedding interface."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        normalize: bool = True,
    ) -> None:
        super().__init__(model_name, normalize)
        self.model = None
        self._initialized = False

    async def _initialize(self) -> None:
        """Robust async initialization with caching and graceful fallback."""
        if self._initialized and self.model is not None:
            return

        global _model_locks, _model_cache, _initialization_status

        # Get or create async lock for this model
        if self.model_name not in _model_locks:
            _model_locks[self.model_name] = asyncio.Lock()

        async with _model_locks[self.model_name]:
            # Double-check after acquiring lock
            if self._initialized and self.model is not None:
                return

            # Check if model is already cached globally
            if self.model_name in _model_cache:
                logger.debug(f"📋 Using cached {self.model_name}")
                self.model = _model_cache[self.model_name]
                self.embedding_dim = self.model.get_sentence_embedding_dimension()
                self._initialized = True
                return

            try:
                await self._load_sentence_transformer()

                # Cache the loaded model globally
                _model_cache[self.model_name] = self.model
                _initialization_status[self.model_name] = True

            except ImportError as e:
                logger.exception(f"❌ sentence-transformers not installed: {e}")
                await self._handle_fallback("ImportError: sentence-transformers not available")
                raise
            except Exception as e:
                logger.exception(f"❌ Failed to initialize {self.model_name}: {e}")
                await self._handle_fallback(str(e))
                raise

    async def _load_sentence_transformer(self) -> None:
        """Load SentenceTransformer without blocking the event loop."""
        await asyncio.to_thread(self._load_sentence_transformer_sync)

    def _load_sentence_transformer_sync(self) -> None:
        """Synchronous loader that can safely import and initialize the model off-thread."""
        from sentence_transformers import SentenceTransformer

        # Check if model exists locally first
        local_path = self._get_local_model_path()

        if local_path and self._is_model_locally_cached(local_path):
            logger.info(f"📂 Loading {self.model_name} from local cache: {local_path}")
            self.model = SentenceTransformer(str(local_path), device="cpu")
        else:
            logger.warning(
                "Embedding model %s not in local HF cache; first RAG/memory semantic query will download ~90MB",
                self.model_name,
            )
            self.model = SentenceTransformer(self.model_name, device="cpu")

        # Get embedding dimension efficiently
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self._initialized = True

        logger.info(f"✅ Initialized {self.model_name} [dim={self.embedding_dim}]")

    def _get_local_model_path(self) -> Path | None:
        """Get the exact local cache path containing the model files."""
        try:
            # Standard HuggingFace cache locations (expanded for comprehensive coverage)
            cache_homes = [
                os.environ.get("SENTENCE_TRANSFORMERS_HOME"),
                os.environ.get("HF_HOME"),
                os.environ.get("TRANSFORMERS_CACHE"),
                Path.home() / ".cache" / "huggingface" / "hub",
                Path.home() / ".cache" / "torch" / "sentence_transformers",
                Path.home() / ".cache" / "sentence_transformers",
                # Additional common locations
                Path("/tmp") / "sentence_transformers_cache",  # nosec B108
                Path(".cache") / "sentence_transformers",
            ]

            model_id = self.model_name.replace("/", "--")
            self._cached_model_path = None  # Reset cached path

            for cache_home in cache_homes:
                if not cache_home:
                    continue

                cache_path = Path(cache_home)

                # Comprehensive path checking for different cache structures
                potential_paths = [
                    # HuggingFace Hub standard format
                    cache_path / f"models--{model_id}" / "snapshots",
                    cache_path / f"models--{model_id}",
                    # Sentence-transformers specific formats
                    cache_path / "sentence_transformers" / model_id,
                    cache_path / model_id,
                    # Alternative formats
                    cache_path / self.model_name,
                    # Direct model name (for manual installs)
                    cache_path / self.model_name.split("/")[-1] if "/" in self.model_name else None,
                ]

                # Remove None entries and check each path
                for path in filter(None, potential_paths):
                    if self._is_model_locally_cached(path):
                        # Return the exact path where model files were found
                        actual_path = getattr(self, "_cached_model_path", path)
                        logger.debug(f"📂 Found cached model at: {actual_path}")
                        return actual_path

                # Also check for snapshots subdirectories in Hub format
                hub_model_path = cache_path / f"models--{model_id}"
                if hub_model_path.exists():
                    # Check all snapshot directories
                    snapshots_dir = hub_model_path / "snapshots"
                    if snapshots_dir.exists():
                        for snapshot_dir in snapshots_dir.iterdir():
                            if snapshot_dir.is_dir() and self._is_model_locally_cached(snapshot_dir):
                                # Return the exact snapshot directory containing model files
                                actual_path = getattr(self, "_cached_model_path", snapshot_dir)
                                logger.debug(f"📂 Found cached model in snapshot: {actual_path}")
                                return actual_path

            logger.debug(f"❌ No local cache found for {self.model_name}")
            return None

        except (OSError, ValueError, AttributeError, ImportError) as e:
            logger.debug(f"Could not determine local model path: {e}")
            return None

    def _is_model_locally_cached(self, path: Path) -> bool:
        """Check if model is fully cached locally and return the correct model directory path."""
        if not path or not path.exists():
            return False

        try:
            # Essential files that must be present for a valid model
            core_files = ["config.json", "modules.json"]
            model_files = [
                "pytorch_model.bin",
                "model.safetensors",
                "pytorch_model.safetensors",
            ]

            # Look in the path and reasonable subdirectories
            max_depth = 3  # Prevent excessive recursion

            def find_model_directory(dir_path: Path, current_depth: int = 0) -> Path | None:
                if current_depth > max_depth:
                    return None

                try:
                    files_in_dir = {f.name for f in dir_path.iterdir() if f.is_file()}

                    # Check if core configuration files are present
                    core_files_present = all(f in files_in_dir for f in core_files)

                    # Check if at least one model file is present
                    model_file_present = any(f in files_in_dir for f in model_files) or any("pytorch_model" in f for f in files_in_dir)

                    if core_files_present and model_file_present:
                        logger.debug(f"✅ Complete model found at: {dir_path} (files: {sorted(files_in_dir)})")
                        # Store the exact path where the model files are located
                        self._cached_model_path = dir_path
                        return dir_path

                    # If not found at current level, check subdirectories
                    if current_depth < max_depth:
                        for subdir in dir_path.iterdir():
                            if subdir.is_dir() and not subdir.name.startswith("."):
                                result = find_model_directory(subdir, current_depth + 1)
                                if result:
                                    return result

                except (PermissionError, OSError) as e:
                    logger.debug(f"Cannot access directory {dir_path}: {e}")

                return None

            # Find the exact directory containing model files
            model_dir = find_model_directory(path)
            return model_dir is not None

        except (OSError, ValueError, AttributeError, PermissionError) as e:
            logger.debug(f"Error checking local cache at {path}: {e}")
            return False

    async def _handle_fallback(self, error_reason: str) -> None:
        """Handle graceful fallback when model loading fails."""
        logger.warning(f"⚠️ {self.model_name} failed ({error_reason}), attempting fallback...")

        # Try fallback to a smaller, more reliable model
        fallback_models = [
            "sentence-transformers/all-MiniLM-L12-v2",  # Slightly larger but still fast
            "sentence-transformers/paraphrase-MiniLM-L6-v2",  # Alternative architecture
            "sentence-transformers/distilbert-base-nli-stsb-mean-tokens",  # Older but reliable
        ]

        for fallback_model in fallback_models:
            if fallback_model == self.model_name:
                continue  # Don't retry the same model

            try:
                logger.info(f"🔄 Trying fallback model: {fallback_model}")
                original_model_name = self.model_name
                self.model_name = fallback_model

                await self._load_sentence_transformer()

                logger.warning(f"✅ Using fallback model {fallback_model} instead of {original_model_name}")
                return  # Success with fallback

            except (RuntimeError, OSError, ValueError, ImportError, AttributeError) as e:
                logger.debug(f"Fallback {fallback_model} also failed: {e}")
                continue

        # If all fallbacks fail, restore original model name and re-raise
        logger.error(f"❌ All fallback attempts failed for {self.model_name}")
        msg = f"Failed to initialize any SentenceTransformer model (original: {error_reason})"
        raise RuntimeError(msg)

    async def encode(self, texts: str | list[str]) -> np.ndarray:
        """Encode texts using sentence-transformers."""
        await self._initialize()

        if isinstance(texts, str):
            texts = [texts]

        try:
            # Run encoding in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None,
                lambda: self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False),
            )

            # Apply normalization if enabled
            embeddings = self._normalize_embeddings(embeddings)

            logger.debug(f"[RAG] Encoded {len(texts)} texts [shape={embeddings.shape}]")
            return embeddings

        except Exception as e:
            logger.exception(f"[RAG] Embedding encoding failed: {e}")
            raise

    async def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        await self._initialize()
        return self.embedding_dim


class OpenAIEmbedding(EmbeddingInterface):
    """OpenAI API implementation of embedding interface."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str | None = None,
        normalize: bool = True,
    ) -> None:
        super().__init__(model_name, normalize)
        self.api_key = api_key
        self.client = None
        self._initialized = False

        # Known dimensions for OpenAI models
        self._model_dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }

    async def _initialize(self) -> None:
        """Initialize OpenAI client."""
        if self._initialized:
            return

        try:
            import openai

            self.client = openai.AsyncOpenAI(api_key=self.api_key)
            self.embedding_dim = self._model_dimensions.get(self.model_name, 1536)

            self._initialized = True
            logger.info(f"✔ Initialized OpenAI {self.model_name} [dim={self.embedding_dim}]")

        except ImportError:
            logger.exception("openai not installed. Install with: pip install openai")
            raise
        except Exception as e:
            logger.exception(f"Failed to initialize OpenAI embedding client: {e}")
            raise

    async def encode(self, texts: str | list[str]) -> np.ndarray:
        """Encode texts using OpenAI API."""
        await self._initialize()

        if isinstance(texts, str):
            texts = [texts]

        try:
            response = await self.client.embeddings.create(model=self.model_name, input=texts)

            import numpy as np

            embeddings = np.array([item.embedding for item in response.data])

            # Apply normalization if enabled
            embeddings = self._normalize_embeddings(embeddings)

            logger.debug(f"[RAG] Encoded {len(texts)} texts via OpenAI [shape={embeddings.shape}]")
            return embeddings

        except Exception as e:
            logger.exception(f"[RAG] OpenAI embedding failed: {e}")
            raise

    async def get_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        await self._initialize()
        return self.embedding_dim


def _resolve_local_backend(model_type: str, model_name: str | None) -> EmbeddingInterface | None:
    """Prefer the torch-free fastembed backend for local embedding models. [PA]

    Returns a FastEmbedEmbedding when fastembed is installed and supports the
    requested model; otherwise None so the caller falls back to
    SentenceTransformerEmbedding (which pulls in torch). Opt out entirely with
    RAG_EMBEDDING_BACKEND=sentence-transformers.
    """
    preferred = os.getenv("RAG_EMBEDDING_BACKEND", "fastembed").strip().lower()
    if model_type != "fastembed" and preferred != "fastembed":
        return None
    from bot.rag.fastembed_embedding import FastEmbedEmbedding, fastembed_supports

    name = model_name or "sentence-transformers/all-MiniLM-L6-v2"
    if not fastembed_supports(name):
        logger.warning(f"[RAG] fastembed unavailable or lacks {name}; falling back to sentence-transformers (torch)")
        return None
    return FastEmbedEmbedding(model_name=name)


def create_embedding_model(model_type: str = "sentence-transformers", **kwargs) -> EmbeddingInterface | None:
    """Factory function to create embedding models with graceful fallback.

    Args:
        model_type: Type of model ("sentence-transformers" or "openai")
        **kwargs: Additional arguments passed to the model constructor

    Returns:
        EmbeddingInterface implementation or None if unsupported/failed

    Raises:
        ValueError: If model_type is invalid and not in graceful fallback mode

    """
    global _rag_misconfig_warned, _rag_legacy_mode

    if model_type in ("sentence-transformers", "fastembed"):
        backend = _resolve_local_backend(model_type, kwargs.get("model_name"))
        if backend is not None:
            return backend
        return SentenceTransformerEmbedding(**kwargs)
    if model_type == "openai":
        return OpenAIEmbedding(**kwargs)
    # Unknown model type → warn once and enter legacy mode
    if not _rag_misconfig_warned:
        logger.warning(f"[RAG] Unknown embedding model type: {model_type} → fallback to legacy mode")
        _rag_misconfig_warned = True
    _rag_legacy_mode = True

    return None


def is_rag_legacy_mode() -> bool:
    """Check if RAG is in legacy mode due to misconfig."""
    return _rag_legacy_mode
