"""Optional TileLang-Ascend runtime detection for arch35 auto-dispatch."""

from functools import lru_cache
import importlib.util
import os


@lru_cache(maxsize=1)
def tilelang_available() -> bool:
    """Return True when tilelang is importable and not disabled by env."""
    if os.environ.get("SGL_NPU_DISABLE_TILELANG", "0") == "1":
        return False
    return importlib.util.find_spec("tilelang") is not None
