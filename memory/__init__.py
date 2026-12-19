"""Memory interfaces, loaded on demand so file-backed S4 memory needs no Chroma."""
from importlib import import_module

__all__ = ["MemoryManager", "VectorStore", "MemoryExtractor"]
_MODULES = {"MemoryManager": "memory.manager", "VectorStore": "memory.vector_store", "MemoryExtractor": "memory.extractor"}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name]), name)
    globals()[name] = value
    return value
