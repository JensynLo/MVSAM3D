"""Dataset adapters and view samplers. Add a new dataset by implementing `ObjectSource`
(see types.py) in its own module and registering it here."""

from .types import ObjectRecord, ObjectSource, View  # noqa: F401


def _abo(**kw):
    from .abo import ABOSource
    return ABOSource(**kw)


SOURCES = {"abo": _abo}


def get_source(name: str, **kwargs):
    if name not in SOURCES:
        raise KeyError(f"unknown data source {name!r}; known: {sorted(SOURCES)}")
    return SOURCES[name](**kwargs)
