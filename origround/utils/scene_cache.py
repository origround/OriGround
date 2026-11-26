"""Process-local caches for work that repeats across samples of one scene.

Evaluation renders many samples per scene, yet masks, room geometry, object
contours, object colors, and RGB frames depend only on the scene. The caches
below key on object identity (holding strong references so identities stay
valid) and are bounded. Set ``ORIGROUND_SCENE_CACHE=0`` to bypass every cache
and recompute per sample, which is useful for A/B verification.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any, Callable, Hashable, Sequence, Tuple


def caches_enabled() -> bool:
    return os.environ.get("ORIGROUND_SCENE_CACHE", "1").strip() != "0"


def feature_caches_enabled() -> bool:
    """Switch for feature-building caches (CLIP text, relation aliases, axes)."""

    return os.environ.get("ORIGROUND_FEATURE_CACHE", "1").strip() != "0"


class IdentityLRU:
    """LRU keyed by the identity of anchor objects plus a hashable subkey.

    Equal-but-distinct objects intentionally miss: cached values are only
    reused while the exact producing objects are still alive and referenced.
    """

    def __init__(self, maxsize: int, enabled: Callable[[], bool] | None = None):
        if maxsize < 1:
            raise ValueError("maxsize must be positive")
        self.maxsize = int(maxsize)
        self._enabled = enabled if enabled is not None else caches_enabled
        self._entries: "OrderedDict[Tuple, Tuple[Tuple[Any, ...], Any]]" = OrderedDict()

    def get_or_compute(
        self,
        anchors: Sequence[Any],
        key: Hashable,
        factory: Callable[[], Any],
    ) -> Any:
        if not self._enabled():
            return factory()
        anchors = tuple(anchors)
        lookup = (tuple(id(anchor) for anchor in anchors), key)
        entry = self._entries.get(lookup)
        if entry is not None and all(
            stored is live for stored, live in zip(entry[0], anchors)
        ):
            self._entries.move_to_end(lookup)
            return entry[1]
        value = factory()
        self._entries[lookup] = (anchors, value)
        self._entries.move_to_end(lookup)
        while len(self._entries) > self.maxsize:
            self._entries.popitem(last=False)
        return value

    def clear(self) -> None:
        self._entries.clear()
