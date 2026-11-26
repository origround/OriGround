"""Lazy initialization of language and orientation resources."""

from __future__ import annotations

import os
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn.functional import softmax

from origround import PROJECT_ROOT
from origround.spatial_relations.base import BaseConcept, DEVICE
from origround.utils.datasets import CLASS_LABELS_200
from origround.utils.scene_cache import feature_caches_enabled


DEFAULT_CLIP_MODEL_ID = "openai/clip-vit-base-patch16"
DEFAULT_CLIP_REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
SCANNET_CLASS_NAMES = tuple(
    name for name in CLASS_LABELS_200 if name not in {"wall", "floor", "ceiling"}
)

_TOKENIZER = None
_CLIP_MODEL = None
_CLASS_NAME_FEATURES = None

# Bounded process-level caches. Single-text entries replay a batch-of-one
# encoding (identical tensor shape, so values are bit-identical); label-batch
# entries replay the exact same padded batch for an identical label list.
_TEXT_FEATURE_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_TEXT_FEATURE_CACHE_MAX = 4096
_LABEL_BATCH_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_LABEL_BATCH_CACHE_MAX = 8


def get_clip_runtime():
    """Load CLIP only when category features are requested."""

    global _TOKENIZER, _CLIP_MODEL
    if _TOKENIZER is None or _CLIP_MODEL is None:
        try:
            from transformers import AutoTokenizer, CLIPModel
        except Exception as exc:
            raise RuntimeError(
                "CLIP runtime is unavailable. Install compatible transformers/"
                "huggingface-hub versions before computing category features."
            ) from exc

        model_id = os.getenv("ORIGROUND_CLIP_MODEL") or DEFAULT_CLIP_MODEL_ID
        revision = os.getenv("ORIGROUND_CLIP_REVISION")
        if revision is None and model_id == DEFAULT_CLIP_MODEL_ID:
            revision = DEFAULT_CLIP_REVISION
        load_kwargs = {"revision": revision} if revision else {}
        _TOKENIZER = AutoTokenizer.from_pretrained(
            model_id, model_max_length=512, use_fast=True, **load_kwargs
        )
        _CLIP_MODEL = CLIPModel.from_pretrained(model_id, **load_kwargs).to(DEVICE)
        if DEVICE.type == "cpu":
            _CLIP_MODEL.share_memory()
    return _TOKENIZER, _CLIP_MODEL


def _as_text_feature_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("text_embeds", "pooler_output", "last_hidden_state"):
        value = getattr(output, attr, None)
        if value is None:
            continue
        if attr == "last_hidden_state" and value.ndim >= 3:
            return value[:, 0]
        return value
    if isinstance(output, (tuple, list)) and output:
        value = output[0]
        if isinstance(value, torch.Tensor):
            return value[:, 0] if value.ndim >= 3 else value
    raise TypeError(f"Unsupported text feature output type: {type(output)!r}")


@torch.inference_mode()
def _encode_texts(tokenizer, clip_model, texts: list[str]) -> torch.Tensor:
    tokens = tokenizer(texts, padding=True, return_tensors="pt")
    for name in tokens.data:
        tokens.data[name] = tokens.data[name].to(DEVICE)
    features = _as_text_feature_tensor(clip_model.get_text_features(**tokens))
    return features / features.norm(p=2, dim=-1, keepdim=True)


def _encode_text_cached(tokenizer, clip_model, text: str) -> torch.Tensor:
    if not feature_caches_enabled():
        return _encode_texts(tokenizer, clip_model, [text])
    key = (id(tokenizer), id(clip_model), text)
    cached = _TEXT_FEATURE_CACHE.get(key)
    if cached is not None:
        _TEXT_FEATURE_CACHE.move_to_end(key)
        return cached
    feature = _encode_texts(tokenizer, clip_model, [text])
    _TEXT_FEATURE_CACHE[key] = feature
    while len(_TEXT_FEATURE_CACHE) > _TEXT_FEATURE_CACHE_MAX:
        _TEXT_FEATURE_CACHE.popitem(last=False)
    return feature


def _encode_label_batch_cached(tokenizer, clip_model, labels: list[str]) -> torch.Tensor:
    texts = [f"a {label} in a scene." for label in labels]
    if not feature_caches_enabled():
        return _encode_texts(tokenizer, clip_model, texts)
    key = (id(tokenizer), id(clip_model), tuple(labels))
    cached = _LABEL_BATCH_CACHE.get(key)
    if cached is not None:
        _LABEL_BATCH_CACHE.move_to_end(key)
        return cached
    features = _encode_texts(tokenizer, clip_model, texts)
    _LABEL_BATCH_CACHE[key] = features
    while len(_LABEL_BATCH_CACHE) > _LABEL_BATCH_CACHE_MAX:
        _LABEL_BATCH_CACHE.popitem(last=False)
    return features


def _get_class_name_features(tokenizer, clip_model) -> torch.Tensor:
    """Encode the fixed ScanNet class vocabulary once per process."""

    global _CLASS_NAME_FEATURES
    if _CLASS_NAME_FEATURES is None:
        _CLASS_NAME_FEATURES = _encode_texts(
            tokenizer,
            clip_model,
            [f"a {name} in a scene." for name in SCANNET_CLASS_NAMES],
        )
    return _CLASS_NAME_FEATURES


class _CategoryConcept(BaseConcept):
    def _set_labels(self, labels: list[str]) -> None:
        self.pred_class_list = labels
        self.label_lang_infos = _encode_label_batch_cached(
            self.tokenizer, self.clip, labels
        )

    @torch.inference_mode()
    def forward(
        self,
        category: str,
        color: str | None = None,
        shape: str | None = None,
    ) -> torch.Tensor:
        del color, shape
        query = _encode_text_cached(
            self.tokenizer,
            self.clip,
            f"a {category} in a scene.",
        )
        scores = torch.matmul(query, self.label_lang_infos.t()).squeeze(0)
        return softmax(100 * scores, dim=0).to(DEVICE)


class CategoryConcept(_CategoryConcept):
    def _init_params(self, label_type: str | None) -> None:
        self.tokenizer, self.clip = get_clip_runtime()
        self.scan_id = self.scan_data["scan_id"]

        if label_type == "gt":
            labels = list(self.scan_data["inst_labels"])
        else:
            class_features = _get_class_name_features(self.tokenizer, self.clip)
            logits = torch.matmul(
                class_features,
                self.scan_data["obj_embeds"].t().to(DEVICE),
            )
            labels = [SCANNET_CLASS_NAMES[int(index)] for index in logits.argmax(dim=0)]

        self.obj_ids = self.scan_data["obj_ids"]
        self._set_labels(labels)


class ScanReferCategoryConcept(_CategoryConcept):
    def _init_params(self, label_type: str | None) -> None:
        del label_type
        self.tokenizer, self.clip = get_clip_runtime()
        self.scan_id = self.scan_data["scan_id"]
        self._set_labels(list(self.scan_data["pred_labels"]))


@lru_cache(maxsize=2)
def _read_orientation_map(path: Path) -> dict:
    predictions = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(predictions, dict):
        raise ValueError(f"Expected a mapping of scene/object IDs in {path}")
    return predictions


def load_orientations(dataset: str = "nr3d") -> dict:
    """Read axes for one ID namespace. Both datasets can contain the same scene."""
    path = os.getenv("ORIGROUND_ORIENTATION_PATH") or (
        PROJECT_ROOT / "data/orientations" / f"pred_ori_{dataset}.pt"
    )
    return _read_orientation_map(Path(path).expanduser().resolve())
