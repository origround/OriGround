import ast
import io
import json
import os
import pickle
from collections import Counter
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from origround import PROJECT_ROOT
from origround.utils.geometry import (
    axis_aligned_box_iou,
    construct_bbox_corners,
    convert_pc_to_box,
    is_explicitly_view_dependent,
    load_pc,
)
from origround.utils.datasets import SCANNET_CLASS_LABELS_200, scan_id_to_idx
from origround.utils.records import atomic_output, read_jsonl

SCAN_FAMILY_BASE = Path(
    os.getenv("ORIGROUND_REFERIT3D_ROOT", str(PROJECT_ROOT / "data/referit3d"))
).expanduser()
NR3D_TEST_CSV = Path(
    os.getenv(
        "ORIGROUND_NR3D_TEST_CSV",
        str(PROJECT_ROOT / "data/symbolic_exp/nr3d/nr3d_test.csv"),
    )
).expanduser()
NR3D_OBJECT_FEATURES = Path(
    os.getenv(
        "ORIGROUND_NR3D_FEATURES",
        str(PROJECT_ROOT / "data/nr3d_object_features.pkl"),
    )
).expanduser()
_NR3D_OBJECT_FEATURES_CACHE = None


class _CpuFeatureUnpickler(pickle.Unpickler):
    """Load tensor storage in a trusted legacy feature pickle onto CPU."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return self._load_storage
        return super().find_class(module, name)

    @staticmethod
    def _load_storage(data):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _load_nr3d_object_features():
    global _NR3D_OBJECT_FEATURES_CACHE
    if _NR3D_OBJECT_FEATURES_CACHE is None:
        feats_path = NR3D_OBJECT_FEATURES
        if not feats_path.exists():
            raise FileNotFoundError(
                f"Missing Nr3D object features: {feats_path}. See docs/REPRODUCTION.md."
            )
        with feats_path.open("rb") as feature_file:
            _NR3D_OBJECT_FEATURES_CACHE = _CpuFeatureUnpickler(feature_file).load()
    return _NR3D_OBJECT_FEATURES_CACHE


def load_pred_ins(scan_id, cloud=None):
    idx = scan_id_to_idx[scan_id]
    seg_file = PROJECT_ROOT / "data" / "seg" / f"outputs_{idx}.pt"
    odin_output = torch.load(seg_file, map_location="cpu", weights_only=True)[0]['instances_3d']
    pred_classes = odin_output['pred_classes'].cpu()
    pred_scores = odin_output['pred_scores'].cpu()
    pred_masks = odin_output['pred_masks'].cpu()
    if cloud is None:
        cloud = _load_aligned_cloud(scan_id)
    pcds, colors = cloud[:2]
    batch_pcds = []
    inst_locs = []
    batch_labels = []
    selected_idx = []
    for i in range(len(pred_scores)):
        scores = pred_scores[i]
        if scores < 0.45:
            continue
        label = SCANNET_CLASS_LABELS_200[pred_classes[i] - 1]
        if label in ['wall', 'floor', 'ceiling']:
            continue
        mask = pred_masks[:, i]
        obj_pcd = pcds[mask]
        if not len(obj_pcd):
            continue
        
        box = convert_pc_to_box(obj_pcd)
        
        if inst_locs and max([
            axis_aligned_box_iou(construct_bbox_corners(*box), construct_bbox_corners(bbox[:3], bbox[3:]))
            for bbox in inst_locs
        ]) > 0.9:
            continue
        inst_locs.append(np.concatenate(box))
        obj_pcd = obj_pcd - obj_pcd.mean(0)
        max_dist = np.max(np.sqrt(np.sum(obj_pcd**2, 1)))
        if max_dist < 1e-6:
            max_dist = 1
        obj_pcd = obj_pcd / max_dist
        obj_color = colors[mask] / 127.5 - 1
        obj_height = obj_pcd[:, 2:3] - obj_pcd[:, 2:3].min()
        obj_pcd = obj_pcd[:, :3]
        batch_pcds.append(np.concatenate([
            obj_pcd,
            obj_height,
            obj_color,
        ], 1))
        batch_labels.append(label)
        selected_idx.append(i)
    
    return batch_labels, inst_locs, selected_idx, batch_pcds

def _load_aligned_cloud(scan_id):
    path = SCAN_FAMILY_BASE / "scan_data" / "pcd_with_global_alignment" / f"{scan_id}.pth"
    # Trusted ReferIt3D archives contain NumPy arrays as well as tensors.
    return torch.load(path, map_location="cpu", weights_only=False)

def _scene_annotations(scan_id):
    root = SCAN_FAMILY_BASE / "scan_data"
    return {
        "scan_id": scan_id,
        "inst_labels": json.loads((root / "instance_id_to_name" / f"{scan_id}.json").read_text()),
        "gt_locs": np.load(root / "instance_id_to_loc" / f"{scan_id}.npy"),
    }


def _map_scanrefer_arrays(scene, convert):
    """Translate the numeric fields between NumPy scene data and a tensor-only cache."""
    return {
        **scene,
        "gt_locs": convert(scene["gt_locs"]),
        "room_points": convert(scene["room_points"]),
        **{
            key: [convert(array) for array in scene[key]]
            for key in ("inst_locs", "pred_locs", "pcds")
        },
    }


def load_one_scene(scan_id, label_type):
    result = _scene_annotations(scan_id)
    inst_labels = result["full_inst_labels"] = result["inst_labels"]
    pcd_data = _load_aligned_cloud(scan_id)
    
    points, colors, instance_labels = pcd_data[0], pcd_data[1], pcd_data[-1]
    
    result["room_points"] = points
    features = _load_nr3d_object_features()[scan_id]
    obj_ids = [int(value) for value in features["obj_ids"]]
    result["obj_ids"] = obj_ids
    result["pred_locs"] = features["inst_locs"]
    result["inst_labels"] = [inst_labels[i] for i in obj_ids]
    result["obj_embeds"] = features["obj_embeds"]
    obj_pcds = []
    all_colors = []
    for i in range(instance_labels.max() + 1):
        mask = instance_labels == i
        obj_pcds.append(torch.from_numpy(points[mask]))
        all_colors.append(torch.from_numpy(colors[mask]).float().mean(dim=0))
    result['pcds'] = obj_pcds
    result['colors'] = all_colors
    return scan_id, result

def load_scannet(scan_ids, label_type):
    scans = {}
    for scan_id in tqdm(scan_ids):
        scan_id, result = load_one_scene(scan_id, label_type)
        scans[scan_id] = result
    return scans


class _CategoryVocabulary:
    """Read optional ReferIt3D category metadata only for callers requesting it."""

    @cached_property
    def int2cat(self):
        path = SCAN_FAMILY_BASE / "annotations/meta_data/scannetv2_raw_categories.json"
        return json.loads(path.read_text(encoding="utf-8"))

    @cached_property
    def cat2int(self):
        return {name: index for index, name in enumerate(self.int2cat)}


class Nr3DDataset(_CategoryVocabulary):
    def __init__(self, anno_type="nr3d", split="test", label_type="pred", scan_ids=None):
        if anno_type not in {"nr3d", "sr3d"} or label_type not in {"gt", "pred"}:
            raise ValueError(f"Unsupported dataset or labels: {anno_type}, {label_type}")
        if split == "test":
            anno_file = (
                NR3D_TEST_CSV
                if anno_type == 'nr3d'
                else SCAN_FAMILY_BASE / f'annotations/refer/{anno_type}_test.csv'
            )
        elif split == "train":
            anno_file = SCAN_FAMILY_BASE / f'annotations/refer/{anno_type}.csv'
        else:
            raise ValueError(f"Unsupported split: {split}")
        df = pd.read_csv(anno_file)
        if scan_ids is not None:
            df = df[df["scan_id"].isin(scan_ids)]
        if split == "train":
            training_ids = (SCAN_FAMILY_BASE / "annotations/splits/scannetv2_train.txt").read_text().splitlines()
            df = df[
                df["mentions_target_class"].astype(bool)
                & ~df["uses_color_lang"].astype(bool)
                & ~df["uses_shape_lang"].astype(bool)
                & df["scan_id"].isin(training_ids)
            ]
        self.scan_ids = set(df["scan_id"])
        self.data = df.to_dict("records")

        self.scans = load_scannet(self.scan_ids, label_type)
        
        # build unique multiple look up
        for scan_id in self.scan_ids:
            inst_labels = self.scans[scan_id]['full_inst_labels']
            self.scans[scan_id]['label_count'] = Counter(inst_labels)
        

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        item_id = item['stimulus_id']
        distractor_ids = list(map(int, item_id.split('-')[4:]))
        scan_id = item['scan_id']
        tgt_object_id = int(item['target_id'])
        obj_labels = self.scans[scan_id]['inst_labels']
        tgt_object_label = obj_labels[self.scans[scan_id]['obj_ids'].index(tgt_object_id)]
        sentence = item['utterance']
        tokens = item["tokens"]
        if isinstance(tokens, str):
            tokens = ast.literal_eval(tokens)
        is_view_dependent = is_explicitly_view_dependent(tokens)
            
        
        is_multiple = self.scans[scan_id]['label_count'][tgt_object_label] > 1
        is_hard = self.scans[scan_id]['label_count'][tgt_object_label] > 2
        
        
        data_dict = {
            "scan_id": scan_id,
            "sentence": sentence,
            "tgt_object_id": int(tgt_object_id), # 1
            "tgt_object_label": tgt_object_label,
            "data_idx": item_id,
            "distractors": distractor_ids,
            'is_multiple': is_multiple,
            'is_view_dependent': is_view_dependent,
            'is_hard': is_hard,
        }
    
        return data_dict


class ScanReferDataset(_CategoryVocabulary):
    def __init__(self, json_path="data/symbolic_exp/scanrefer_view.jsonl", *, scan_ids=None):
        self.json_path = str(json_path)
        self.data = read_jsonl(Path(self.json_path))
        self.scan_ids = {record["scan_id"] for record in self.data}
        if scan_ids is not None:
            self.scan_ids.intersection_update(scan_ids)

        cache_root = PROJECT_ROOT / "data/scene_cache/scanrefer"
        scan_cache_path = SCAN_FAMILY_BASE / "scan_data/scan_data.pth"
        self.scans = {}
        for scene in self.scan_ids:
            if not scene or Path(scene).name != scene or scene in {".", ".."}:
                raise ValueError(f"Invalid ScanRefer scene ID: {scene!r}")
            cache_path = cache_root / f"{scene}.pth"
            if cache_path.is_file():
                payload = torch.load(cache_path, map_location="cpu", weights_only=True)
                self.scans[scene] = _map_scanrefer_arrays(payload, np.asarray)

        if self.scan_ids.difference(self.scans) and scan_cache_path.is_file():
            # Support the original monolithic cache without rewriting it.
            cached = torch.load(scan_cache_path, map_location="cpu", weights_only=False)
            for scene in self.scan_ids.difference(self.scans):
                if scene in cached:
                    self.scans[scene] = cached[scene]
            del cached

        missing_scan_ids = [scan_id for scan_id in self.scan_ids if scan_id not in self.scans]
        if missing_scan_ids:
            for scan_id in tqdm(missing_scan_ids, desc="Building ScanRefer scan cache"):
                self.scans[scan_id] = self._load_one_scene(scan_id)
                with atomic_output(cache_root / f"{scan_id}.pth") as tmp:
                    torch.save(_map_scanrefer_arrays(self.scans[scan_id], torch.as_tensor), tmp)

        for scan_id in self.scan_ids:
            inst_labels = self.scans[scan_id]['inst_labels']
            self.scans[scan_id]['label_count'] = Counter(inst_labels)
        
    def _load_one_scene(self, scan_id):
        result = _scene_annotations(scan_id)
        pcd_data = _load_aligned_cloud(scan_id)
        pred_labels, pred_locs, selected_idx, pred_pcds = load_pred_ins(scan_id, pcd_data)
        result["pred_labels"] = pred_labels
        result["pred_locs"] = pred_locs
        result["pcds"] = pred_pcds
        
        _, obj_ids, inst_locs = load_pc(
            scan_id, cloud=pcd_data, labels=result["inst_labels"]
        )
        result['obj_ids'] = obj_ids
        result['inst_locs'] = inst_locs
        points = pcd_data[0]
        
        result["room_points"] = points
        result['selected_idx'] = selected_idx
        return result
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # load scanrefer
        item = self.data[idx]
        json_obj = item["json_obj"]
        scan_id = item['scan_id']
        tgt_object_id = int(item['target_id'])
        tgt_bbox = self.scans[scan_id]['gt_locs'][tgt_object_id]
        tgt_object_label = self.scans[scan_id]['inst_labels'][tgt_object_id]
        
        is_multiple = self.scans[scan_id]['label_count'][tgt_object_label] > 1
        
        data_dict = {
            "scan_id": scan_id,
            "tgt_object_id": int(tgt_object_id), # 1
            "tgt_bbox": tgt_bbox,
            "tgt_object_label": tgt_object_label,
            'is_multiple': is_multiple,
            "json_obj": json_obj,
            "caption": item["caption"]
        }
    
        return data_dict
