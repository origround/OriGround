"""Estimate aligned object axes from the five largest available 2D masks."""

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from origround import PROJECT_ROOT
from origround.utils.masks import MASK_FRAME_SIZE, indices_yx, resolve_frame_path
from origround.utils.records import atomic_output, output_directory_lock


DATA = PROJECT_ROOT / "data"


def selected_scenes(mask_root, scene_id, scene_list):
    if scene_id:
        names = [scene_id]
    elif scene_list:
        names = [line.strip() for line in Path(scene_list).expanduser().read_text().splitlines()
                 if line.strip()]
    else:
        names = sorted(path.name for path in mask_root.iterdir() if path.is_dir())
    if not names:
        raise ValueError(f"No scenes selected under {mask_root}")
    for name in names:
        if not (mask_root / name).is_dir():
            raise FileNotFoundError(f"Missing scene masks: {mask_root / name}")
    return list(dict.fromkeys(names))


def load_alignment(extracted, scene):
    paths = (extracted.parent / "scans" / scene / f"{scene}.txt",
             extracted / scene / f"{scene}.txt")
    for path in paths:
        if path.exists():
            for line in path.read_text().splitlines():
                key, _, value = line.partition("=")
                if key.strip() == "axisAlignment":
                    return np.asarray(value.split(), dtype=float).reshape(4, 4)[:3, :3]
    # ScanNet scenes without alignment metadata historically use the sensor frame.
    return np.eye(3)


def largest_masks(archive_path, count=5):
    if not archive_path.is_file():
        return []
    with np.load(archive_path, allow_pickle=False) as archive:
        masks = [(key, indices_yx(archive[key])) for key in archive.files]
    return sorted(masks, key=lambda item: item[1][0].size, reverse=True)[:count]


def object_crop(image_path, pixels):
    ys, xs = pixels
    if not xs.size:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    if x2 <= x1 or y2 <= y1:
        return None
    width, height = MASK_FRAME_SIZE
    dx, dy = int(0.8 * (x2 - x1)), int(0.8 * (y2 - y1))
    box = max(0, x1 - dx), max(0, y1 - dy), min(width, x2 + dx), min(height, y2 + dy)
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[ys.clip(0, height - 1), xs.clip(0, width - 1)] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.dilate(mask, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        if rgb.size != MASK_FRAME_SIZE:
            rgb = rgb.resize(MASK_FRAME_SIZE, Image.Resampling.LANCZOS)
        crop = rgb.crop(box)
    return Image.composite(crop, Image.new("RGB", crop.size), Image.fromarray(mask).crop(box))


def load_predictor(checkpoint, quiet):
    upstream = os.getenv("ORIENT_ANYTHING_ROOT")
    if upstream:
        sys.path.insert(0, str(Path(upstream).expanduser().resolve()))
    try:
        from vision_tower import VGGT_OriAny_Ref
        from utils.app_utils import azi_ele_rot_to_Obj_Rmatrix_batch, inf_single_batch, preprocess_images
    except ImportError as exc:
        raise RuntimeError("Set ORIENT_ANYTHING_ROOT to the installed Orient Anything V2 checkout") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VGGT_OriAny_Ref(out_dim=900, dtype=torch.float32, nopretrain=True)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = {name.removeprefix("module."): value for name, value in weights.items()}
    if not model.state_dict().keys() & weights.keys():
        raise ValueError(f"No model parameters matched {checkpoint}")
    model.load_state_dict(weights, strict=False)
    model.to(device).eval()

    @torch.inference_mode()
    def predict(crop):
        tensor = preprocess_images([crop], mode="pad").to(device)
        with ExitStack() as stack:
            if quiet:
                stream = io.StringIO()
                stack.enter_context(redirect_stdout(stream))
                stack.enter_context(redirect_stderr(stream))
            angles = inf_single_batch(model=model, batch=tensor.unsqueeze(0))
        azi, ele, rot = (torch.tensor([float(angles[key])], device=device)
                         for key in ("ref_az_pred", "ref_el_pred", "ref_ro_pred"))
        rotation = azi_ele_rot_to_Obj_Rmatrix_batch(azi, ele, rot).cpu().numpy()[0]
        if not np.isfinite(rotation).all():
            raise ValueError("Orientation model returned a non-finite rotation")
        return rotation

    return predict


def aligned_axes(rotations, alignment):
    # Columns encode local axes in world coordinates. OriAny uses -Z front and -Y up.
    def average_axis(vectors):
        mean = vectors.mean(axis=0)
        norm = np.linalg.norm(mean)
        return mean / norm if norm > 1e-6 else vectors[0]

    rotations = np.stack(rotations)
    front = average_axis(-rotations[:, :, 2])
    up = average_axis(-rotations[:, :, 1])
    left = -np.cross([0, 0, 1], front)
    if np.linalg.norm(left) <= 0.1:
        left = np.cross(up, front)
        if np.linalg.norm(left) <= 1e-6:
            left = np.array([-1., 0., 0.])
    left = left / np.linalg.norm(left)
    axes = {"front": alignment @ front, "left": alignment @ left, "up": alignment @ up}
    return {name: (axis / (np.linalg.norm(axis) + 1e-6)).tolist() for name, axis in axes.items()}


def estimate_scene(scene, mask_root, extracted, predict):
    alignment = load_alignment(extracted, scene)
    frame_dir = extracted / scene
    results = {}
    for obj in sorted((mask_root / scene).iterdir()):
        obj_id = obj.name.partition("_")[0]
        if not obj.is_dir() or not obj_id.isdigit():
            continue
        rotations = []
        for frame, pixels in largest_masks(obj / "indices.npz"):
            rgb = resolve_frame_path(frame_dir / "color", frame)
            pose = resolve_frame_path(frame_dir / "pose", frame, (".txt",))
            if not (rgb.is_file() and pose.is_file()):
                continue
            transform = np.loadtxt(pose)
            if not np.isfinite(transform).all():
                continue
            crop = object_crop(rgb, pixels)
            if crop is not None:
                try:
                    rotations.append(transform[:3, :3] @ predict(crop))
                except Exception as exc:
                    raise RuntimeError(f"Orientation inference failed for {scene}/{obj.name}/{frame}") from exc
        if rotations:
            results[f"{scene}_{int(obj_id)}"] = aligned_axes(rotations, alignment)
    return results


def save_orientations(path, results, subset):
    if not results:
        raise ValueError("No orientations generated. Check mask frames, RGB images and camera poses.")
    # Subset runs retain objects already estimated for this dataset.
    with output_directory_lock(path):
        if subset and path.is_file():
            previous = torch.load(path, map_location="cpu", weights_only=True)
            results = {**previous, **results}
        with atomic_output(path) as temporary:
            torch.save(results, temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["nr3d", "scanrefer"], default="nr3d")
    parser.add_argument("--mask_root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scene_id")
    parser.add_argument("--scene_list", default=os.getenv("ORIGROUND_SCENE_LIST"))
    parser.add_argument("--quiet_infer", action="store_true", default=True)
    parser.add_argument("--no_quiet_infer", dest="quiet_infer", action="store_false")
    args = parser.parse_args()
    mask_root = (args.mask_root or DATA / f"{args.dataset}_masks").expanduser()
    output = (args.output or DATA / "orientations" / f"pred_ori_{args.dataset}.pt").expanduser()
    extracted = Path(os.getenv("ORIGROUND_SCANNET_ROOT", DATA / "scannet/extracted")).expanduser()
    checkpoint = Path(os.getenv("ORIENT_ANYTHING_CHECKPOINT", DATA / "orientations/orient_anything/demo_ckpts/rotmod_realrotaug_best.pt")).expanduser()
    scenes = selected_scenes(mask_root, args.scene_id, args.scene_list)
    predict = load_predictor(checkpoint, args.quiet_infer)
    results = {}
    for scene in tqdm(scenes, desc="Estimating orientations"):
        estimated = estimate_scene(scene, mask_root, extracted, predict)
        if not estimated and (args.scene_id or args.scene_list):
            raise ValueError(f"No usable frames and poses for requested scene {scene}")
        results.update(estimated)
    save_orientations(output, results, bool(args.scene_id or args.scene_list))
    print(f"Estimated {len(results)} object orientations. Saved to {output}")


if __name__ == "__main__":
    main()
