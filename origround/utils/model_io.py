from __future__ import annotations

import base64
import io
import json
import os
import re
from functools import lru_cache
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv
from PIL import Image

# The wheel and the checkout both place the canonical templates alongside origround/.
PROMPT_ROOT = Path(__file__).resolve().parents[2] / "assets" / "prompts"


def load_project_dotenv(project_root: str | Path, override: bool = False) -> Path:
    dotenv_path = Path(project_root).expanduser().resolve() / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=override)
    return dotenv_path


def resolve_vlm_api_key(explicit: str = "", model_name: str = "", base_url: str = "") -> str:
    explicit = str(explicit or "").strip()
    if explicit:
        return explicit

    hint = f"{model_name} {base_url}".lower()
    candidates: list[str] = []

    if "qwen3" in hint:
        candidates.extend(["NR3D_QWEN3_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"])
    elif "qwen" in hint or "dashscope" in hint:
        candidates.extend(["NR3D_QWEN_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"])
    elif "gpt-4o" in hint or "gpt4o" in hint or "gpt" in hint or "api.openai.com" in hint:
        candidates.extend(["NR3D_GPT4O_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY"])

    candidates.extend(
        [
            "NR3D_QWEN_API_KEY",
            "NR3D_QWEN3_API_KEY",
            "NR3D_GPT4O_API_KEY",
            "DASHSCOPE_API_KEY",
            "OPENAI_API_KEY",
        ]
    )

    seen = set()
    for env_name in candidates:
        if env_name in seen:
            continue
        seen.add(env_name)
        value = str(os.getenv(env_name, "") or "").strip()
        if value:
            return value

    return ""


def build_openai_client(
    api_key: str,
    base_url: str,
    timeout: float,
    max_retries: Optional[int] = None,
):
    if not api_key:
        raise ValueError(
            "Missing API key. Pass --api_key or configure it in the project .env/environment."
        )
    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError(f"Failed to import OpenAI client: {exc}") from exc

    kwargs = {
        "api_key": api_key,
        "base_url": base_url,
        "timeout": timeout,
    }
    if max_retries is not None:
        kwargs["max_retries"] = int(max_retries)
    try:
        return OpenAI(**kwargs)
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize OpenAI client: {exc}") from exc


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Load one canonical prompt template from ``assets/prompts``."""
    filename = name if name.endswith(".txt") else f"{name}.txt"
    path = PROMPT_ROOT / filename
    if path.parent != PROMPT_ROOT or not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def render_prompt(name: str, **values: Any) -> str:
    """Fill template fields once, preserving braces in JSON and utterances."""
    return re.sub(r"\{([a-zA-Z_]\w*)\}", lambda m: str(values[m[1]]), load_prompt(name))


def resize_for_vlm(image: Image.Image, detail: str = "high") -> Image.Image:
    """Resize an image to the high-detail limits used by the VLM endpoint."""
    max_size = 2048
    min_size = 768
    image_copy = image.copy()

    width, height = image_copy.size
    aspect_ratio = width / height

    if detail == "high":
        if max(width, height) > max_size:
            if width > height:
                width = max_size
                height = int(width / aspect_ratio)
            else:
                height = max_size
                width = int(height * aspect_ratio)

            image_copy = image_copy.resize((width, height), Image.Resampling.LANCZOS)

        if min(width, height) > min_size:
            if width > height:
                height = min_size
                width = int(height * aspect_ratio)
            else:
                width = min_size
                height = int(width / aspect_ratio)

            image_copy = image_copy.resize((width, height), Image.Resampling.LANCZOS)
    else:
        print("resize_for_vlm: unsupported mode:", detail)

    return image_copy


def encode_image_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_vlm_response(response_text: str) -> Tuple[int, Optional[str], Optional[Dict[str, Any]]]:
    try:
        if "```json" in response_text:
            response_text = response_text.split("```json", 1)[1].split("```", 1)[0].strip()
        json_obj = json.loads(response_text)
        pred_obj_id = int(json_obj["object id"])
        reasoning = json_obj.get("reasoning")
        return pred_obj_id, reasoning, json_obj
    except (JSONDecodeError, KeyError, ValueError, TypeError):
        return -1, None, None
