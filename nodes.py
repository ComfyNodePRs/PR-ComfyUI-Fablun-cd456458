"""ComfyUI custom nodes for Fablun AI Video & Image API."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Any

from PIL import Image

try:
    from .fablun_api import (
        ALL_MODELS,
        IMAGE_MODELS,
        VIDEO_MODELS,
        FablunClient,
        bytes_to_data_uri,
        is_within_directory,
        json_dumps_pretty,
        validate_task_id,
        write_bytes_no_follow,
    )
except ImportError:
    from fablun_api import (  # type: ignore[no-redef]
        ALL_MODELS,
        IMAGE_MODELS,
        VIDEO_MODELS,
        FablunClient,
        bytes_to_data_uri,
        is_within_directory,
        json_dumps_pretty,
        validate_task_id,
        write_bytes_no_follow,
    )

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,160}$")


def _comfy_output_root() -> Path:
    try:
        import folder_paths  # type: ignore[import-not-found]

        return Path(folder_paths.get_output_directory()).resolve(strict=False)
    except ImportError:
        return (Path.cwd() / "output").resolve(strict=False)


def _comfy_input_root() -> Path:
    try:
        import folder_paths  # type: ignore[import-not-found]

        return Path(folder_paths.get_input_directory()).resolve(strict=False)
    except ImportError:
        return (Path.cwd() / "input").resolve(strict=False)


def _pack_output_root() -> Path:
    comfy_out = _comfy_output_root()
    if comfy_out.is_symlink():
        raise ValueError(f"ComfyUI output directory must not be a symlink: {comfy_out}")
    pack_root = comfy_out / "fablun"
    if pack_root.is_symlink():
        raise ValueError(f"Fablun output directory must not be a symlink: {pack_root}")
    resolved_pack = pack_root.resolve(strict=False)
    if not is_within_directory(resolved_pack, comfy_out) or resolved_pack == comfy_out:
        raise ValueError("Fablun output directory escapes ComfyUI output directory.")
    return resolved_pack


def _allowed_input_roots() -> tuple[Path, Path]:
    return (_comfy_input_root(), _pack_output_root())


def _ensure_no_symlink_components(rel_parts: tuple[str, ...], base: Path) -> None:
    cur = base
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink in output path: {cur}")


def _default_output_dir(custom_dir: str = "") -> Path:
    comfy_out = _comfy_output_root()
    pack_root = _pack_output_root()
    raw = str(custom_dir or "").strip()
    if not raw:
        pack_root.mkdir(parents=True, exist_ok=True)
        if pack_root.is_symlink() or not is_within_directory(pack_root.resolve(strict=True), comfy_out):
            raise ValueError("Fablun output directory escapes ComfyUI output directory.")
        return pack_root

    if "\x00" in raw or raw.startswith("~"):
        raise ValueError(f"Invalid output_dir: {raw}")

    cand = Path(raw)
    if ".." in cand.parts:
        raise ValueError(f"Path traversal is not allowed in output_dir: {raw}")

    if cand.is_absolute():
        if cand.is_symlink():
            raise ValueError(f"Refusing symlink in output_dir: {cand}")
        resolved = cand.resolve(strict=False)
        if not is_within_directory(resolved, pack_root) or not is_within_directory(resolved, comfy_out):
            raise ValueError(
                f"output_dir must stay within ComfyUI's output/fablun directory ({pack_root})."
            )
        rel = resolved.relative_to(pack_root)
        _ensure_no_symlink_components(rel.parts, pack_root)
        target = pack_root / rel
    else:
        _ensure_no_symlink_components(cand.parts, pack_root)
        target = pack_root / cand
        resolved = target.resolve(strict=False)
        if not is_within_directory(resolved, pack_root) or not is_within_directory(resolved, comfy_out):
            raise ValueError(
                f"output_dir must stay within ComfyUI's output/fablun directory ({pack_root})."
            )

    target.mkdir(parents=True, exist_ok=True)
    final_resolved = target.resolve(strict=True)
    if target.is_symlink() or not is_within_directory(final_resolved, pack_root) or not is_within_directory(final_resolved, comfy_out):
        raise ValueError(f"Resolved output_dir escaped allowed directory: {target}")
    return final_resolved


def _resolve_safe_output_file(out_dir: Path, filename: str) -> Path:
    clean_name = str(filename or "").strip()
    if (
        not _SAFE_FILENAME_RE.fullmatch(clean_name)
        or Path(clean_name).name != clean_name
        or ".." in clean_name
    ):
        raise ValueError(f"Unsafe output filename: {filename}")
    pack_root = _pack_output_root()
    comfy_out = _comfy_output_root()
    if out_dir.is_symlink() or not is_within_directory(out_dir, pack_root) or not is_within_directory(out_dir, comfy_out):
        raise ValueError(f"Output directory escapes allowed root: {out_dir}")
    target = out_dir / clean_name
    if target.is_symlink():
        raise ValueError(f"Refusing symlink output file: {target}")
    resolved_target = target.resolve(strict=False)
    resolved_dir = out_dir.resolve(strict=False)
    if (
        resolved_target.parent != resolved_dir
        or not is_within_directory(resolved_target, pack_root)
        or not is_within_directory(resolved_target, comfy_out)
    ):
        raise ValueError(f"Output file escapes allowed directory: {target}")
    return target


def _resolve_allowed_video_path(video_path: str) -> Path:
    raw = str(video_path or "").strip()
    if not raw or "\x00" in raw or "://" in raw or raw.startswith("~"):
        raise ValueError("video_path must be a local path inside ComfyUI's input or output/fablun directory.")
    input_root, pack_output_root = _allowed_input_roots()
    cand = Path(raw)

    if cand.is_absolute():
        resolved = cand.resolve(strict=False)
        if not any(is_within_directory(resolved, root) and resolved != root for root in (input_root, pack_output_root)):
            raise ValueError(
                "video_path must reside inside ComfyUI's input directory or output/fablun directory."
            )
        if not resolved.exists():
            raise FileNotFoundError(f"Video file not found: {resolved}")
        st = resolved.stat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"video_path is not a regular file: {resolved}")
        return resolved

    if ".." in cand.parts:
        raise ValueError(f"Path traversal is not allowed in video_path: {raw}")

    for root in (input_root, pack_output_root):
        resolved = (root / cand).resolve(strict=False)
        if not is_within_directory(resolved, root) or resolved == root:
            raise ValueError(f"video_path escapes allowed ComfyUI directory: {raw}")
        if resolved.exists():
            st = resolved.stat()
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"video_path is not a regular file: {resolved}")
            return resolved

    raise FileNotFoundError(
        f"Video file not found inside ComfyUI input or output/fablun directory: {raw}"
    )


def _find_ffmpeg() -> str | None:
    candidates = [
        os.environ.get("FABLUN_FFMPEG_BIN", "").strip(),
        shutil.which("ffmpeg") or "",
        "/opt/homebrew/bin/ffmpeg",
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ]
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        p = Path(cand)
        if not p.is_file() or not os.access(p, os.X_OK):
            continue
        try:
            proc = subprocess.run(
                [cand, "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return cand
        except OSError:
            continue
    return None


def tensor_to_png_bytes(image_tensor: Any) -> bytes:
    """Convert a ComfyUI IMAGE tensor [B,H,W,C] or PIL Image into PNG bytes."""
    if isinstance(image_tensor, Image.Image):
        buf = io.BytesIO()
        image_tensor.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    arr = image_tensor
    if torch is not None and hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    elif hasattr(arr, "numpy"):
        arr = arr.numpy()

    if np is not None:
        np_arr = np.asarray(arr)
        if np_arr.ndim == 4:
            np_arr = np_arr[0]
        if np_arr.dtype.kind == "f":
            np_arr = np.clip(np_arr * 255.0, 0, 255).astype("uint8")
        else:
            np_arr = np.clip(np_arr, 0, 255).astype("uint8")
        pil_img = Image.fromarray(np_arr).convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()

    raise TypeError("Unsupported image object; expected torch.Tensor, numpy.ndarray, or PIL.Image.")


def png_bytes_to_tensor(png_bytes: bytes) -> Any:
    """Convert raw image bytes into a ComfyUI IMAGE tensor [1,H,W,3] float32 in [0,1]."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if np is None or torch is None:
        return img
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


class FablunVideoGenerate:
    """Generate video with Fablun across H3 Pro, H3 Max, MAGI-2, Seedance, Kling, and Veo."""

    CATEGORY = "Fablun/Video"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "task_id", "metadata_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (VIDEO_MODELS, {"default": "h3-pro"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "resolution": (["480p", "720p", "480P", "768P", "720P", "1080P"], {"default": "480p"}),
                "duration": ("INT", {"default": 5, "min": 4, "max": 30, "step": 1}),
                "aspect_ratio": (["16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "adaptive"], {"default": "16:9"}),
                "generate_audio": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "custom_model": ("STRING", {"default": ""}),
                "mode": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "output_dir": ("STRING", {"default": ""}),
            },
        }

    def run(
        self,
        model: str,
        prompt: str,
        resolution: str = "480p",
        duration: int = 5,
        aspect_ratio: str = "16:9",
        generate_audio: bool = True,
        seed: int = -1,
        first_frame: Any = None,
        last_frame: Any = None,
        custom_model: str = "",
        mode: str = "",
        api_key: str = "",
        output_dir: str = "",
        client: FablunClient | None = None,
    ) -> tuple[str, str, str]:
        cli = client or FablunClient(api_key=api_key)
        slug = str(custom_model or model).strip()
        first_uri = bytes_to_data_uri(tensor_to_png_bytes(first_frame), "image/png") if first_frame is not None else None
        last_uri = bytes_to_data_uri(tensor_to_png_bytes(last_frame), "image/png") if last_frame is not None else None

        created = cli.generate_video(
            model=slug,
            prompt=prompt,
            mode=mode,
            resolution=resolution,
            duration=duration,
            aspect_ratio=aspect_ratio,
            first_frame_data_uri=first_uri,
            last_frame_data_uri=last_uri,
            generate_audio=generate_audio,
            seed=seed,
        )
        task_id = validate_task_id(created.get("id") or created.get("request_id") or "")
        task = cli.wait_for_task(task_id)
        out_dir = _default_output_dir(output_dir)
        out_path = _resolve_safe_output_file(out_dir, f"{task_id}.mp4")
        saved = cli.download_task_media(task_id, task, out_path, allowed_output_root=_pack_output_root())
        return str(saved), task_id, json_dumps_pretty(task)


class FablunH3ProSwap:
    """Flagship H3 Pro Object & Character Video Swap ($0.025/s 480p)."""

    CATEGORY = "Fablun/Video"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_path", "task_id", "metadata_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "video_path": ("STRING", {"default": ""}),
                "ref_image_1": ("IMAGE",),
                "mode": (["object_swap", "character_swap", "preserve_scene"], {"default": "object_swap"}),
                "resolution": (["480p", "720p"], {"default": "480p"}),
                "duration": ([5, 10, 12], {"default": 5}),
                "ratio": (["16:9", "9:16", "1:1", "3:4", "4:3"], {"default": "16:9"}),
            },
            "optional": {
                "target": ("STRING", {"default": ""}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
                "generate_audio": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "api_key": ("STRING", {"default": ""}),
                "output_dir": ("STRING", {"default": ""}),
            },
        }

    def run(
        self,
        video_path: str,
        ref_image_1: Any,
        mode: str = "object_swap",
        resolution: str = "480p",
        duration: int = 5,
        ratio: str = "16:9",
        target: str = "",
        prompt: str = "",
        ref_image_2: Any = None,
        ref_image_3: Any = None,
        ref_image_4: Any = None,
        generate_audio: bool = True,
        seed: int = -1,
        api_key: str = "",
        output_dir: str = "",
        client: FablunClient | None = None,
    ) -> tuple[str, str, str]:
        cli = client or FablunClient(api_key=api_key)
        raw_video = str(video_path or "").strip()
        if raw_video.startswith("https://"):
            video_url = cli.upload_file(raw_video, "video/mp4")
        else:
            src_video = _resolve_allowed_video_path(raw_video)
            video_url = cli.upload_file(src_video, "video/mp4", allowed_dirs=_allowed_input_roots())

        ref_urls: list[str] = []
        for idx, img in enumerate((ref_image_1, ref_image_2, ref_image_3, ref_image_4), 1):
            if img is None:
                continue
            png_data = tensor_to_png_bytes(img)
            uploaded = cli.upload_media(png_data, f"ref_{idx}.png", "image/png")
            ref_urls.append(str(uploaded["url"]))

        created = cli.swap_video(
            video_url=video_url,
            ref_image_urls=ref_urls,
            mode=mode,
            target=target,
            prompt=prompt,
            resolution=resolution,
            duration=int(duration),
            ratio=ratio,
            generate_audio=generate_audio,
            seed=seed,
        )
        task_id = validate_task_id(created.get("id") or created.get("request_id") or "")
        task = cli.wait_for_task(task_id)
        out_dir = _default_output_dir(output_dir)
        out_path = _resolve_safe_output_file(out_dir, f"{task_id}.mp4")
        saved = cli.download_task_media(task_id, task, out_path, allowed_output_root=_pack_output_root())
        return str(saved), task_id, json_dumps_pretty(task)


class FablunImageGenerate:
    """Generate or edit images across H3 Image, FLUX 3, GPT Image 2, Nano Banana, and Seedream."""

    CATEGORY = "Fablun/Image"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "image_path", "task_id")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (IMAGE_MODELS, {"default": "flux-3"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "aspect_ratio": (["1:1", "16:9", "9:16", "4:3", "3:4"], {"default": "1:1"}),
                "size": (["1k-square", "1.5k-square", "2k-square", "4k-square", "1k-landscape", "1k-portrait"], {"default": "1k-square"}),
                "resolution": (["", "1K", "2K", "4K"], {"default": ""}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "custom_model": ("STRING", {"default": ""}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2147483647}),
                "api_key": ("STRING", {"default": ""}),
                "output_dir": ("STRING", {"default": ""}),
            },
        }

    def run(
        self,
        model: str,
        prompt: str,
        aspect_ratio: str = "1:1",
        size: str = "1k-square",
        resolution: str = "",
        reference_image: Any = None,
        custom_model: str = "",
        seed: int = -1,
        api_key: str = "",
        output_dir: str = "",
        client: FablunClient | None = None,
    ) -> tuple[Any, str, str]:
        cli = client or FablunClient(api_key=api_key)
        slug = str(custom_model or model).strip()
        ref_uri = bytes_to_data_uri(tensor_to_png_bytes(reference_image), "image/png") if reference_image is not None else None

        created = cli.generate_image(
            model=slug,
            prompt=prompt,
            size=size,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            reference_image_data_uri=ref_uri,
            seed=seed if seed >= 0 else None,
        )
        task_id = validate_task_id(created.get("id") or created.get("request_id") or "")
        task = cli.wait_for_task(task_id)
        out_dir = _default_output_dir(output_dir)
        out_path = _resolve_safe_output_file(out_dir, f"{task_id}.png")
        saved = cli.download_task_media(task_id, task, out_path, allowed_output_root=_pack_output_root())
        tensor = png_bytes_to_tensor(saved.read_bytes())
        return tensor, str(saved), task_id


class FablunExtractLastFrame:
    """Extract the first or last frame from an MP4 file for multi-shot video relay workflows."""

    CATEGORY = "Fablun/Utils"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frame_image", "frame_path")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "video_path": ("STRING", {"default": ""}),
                "position": (["last", "first"], {"default": "last"}),
            },
            "optional": {
                "output_dir": ("STRING", {"default": ""}),
            },
        }

    def run(
        self,
        video_path: str,
        position: str = "last",
        output_dir: str = "",
    ) -> tuple[Any, str]:
        pos = str(position or "").strip()
        if pos not in ("first", "last"):
            raise ValueError(f'Unsupported frame position "{position}". Use "first" or "last".')
        src = _resolve_allowed_video_path(video_path)
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise FileNotFoundError("ffmpeg binary not found; install ffmpeg to extract video frames.")

        out_dir = _default_output_dir(output_dir)
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", src.stem).strip("._-")[:80] or "frame"
        out_png = _resolve_safe_output_file(out_dir, f"{safe_stem}_{pos}.png")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_png = Path(tmp) / "frame.png"
            if pos == "first":
                cmd = [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(src),
                    "-vframes",
                    "1",
                    str(tmp_png),
                ]
            else:
                cmd = [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-sseof",
                    "-0.1",
                    "-i",
                    str(src),
                    "-update",
                    "1",
                    "-frames:v",
                    "1",
                    str(tmp_png),
                ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False)
            if proc.returncode != 0 or not tmp_png.is_file():
                # Fallback for very short (<0.1s) clips: take frame 0 if sseof fails.
                fallback_cmd = [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(src),
                    "-vframes",
                    "1",
                    str(tmp_png),
                ]
                proc2 = subprocess.run(fallback_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False)
                if proc2.returncode != 0 or not tmp_png.is_file():
                    err = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ffmpeg frame extraction failed: {err}")
            png_bytes = tmp_png.read_bytes()

        write_bytes_no_follow(out_png, png_bytes)
        return png_bytes_to_tensor(png_bytes), str(out_png)


class FablunQuoteModel:
    """Zero-cost live USD quote check before running generation workflows."""

    CATEGORY = "Fablun/Utils"
    FUNCTION = "run"
    RETURN_TYPES = ("FLOAT", "STRING")
    RETURN_NAMES = ("estimated_usd", "quote_json")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": (ALL_MODELS, {"default": "h3-pro"}),
                "resolution": ("STRING", {"default": "480p"}),
                "duration": ("INT", {"default": 5, "min": 0, "max": 30}),
                "aspect_ratio": ("STRING", {"default": "16:9"}),
            },
            "optional": {
                "custom_model": ("STRING", {"default": ""}),
                "prompt": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
            },
        }

    def run(
        self,
        model: str,
        resolution: str = "480p",
        duration: int = 5,
        aspect_ratio: str = "16:9",
        custom_model: str = "",
        prompt: str = "",
        api_key: str = "",
        client: FablunClient | None = None,
    ) -> tuple[float, str]:
        cli = client or FablunClient(api_key=api_key)
        slug = str(custom_model or model).strip()
        quote = cli.quote_model(
            model=slug,
            resolution=resolution,
            duration=duration,
            aspect_ratio=aspect_ratio,
            prompt=prompt or None,
        )
        est = quote.get("estimated_usd")
        if est is None and isinstance(quote.get("estimated_cost_micros"), int):
            est = quote["estimated_cost_micros"] / 1_000_000.0
        elif est is None and isinstance(quote.get("amount_micros"), int):
            est = quote["amount_micros"] / 1_000_000.0
        return float(est or 0.0), json_dumps_pretty(quote)


NODE_CLASS_MAPPINGS = {
    "FablunVideoGenerate": FablunVideoGenerate,
    "FablunH3ProSwap": FablunH3ProSwap,
    "FablunImageGenerate": FablunImageGenerate,
    "FablunExtractLastFrame": FablunExtractLastFrame,
    "FablunQuoteModel": FablunQuoteModel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FablunVideoGenerate": "Fablun Video Generate",
    "FablunH3ProSwap": "Fablun H3 Pro Swap (Object / Character)",
    "FablunImageGenerate": "Fablun Image Generate",
    "FablunExtractLastFrame": "Fablun Extract Video Frame",
    "FablunQuoteModel": "Fablun Quote Model (USD)",
}
