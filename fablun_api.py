"""Fablun /api/v3/* Python client for ComfyUI custom nodes."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any
import uuid

import requests

DEFAULT_BASE_URL = "https://fablun.com"
USER_AGENT = "ComfyUI-Fablun/0.1.0"
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "expired"})
NATIVE_VIDEO_MODELS = frozenset({"h3-pro", "h3-standard"})
NATIVE_IMAGE_MODELS = frozenset({"h3-image"})
H3_PRO_RATES_USD_PER_SEC = {"480p": 0.025, "720p": 0.052}

SWAP_MODE_ALIASES = {
    "object": "object_swap",
    "object_swap": "object_swap",
    "character": "character_swap",
    "character_swap": "character_swap",
    "preserve_scene": "preserve_scene",
}

VIDEO_MODELS = [
    "h3-pro",
    "h3-max",
    "h3-max-turbo",
    "magi-2",
    "seedance-2.5",
    "seedance-2.5-flash",
    "seedance-2.0",
    "kling-4.0",
    "kling-3-pro",
    "veo-3.1",
    "veo-3.1-fast",
    "veo-3.1-lite",
    "gemini-omni-1.2-flash",
    "h3-standard",
]

IMAGE_MODELS = [
    "h3-image",
    "flux-3",
    "gpt-image-2",
    "nano-banana-2.1",
    "nano-banana-pro",
    "seedream-5.5",
    "kling-image-4.0",
]

ALL_MODELS = VIDEO_MODELS + IMAGE_MODELS


class FablunApiError(RuntimeError):
    """Structured error raised when Fablun API requests fail."""

    def __init__(
        self,
        message: str,
        *,
        status: int = 0,
        code: str = "api_error",
        request_id: str = "",
        retryable: bool = False,
        topup_url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.retryable = retryable
        self.topup_url = topup_url


def detect_task_kind(task_id: str) -> str:
    clean = str(task_id or "").strip()
    if clean.startswith("cgt-"):
        return "ark"
    if clean.startswith("gen_"):
        return "router"
    if clean.startswith("img_"):
        return "image"
    raise ValueError(
        f'Unrecognized task ID "{clean}". Expected prefix cgt- (H3 video/swap), gen_ (unified router), or img_ (H3 image).'
    )


def normalize_swap_mode(mode: str | None) -> str:
    if not mode:
        return "preserve_scene"
    norm = SWAP_MODE_ALIASES.get(str(mode).strip().lower())
    if not norm:
        raise ValueError(
            f'Unsupported swap mode "{mode}". Use object_swap, character_swap, or preserve_scene.'
        )
    return norm


def bytes_to_data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


class FablunClient:
    """Thin client wrapping Fablun's canonical /api/v3/* endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        max_retries: int = 2,
        timeout_sec: float = 60.0,
        session: requests.Session | None = None,
    ) -> None:
        resolved_key = (api_key or os.environ.get("FABLUN_API_KEY") or "").strip()
        resolved_base = (base_url or os.environ.get("FABLUN_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        if resolved_base.endswith("/api/v3"):
            resolved_base = resolved_base[: -len("/api/v3")]
        self.api_key = resolved_key
        self.base_url = resolved_base or DEFAULT_BASE_URL
        self.max_retries = max(0, int(max_retries))
        self.timeout_sec = float(timeout_sec)
        self.session = session or requests.Session()
        self._upload_cache: dict[str, dict[str, Any]] = {}

    def require_key(self) -> None:
        if not self.api_key:
            raise FablunApiError(
                "Missing Fablun API key. Pass api_key or set FABLUN_API_KEY (get a key with $1.00 free H3 Pro credit at https://fablun.com/dashboard).",
                status=401,
                code="missing_api_key",
            )

    def _make_idempotency_key(self, provided: str | None = None) -> str:
        if provided:
            return str(provided).strip()[:128]
        return f"comfyui-{uuid.uuid4()}"

    def request(
        self,
        method: str,
        api_path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        require_auth: bool = True,
    ) -> dict[str, Any]:
        if require_auth:
            self.require_key()

        url = f"{self.base_url}{api_path if api_path.startswith('/') else '/' + api_path}"
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if require_auth and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key

        attempt = 0
        while True:
            res = self.session.request(
                method,
                url,
                headers=headers,
                json=json_body,
                params=params,
                timeout=self.timeout_sec,
            )
            retry_after_raw = res.headers.get("Retry-After")
            retry_after = float(retry_after_raw) if retry_after_raw and retry_after_raw.isdigit() else None

            if res.status_code in (429, 502, 503) and attempt < self.max_retries:
                attempt += 1
                delay = min(retry_after, 10.0) if retry_after else min(2.0 ** (attempt - 1), 8.0)
                time.sleep(delay)
                continue

            payload: dict[str, Any] | None = None
            try:
                payload = res.json() if res.text else {}
            except ValueError:
                payload = None

            if not res.ok:
                err_obj = (payload or {}).get("error") or payload or {}
                if not isinstance(err_obj, dict):
                    err_obj = {}
                msg = str(err_obj.get("message") or err_obj.get("detail") or (res.text or f"HTTP {res.status_code}")[:300])
                code = str(err_obj.get("code") or f"http_{res.status_code}")
                req_id = str(err_obj.get("request_id") or res.headers.get("x-request-id") or "")
                topup_url = f"{self.base_url}/topup" if res.status_code == 402 else None
                if res.status_code == 402 and "/contents/generations/" not in api_path:
                    msg += f" (Top up pay-as-you-go from $5 at {topup_url} to unlock all models; $1.00 free credit covers h3-pro only.)"
                elif res.status_code == 402:
                    msg += f" (Top up at {topup_url} to continue.)"
                raise FablunApiError(
                    msg,
                    status=res.status_code,
                    code=code,
                    request_id=req_id,
                    retryable=res.status_code in (429, 502, 503),
                    topup_url=topup_url,
                )

            return payload if isinstance(payload, dict) else {"data": payload}

    def upload_media(self, data: bytes, filename: str, mime: str, *, use_cache: bool = True) -> dict[str, Any]:
        self.require_key()
        sha = hashlib.sha256(data).hexdigest()
        key_fp = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:12]
        cache_key = f"{self.base_url}|{key_fp}|{sha}"

        now = time.time()
        if use_cache and cache_key in self._upload_cache:
            cached = self._upload_cache[cache_key]
            expires_at = float(cached.get("_cached_until") or 0)
            if expires_at > now:
                return {**cached, "cached": True}

        url = f"{self.base_url}/api/v3/uploads"
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": USER_AGENT,
        }
        attempt = 0
        while True:
            res = self.session.post(
                url,
                headers=headers,
                files={"file": (filename, data, mime)},
                timeout=max(self.timeout_sec, 120.0),
            )
            if res.status_code in (429, 502, 503) and attempt < self.max_retries:
                attempt += 1
                time.sleep(min(2.0 ** (attempt - 1), 8.0))
                continue
            if not res.ok:
                try:
                    err = res.json()
                    msg = (err.get("error") or err).get("message") or res.text[:300]
                except Exception:
                    msg = res.text[:300] or f"HTTP {res.status_code}"
                raise FablunApiError(msg, status=res.status_code, code=f"http_{res.status_code}")
            payload = res.json()
            if use_cache and payload.get("url"):
                self._upload_cache[cache_key] = {**payload, "_cached_until": now + 3600.0}
            return {**payload, "cached": False}

    def upload_file(self, file_path: str | Path, mime: str) -> str:
        clean = str(file_path).strip()
        if clean.startswith("https://"):
            return clean
        if clean.startswith("http://"):
            raise ValueError(f"Media URL must use https:// (got {clean})")
        p = Path(clean).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Local media file not found: {p}")
        res = self.upload_media(p.read_bytes(), p.name, mime)
        return str(res["url"])

    def quote_model(
        self,
        *,
        model: str,
        mode: str | None = None,
        resolution: str | None = None,
        duration: int | None = None,
        aspect_ratio: str | None = None,
        prompt: str | None = None,
    ) -> dict[str, Any]:
        slug = str(model or "").strip()
        if not slug:
            raise ValueError("Model is required for quote.")

        if slug in NATIVE_VIDEO_MODELS:
            res = (resolution or "480p").lower()
            dur = int(duration or 5)
            rate = H3_PRO_RATES_USD_PER_SEC.get(res)
            if rate is None:
                raise ValueError(f'Unsupported resolution "{resolution}" for {slug}. Use 480p or 720p.')
            total = round(rate * dur, 6)
            return {
                "model": slug,
                "protocol": "ark",
                "mode": mode or "text-to-video",
                "resolution": res,
                "duration": dur,
                "aspect_ratio": aspect_ratio or "16:9",
                "currency": "USD",
                "rate_per_second_usd": rate,
                "estimated_usd": total,
                "amount_micros": round(total * 1_000_000),
                "source": "published_rate",
            }

        if slug in NATIVE_IMAGE_MODELS:
            return self.request("GET", "/api/v3/images/models")

        params: dict[str, Any] = {"model": slug}
        if mode:
            params["mode"] = mode
        if resolution:
            params["resolution"] = resolution
        if duration is not None and duration > 0:
            params["duration"] = int(duration)
        if aspect_ratio:
            params["aspect_ratio"] = aspect_ratio
        if prompt:
            body = dict(params)
            body["prompt"] = prompt.strip()
            return self.request("POST", "/api/v3/generations/quote", json_body=body)
        return self.request("GET", "/api/v3/generations/quote", params=params)

    def generate_video(
        self,
        *,
        model: str,
        prompt: str,
        mode: str = "",
        resolution: str = "",
        duration: int = 5,
        aspect_ratio: str = "16:9",
        first_frame_data_uri: str | None = None,
        last_frame_data_uri: str | None = None,
        generate_audio: bool = True,
        seed: int = -1,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        slug = str(model or "").strip()
        clean_prompt = str(prompt or "").strip()
        if not slug:
            raise ValueError("Model is required.")
        if not clean_prompt:
            raise ValueError("Prompt is required.")
        idem = self._make_idempotency_key(idempotency_key)

        if slug in NATIVE_VIDEO_MODELS:
            content: list[dict[str, Any]] = [{"type": "text", "text": clean_prompt}]
            if first_frame_data_uri:
                content.append({"type": "image_url", "image_url": {"url": first_frame_data_uri}, "role": "first_frame"})
            if last_frame_data_uri:
                content.append({"type": "image_url", "image_url": {"url": last_frame_data_uri}, "role": "last_frame"})
            body = {
                "model": slug,
                "content": content,
                "resolution": (resolution or "480p").lower(),
                "duration": int(duration or 5),
                "ratio": aspect_ratio or "16:9",
                "generate_audio": bool(generate_audio),
                "seed": int(seed),
            }
            return self.request("POST", "/api/v3/contents/generations/tasks", json_body=body, idempotency_key=idem)

        body = {
            "model": slug,
            "prompt": clean_prompt,
        }
        if mode:
            body["mode"] = mode
        if resolution:
            body["resolution"] = resolution
        if duration:
            body["duration"] = int(duration)
        if aspect_ratio:
            body["aspect_ratio"] = aspect_ratio
        if first_frame_data_uri:
            if first_frame_data_uri.startswith("https://"):
                body["image_url"] = first_frame_data_uri
            else:
                body["image_base64"] = first_frame_data_uri
        if last_frame_data_uri:
            if last_frame_data_uri.startswith("https://"):
                body["last_image_url"] = last_frame_data_uri
            else:
                body["last_image_base64"] = last_frame_data_uri

        return self.request("POST", "/api/v3/generations", json_body=body, idempotency_key=idem)

    def swap_video(
        self,
        *,
        video_url: str,
        ref_image_urls: list[str],
        mode: str = "object_swap",
        target: str = "",
        prompt: str = "",
        resolution: str = "480p",
        duration: int = 5,
        ratio: str = "16:9",
        generate_audio: bool = True,
        seed: int = -1,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        ref_mode = normalize_swap_mode(mode)
        if not video_url:
            raise ValueError("Source video URL or file is required.")
        if not 1 <= len(ref_image_urls) <= 4:
            raise ValueError("Provide between 1 and 4 reference images.")

        content: list[dict[str, Any]] = []
        clean_prompt = str(prompt or "").strip()
        if clean_prompt:
            content.append({"type": "text", "text": clean_prompt})
        content.append({"type": "video_url", "video_url": {"url": video_url}, "role": "reference_video"})
        for u in ref_image_urls:
            content.append({"type": "image_url", "image_url": {"url": u}, "role": "reference_image"})

        body: dict[str, Any] = {
            "model": "h3-pro",
            "reference_mode": ref_mode,
            "content": content,
            "resolution": (resolution or "480p").lower(),
            "duration": int(duration or 5),
            "ratio": ratio or "16:9",
            "generate_audio": bool(generate_audio),
            "seed": int(seed),
        }
        if ref_mode != "character_swap" and target and str(target).strip():
            body["reference_target"] = str(target).strip()[:200]

        return self.request(
            "POST",
            "/api/v3/contents/generations/tasks",
            json_body=body,
            idempotency_key=self._make_idempotency_key(idempotency_key),
        )

    def generate_image(
        self,
        *,
        model: str,
        prompt: str,
        size: str = "1k-square",
        aspect_ratio: str = "1:1",
        resolution: str = "",
        reference_image_data_uri: str | None = None,
        seed: int | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        slug = str(model or "").strip()
        clean_prompt = str(prompt or "").strip()
        if not slug:
            raise ValueError("Model is required.")
        if not clean_prompt:
            raise ValueError("Prompt is required.")
        idem = self._make_idempotency_key(idempotency_key)

        if slug in NATIVE_IMAGE_MODELS:
            body: dict[str, Any] = {
                "model": "h3-image",
                "prompt": clean_prompt,
                "size": size or "1k-square",
                "output_format": "png",
            }
            if seed is not None and seed >= 0:
                body["seed"] = int(seed)
            if reference_image_data_uri:
                body["reference_image"] = reference_image_data_uri
            return self.request("POST", "/api/v3/images/generations", json_body=body, idempotency_key=idem)

        body = {
            "model": slug,
            "prompt": clean_prompt,
        }
        if resolution:
            body["resolution"] = resolution
        if aspect_ratio:
            body["aspect_ratio"] = aspect_ratio
        if reference_image_data_uri:
            if reference_image_data_uri.startswith("https://"):
                body["image_url"] = reference_image_data_uri
            else:
                body["image_base64"] = reference_image_data_uri
        return self.request("POST", "/api/v3/generations", json_body=body, idempotency_key=idem)

    def get_task(self, task_id: str) -> dict[str, Any]:
        kind = detect_task_kind(task_id)
        if kind == "ark":
            return self.request("GET", f"/api/v3/contents/generations/tasks/{task_id}")
        if kind == "router":
            return self.request("GET", f"/api/v3/generations/{task_id}")
        return self.request("GET", f"/api/v3/images/tasks/{task_id}")

    def wait_for_task(
        self,
        task_id: str,
        *,
        poll_interval_sec: float = 3.0,
        timeout_sec: float = 900.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + float(timeout_sec)
        while True:
            task = self.get_task(task_id)
            if task.get("status") in TERMINAL_STATUSES:
                return task
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for task {task_id} (last status={task.get('status')}).")
            wait_s = max(0.05, float(task.get("poll_after_seconds") or poll_interval_sec))
            time.sleep(wait_s)

    def resolve_download_url(self, task_id: str, task: dict[str, Any]) -> str | None:
        kind = detect_task_kind(task_id)
        if kind == "router":
            return f"{self.base_url}/api/v3/generations/{task_id}/media"
        if kind == "ark":
            return (task.get("content") or {}).get("video_url")
        return task.get("image_url")

    def download_task_media(self, task_id: str, task: dict[str, Any], output_path: Path) -> Path:
        self.require_key()
        if task.get("status") != "succeeded":
            err = task.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err or "")
            raise FablunApiError(
                f"Task {task_id} did not succeed (status={task.get('status')}): {msg}",
                code="task_failed",
                request_id=task_id,
            )
        media_url = self.resolve_download_url(task_id, task)
        if not media_url:
            raise FablunApiError(f"No media URL found for completed task {task_id}.", code="missing_media")

        headers = {"User-Agent": USER_AGENT}
        if media_url.startswith(self.base_url):
            headers["Authorization"] = f"Bearer {self.api_key}"

        res = self.session.get(media_url, headers=headers, timeout=max(self.timeout_sec, 120.0))
        if not res.ok:
            raise FablunApiError(
                f"Failed to download media for {task_id}: HTTP {res.status_code}",
                status=res.status_code,
            )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(res.content)
        return out


def json_dumps_pretty(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
