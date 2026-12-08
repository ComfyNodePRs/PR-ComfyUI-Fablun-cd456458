"""Fablun /api/v3/* Python client for ComfyUI custom nodes."""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Sequence
from urllib.parse import urljoin, urlsplit
import uuid

import requests

DEFAULT_BASE_URL = "https://fablun.com"
ALLOWED_API_HOSTS = frozenset({"fablun.com"})
ALLOWED_MEDIA_HOSTS = frozenset(
    {
        "fablun.com",
        "appfab-dev-sg-20261106-n6x7.s3.ap-southeast-1.amazonaws.com",
        "appfab-dev-sg-20261106-n6x7.s3.amazonaws.com",
        "fablun-storage-test-bj-20261115-1517814674.cos.ap-beijing.myqcloud.com",
    }
)
ALLOWED_MEDIA_HOST_SUFFIXES = (".fablun.com",)
ALLOWED_S3_PATH_STYLE_HOST = "s3.ap-southeast-1.amazonaws.com"
ALLOWED_S3_BUCKET_PREFIX = "/appfab-dev-sg-20261106-n6x7/"
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_MEDIA_DOWNLOAD_BYTES = 512 * 1024 * 1024
MAX_MEDIA_REDIRECTS = 5
_TASK_ID_RE = re.compile(r"^(?:cgt-|gen_|img_)[A-Za-z0-9_-]{1,120}$")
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


def validate_task_id(task_id: str) -> str:
    """Validate task_id as a safe plain token with a recognized Fablun prefix."""
    clean = str(task_id or "").strip()
    if not _TASK_ID_RE.fullmatch(clean):
        raise ValueError(
            f'Invalid task ID "{clean}". Expected cgt-, gen_, or img_ followed by plain alphanumeric, underscore, or hyphen characters.'
        )
    return clean


def detect_task_kind(task_id: str) -> str:
    clean = validate_task_id(task_id)
    if clean.startswith("cgt-"):
        return "ark"
    if clean.startswith("gen_"):
        return "router"
    return "image"


def _has_control_or_space(value: str) -> bool:
    return any(ch.isspace() or ord(ch) < 32 for ch in value)


def _normalized_hostname(hostname: str | None) -> str:
    return (hostname or "").rstrip(".").lower()


def validate_api_base_url(base_url: str | None) -> str:
    """Pin API requests strictly to the official https://fablun.com host."""
    raw = (base_url or "").strip()
    if not raw:
        return DEFAULT_BASE_URL
    if _has_control_or_space(raw):
        raise ValueError("Invalid API base URL: whitespace or control characters are not allowed.")
    parsed = urlsplit(raw)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid port in API base URL.") from exc
    host = _normalized_hostname(parsed.hostname)
    if (
        parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or port not in (None, 443)
        or host not in ALLOWED_API_HOSTS
        or parsed.path not in ("", "/", "/api/v3", "/api/v3/")
    ):
        raise ValueError(
            f"Disallowed API base URL. Only {DEFAULT_BASE_URL} is permitted."
        )
    return f"https://{host}"


def validate_remote_https_url(url: str) -> str:
    """Validate an https:// media URL provided directly as an input."""
    raw = str(url or "").strip()
    if not raw or _has_control_or_space(raw):
        raise ValueError("Invalid HTTPS media URL.")
    parsed = urlsplit(raw)
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid port in HTTPS media URL.") from exc
    if (
        parsed.scheme != "https"
        or not _normalized_hostname(parsed.hostname)
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Media URL must be a valid https:// URL without userinfo.")
    return raw


def validate_media_url(url: str) -> str:
    """Allow result media downloads only over HTTPS from approved Fablun/storage hosts."""
    raw = str(url or "").strip()
    if not raw or _has_control_or_space(raw):
        raise FablunApiError("Disallowed or malformed media URL.", code="disallowed_media_url")
    parsed = urlsplit(raw)
    try:
        port = parsed.port
    except ValueError:
        raise FablunApiError("Invalid port in media URL.", code="disallowed_media_url") from None
    host = _normalized_hostname(parsed.hostname)
    if (
        parsed.scheme != "https"
        or not host
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or host == "localhost"
    ):
        raise FablunApiError("Media downloads require an https:// URL on an allowed host.", code="disallowed_media_url")
    try:
        ipaddress.ip_address(host)
        raise FablunApiError("Direct IP addresses are not allowed for media downloads.", code="disallowed_media_url")
    except ValueError:
        pass

    allowed = (
        host in ALLOWED_MEDIA_HOSTS
        or any(host.endswith(suffix) and len(host) > len(suffix) for suffix in ALLOWED_MEDIA_HOST_SUFFIXES)
        or (host == ALLOWED_S3_PATH_STYLE_HOST and parsed.path.startswith(ALLOWED_S3_BUCKET_PREFIX))
    )
    if not allowed:
        raise FablunApiError(f"Disallowed media download host: {host}", code="disallowed_media_url")
    return raw


def is_within_directory(path: Path, root: Path) -> bool:
    """Return True if path resolves inside (or equal to) root."""
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def write_bytes_no_follow(path: Path, data: bytes) -> None:
    """Write bytes to path without following a symlink at the destination."""
    if path.is_symlink():
        raise ValueError(f"Refusing to write to symlink destination: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _validate_output_target(output_path: Path, allowed_output_root: Path | None) -> Path:
    if output_path.is_symlink():
        raise ValueError(f"Refusing symlink output file: {output_path}")
    if allowed_output_root is None:
        return output_path.resolve(strict=False)
    root = Path(allowed_output_root)
    if root.is_symlink():
        raise ValueError(f"Refusing symlink output root: {root}")
    resolved_root = root.resolve(strict=False)
    resolved_out = output_path.resolve(strict=False)
    if (
        not is_within_directory(resolved_out, resolved_root)
        or resolved_out == resolved_root
        or not is_within_directory(resolved_out.parent, resolved_root)
    ):
        raise ValueError(f"Output path escapes allowed output root: {output_path}")
    for ancestor in [output_path, *output_path.parents]:
        if ancestor == root or ancestor.resolve(strict=False) == resolved_root:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Refusing symlink in output path: {ancestor}")
    return resolved_out


def _extract_structured_error_message(payload: dict[str, Any] | None, status_code: int) -> str:
    if isinstance(payload, dict):
        err_obj = payload.get("error") if isinstance(payload.get("error"), dict) else payload
        if isinstance(err_obj, dict):
            detail = err_obj.get("message") or err_obj.get("detail")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()[:300]
    return f"HTTP {status_code}"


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
        self.api_key = resolved_key
        self.base_url = validate_api_base_url(base_url)
        self.max_retries = max(0, int(max_retries))
        self.timeout_sec = float(timeout_sec)
        self.session = session or requests.Session()
        self._upload_cache: dict[str, dict[str, Any]] = {}

    def _require_official_api_url(self, url: str) -> None:
        parsed = urlsplit(url)
        try:
            port = parsed.port
        except ValueError:
            raise FablunApiError("Invalid API URL port.", code="disallowed_api_url") from None
        host = _normalized_hostname(parsed.hostname)
        if (
            parsed.scheme != "https"
            or parsed.username
            or parsed.password
            or port not in (None, 443)
            or host not in ALLOWED_API_HOSTS
        ):
            raise FablunApiError(
                f"Refusing to send API credentials to non-official host: {host or url}",
                code="disallowed_api_url",
            )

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
        self._require_official_api_url(url)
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
                allow_redirects=False,
            )
            if 300 <= res.status_code < 400:
                raise FablunApiError(
                    f"Unexpected redirect (HTTP {res.status_code}) from API endpoint.",
                    status=res.status_code,
                    code="unexpected_redirect",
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
                msg = _extract_structured_error_message(payload, res.status_code)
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
        self._require_official_api_url(url)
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
                allow_redirects=False,
            )
            if 300 <= res.status_code < 400:
                raise FablunApiError(
                    f"Unexpected redirect (HTTP {res.status_code}) from upload endpoint.",
                    status=res.status_code,
                    code="unexpected_redirect",
                )
            if res.status_code in (429, 502, 503) and attempt < self.max_retries:
                attempt += 1
                time.sleep(min(2.0 ** (attempt - 1), 8.0))
                continue
            if not res.ok:
                try:
                    err = res.json()
                    msg = _extract_structured_error_message(err if isinstance(err, dict) else None, res.status_code)
                except Exception:
                    msg = f"HTTP {res.status_code}"
                raise FablunApiError(msg, status=res.status_code, code=f"http_{res.status_code}")
            payload = res.json()
            if use_cache and payload.get("url"):
                self._upload_cache[cache_key] = {**payload, "_cached_until": now + 3600.0}
            return {**payload, "cached": False}

    def upload_file(
        self,
        file_path: str | Path,
        mime: str,
        *,
        allowed_dirs: Sequence[Path] | None = None,
    ) -> str:
        clean = str(file_path or "").strip()
        if clean.startswith("https://"):
            return validate_remote_https_url(clean)
        if "://" in clean:
            raise ValueError(f"Media URL must use https:// (got {clean})")
        if not clean or "\x00" in clean or clean.startswith("~"):
            raise ValueError("Invalid local media file path.")
        if not allowed_dirs:
            raise ValueError("allowed_dirs must be provided for local file uploads.")

        resolved_roots = [Path(d).resolve(strict=False) for d in allowed_dirs]
        resolved = Path(clean).resolve(strict=False)
        if not any(is_within_directory(resolved, root) and resolved != root for root in resolved_roots):
            raise ValueError(f"Local media file must reside inside allowed directories: {clean}")
        if not resolved.exists():
            raise FileNotFoundError(f"Local media file not found: {resolved}")
        st = resolved.stat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Local media path is not a regular file: {resolved}")
        if st.st_size > MAX_UPLOAD_BYTES:
            raise ValueError(f"Local media file exceeds {MAX_UPLOAD_BYTES} bytes limit: {resolved}")
        res = self.upload_media(resolved.read_bytes(), resolved.name, mime)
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
        clean = validate_task_id(task_id)
        kind = detect_task_kind(clean)
        if kind == "ark":
            return self.request("GET", f"/api/v3/contents/generations/tasks/{clean}")
        if kind == "router":
            return self.request("GET", f"/api/v3/generations/{clean}")
        return self.request("GET", f"/api/v3/images/tasks/{clean}")

    def wait_for_task(
        self,
        task_id: str,
        *,
        poll_interval_sec: float = 3.0,
        timeout_sec: float = 900.0,
    ) -> dict[str, Any]:
        clean = validate_task_id(task_id)
        deadline = time.monotonic() + float(timeout_sec)
        while True:
            task = self.get_task(clean)
            if task.get("status") in TERMINAL_STATUSES:
                return task
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for task {clean} (last status={task.get('status')}).")
            wait_s = max(0.05, float(task.get("poll_after_seconds") or poll_interval_sec))
            time.sleep(wait_s)

    def resolve_download_url(self, task_id: str, task: dict[str, Any]) -> str | None:
        clean = validate_task_id(task_id)
        kind = detect_task_kind(clean)
        if kind == "router":
            return f"{self.base_url}/api/v3/generations/{clean}/media"
        if kind == "ark":
            return (task.get("content") or {}).get("video_url")
        return task.get("image_url")

    def download_task_media(
        self,
        task_id: str,
        task: dict[str, Any],
        output_path: Path,
        *,
        allowed_output_root: Path | None = None,
    ) -> Path:
        clean = validate_task_id(task_id)
        self.require_key()
        raw_out = Path(output_path)
        _validate_output_target(raw_out, allowed_output_root)

        if task.get("status") != "succeeded":
            err = task.get("error") or {}
            msg = err.get("message") if isinstance(err, dict) else str(err or "")
            raise FablunApiError(
                f"Task {clean} did not succeed (status={task.get('status')}): {msg}",
                code="task_failed",
                request_id=clean,
            )
        media_url = self.resolve_download_url(clean, task)
        if not media_url:
            raise FablunApiError(f"No media URL found for completed task {clean}.", code="missing_media")

        current_url = validate_media_url(media_url)
        data: bytes | None = None
        for _ in range(MAX_MEDIA_REDIRECTS + 1):
            parsed = urlsplit(current_url)
            host = _normalized_hostname(parsed.hostname)
            headers = {"User-Agent": USER_AGENT}
            if host in ALLOWED_API_HOSTS and parsed.path.startswith("/api/"):
                self._require_official_api_url(current_url)
                headers["Authorization"] = f"Bearer {self.api_key}"

            res = self.session.get(
                current_url,
                headers=headers,
                timeout=max(self.timeout_sec, 120.0),
                allow_redirects=False,
                stream=True,
            )
            try:
                if res.status_code in (301, 302, 303, 307, 308):
                    location = res.headers.get("Location")
                    if not location:
                        raise FablunApiError(
                            f"Redirect missing Location header when downloading {clean}.",
                            status=res.status_code,
                            code="invalid_redirect",
                        )
                    current_url = validate_media_url(urljoin(current_url, location))
                    continue

                if not res.ok:
                    raise FablunApiError(
                        f"Failed to download media for {clean}: HTTP {res.status_code}",
                        status=res.status_code,
                    )

                buf = bytearray()
                for chunk in res.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    buf.extend(chunk)
                    if len(buf) > MAX_MEDIA_DOWNLOAD_BYTES:
                        raise FablunApiError(
                            f"Downloaded media exceeds {MAX_MEDIA_DOWNLOAD_BYTES} bytes limit.",
                            code="media_too_large",
                        )
                data = bytes(buf)
                break
            finally:
                res.close()

        if data is None:
            raise FablunApiError(
                f"Exceeded maximum redirects ({MAX_MEDIA_REDIRECTS}) downloading media for {clean}.",
                code="too_many_redirects",
            )

        out = _validate_output_target(raw_out, allowed_output_root)
        out.parent.mkdir(parents=True, exist_ok=True)
        out = _validate_output_target(raw_out, allowed_output_root)
        write_bytes_no_follow(out, data)
        return out


def json_dumps_pretty(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
