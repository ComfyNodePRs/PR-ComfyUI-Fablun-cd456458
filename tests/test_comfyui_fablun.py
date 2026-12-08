"""Unit tests for ComfyUI-Fablun custom nodes against a local mock HTTP server."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from urllib.parse import urlsplit

from PIL import Image
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fablun_api import (  # noqa: E402
    DEFAULT_BASE_URL,
    FablunApiError,
    FablunClient,
    validate_api_base_url,
    validate_media_url,
    validate_task_id,
)
from nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    FablunExtractLastFrame,
    FablunH3ProSwap,
    FablunImageGenerate,
    FablunQuoteModel,
    FablunVideoGenerate,
    _find_ffmpeg,
)


def _sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(24, 180, 96)).save(buf, format="PNG")
    return buf.getvalue()


class _LocalMockAdapter(requests.adapters.BaseAdapter):
    """Test-only transport forwarding HTTPS Fablun/storage URLs to the local mock server."""

    def __init__(self, target_origin: str, log: list[dict]) -> None:
        super().__init__()
        self.target_origin = target_origin.rstrip("/")
        self.log = log
        self._inner = requests.adapters.HTTPAdapter()

    def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
        parsed = urlsplit(request.url)
        self.log.append(
            {
                "method": request.method,
                "scheme": parsed.scheme,
                "host": parsed.hostname,
                "path": parsed.path,
                "query": parsed.query,
                "headers": {k.lower(): v for k, v in request.headers.items()},
            }
        )
        proxied = request.copy()
        path_qs = parsed.path or "/"
        if parsed.query:
            path_qs += f"?{parsed.query}"
        proxied.url = f"{self.target_origin}{path_qs}"
        proxied.headers["X-Original-Host"] = parsed.hostname or ""
        return self._inner.send(proxied, stream=stream, timeout=timeout, verify=False, cert=None, proxies=None)

    def close(self) -> None:
        self._inner.close()


class _MockFablunState:
    def __init__(self) -> None:
        self.requests_seen: list[tuple[str, str, dict | None]] = []
        self.upload_calls = 0
        self.force_402 = False
        self.force_500_html = False
        self.force_api_redirect = False
        self.ark_task_id = "cgt-202612080001"
        self.ark_video_url = "https://fablun.com/media/cgt-202612080001.mp4"
        self.media_redirect_location: str | None = (
            "https://appfab-dev-sg-20261106-n6x7.s3.ap-southeast-1.amazonaws.com/videos/cgt-202612080001.mp4?sig=1"
        )
        self.image_url = "https://cdn.fablun.com/media/images/img_202612080003.png"


def _make_handler(state: _MockFablunState):
    png_bytes = _sample_png_bytes()
    mp4_bytes = b"\x00\x00\x00\x1cftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 64

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_POST(self) -> None:  # noqa: N802
            if state.force_api_redirect:
                self.send_response(307)
                self.send_header("Location", "https://evil.example/steal-key")
                self.end_headers()
                return

            if state.force_500_html:
                raw = b"<html><body>SECRET_INTERNAL_TRACEBACK_DO_NOT_LEAK</body></html>"
                self.send_response(500)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/api/v3/uploads":
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                state.upload_calls += 1
                state.requests_seen.append(("POST", self.path, None))
                self._send_json(
                    200,
                    {
                        "id": f"up_{state.upload_calls}",
                        "url": f"https://uploads.fablun.com/u{state.upload_calls}.bin",
                        "expires_at": "2099-01-01T00:00:00Z",
                    },
                )
                return

            body = self._read_json()
            state.requests_seen.append(("POST", self.path, body))
            if state.force_402:
                self._send_json(402, {"error": {"code": "insufficient_balance", "message": "Insufficient balance"}})
                return

            if self.path == "/api/v3/contents/generations/tasks":
                self._send_json(200, {"id": state.ark_task_id, "status": "queued"})
            elif self.path == "/api/v3/generations":
                self._send_json(200, {"id": "gen_202612080002", "status": "queued"})
            elif self.path == "/api/v3/images/generations":
                self._send_json(200, {"id": "img_202612080003", "status": "queued"})
            elif self.path == "/api/v3/generations/quote":
                self._send_json(
                    200,
                    {
                        "model": body.get("model"),
                        "currency": "USD",
                        "estimated_cost_micros": 209000,
                        "estimated_usd": 0.209,
                    },
                )
            else:
                self._send_json(404, {"error": {"message": "Not found"}})

        def do_GET(self) -> None:  # noqa: N802
            state.requests_seen.append(("GET", self.path, None))
            if self.path == "/api/v3/contents/generations/tasks/cgt-202612080001":
                self._send_json(
                    200,
                    {
                        "id": "cgt-202612080001",
                        "status": "succeeded",
                        "content": {"video_url": state.ark_video_url},
                    },
                )
            elif self.path == "/api/v3/generations/gen_202612080002":
                self._send_json(200, {"id": "gen_202612080002", "status": "succeeded"})
            elif self.path == "/api/v3/images/tasks/img_202612080003":
                self._send_json(
                    200,
                    {
                        "id": "img_202612080003",
                        "status": "succeeded",
                        "image_url": state.image_url,
                    },
                )
            elif self.path == "/media/cgt-202612080001.mp4":
                if state.media_redirect_location:
                    self.send_response(307)
                    self.send_header("Location", state.media_redirect_location)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.end_headers()
                self.wfile.write(mp4_bytes)
            elif self.path in (
                "/videos/cgt-202612080001.mp4?sig=1",
                "/api/v3/generations/gen_202612080002/media",
            ):
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.end_headers()
                self.wfile.write(mp4_bytes)
            elif self.path == "/media/images/img_202612080003.png":
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.end_headers()
                self.wfile.write(png_bytes)
            else:
                self._send_json(404, {"error": {"message": "Not found"}})

    return Handler


class ComfyUIFablunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.state = _MockFablunState()
        self.server = HTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        port = self.server.server_port
        self.mock_origin = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

        self.tmp = tempfile.TemporaryDirectory()
        self.comfy_root = Path(self.tmp.name).resolve()
        self.input_dir = self.comfy_root / "input"
        self.output_dir = self.comfy_root / "output"
        self.pack_output_dir = self.output_dir / "fablun"
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        fake_folder_paths = types.ModuleType("folder_paths")
        fake_folder_paths.get_input_directory = lambda: str(self.input_dir)  # type: ignore[attr-defined]
        fake_folder_paths.get_output_directory = lambda: str(self.output_dir)  # type: ignore[attr-defined]
        self._prev_folder_paths = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = fake_folder_paths

        self.adapter_log: list[dict] = []
        self.session = requests.Session()
        self.session.mount("https://", _LocalMockAdapter(self.mock_origin, self.adapter_log))

    def tearDown(self) -> None:
        self.session.close()
        if self._prev_folder_paths is None:
            sys.modules.pop("folder_paths", None)
        else:
            sys.modules["folder_paths"] = self._prev_folder_paths
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def _make_client(self, api_key: str = "sk-test-123") -> FablunClient:
        return FablunClient(api_key=api_key, session=self.session)

    def test_node_mappings_and_no_base_url_input(self) -> None:
        self.assertEqual(
            set(NODE_CLASS_MAPPINGS.keys()),
            {"FablunVideoGenerate", "FablunH3ProSwap", "FablunImageGenerate", "FablunExtractLastFrame", "FablunQuoteModel"},
        )
        self.assertEqual(set(NODE_DISPLAY_NAME_MAPPINGS.keys()), set(NODE_CLASS_MAPPINGS.keys()))
        for cls in NODE_CLASS_MAPPINGS.values():
            inputs = cls.INPUT_TYPES()
            for section in ("required", "optional"):
                self.assertNotIn("base_url", inputs.get(section, {}))

    def test_video_generate_ark_and_router_routes_and_redirect_strips_auth(self) -> None:
        node = FablunVideoGenerate()
        cli = self._make_client()

        vpath1, tid1, _ = node.run(
            model="h3-pro",
            prompt="Ocean wave at sunset",
            resolution="480p",
            duration=5,
            aspect_ratio="16:9",
            first_frame=Image.new("RGB", (4, 4), color=(10, 20, 30)),
            client=cli,
        )
        self.assertEqual(tid1, "cgt-202612080001")
        self.assertTrue(Path(vpath1).is_file())
        self.assertEqual(Path(vpath1).parent, self.pack_output_dir)

        vpath2, tid2, _ = node.run(
            model="h3-max-turbo",
            prompt="Cyberpunk skyline pan",
            resolution="768P",
            duration=5,
            aspect_ratio="16:9",
            output_dir="shots/sub",
            client=cli,
        )
        self.assertEqual(tid2, "gen_202612080002")
        self.assertTrue(Path(vpath2).is_file())
        self.assertEqual(Path(vpath2).parent, self.pack_output_dir / "shots" / "sub")

        s3_reqs = [r for r in self.adapter_log if r["host"] == "appfab-dev-sg-20261106-n6x7.s3.ap-southeast-1.amazonaws.com"]
        self.assertEqual(len(s3_reqs), 1)
        self.assertNotIn("authorization", s3_reqs[0]["headers"])

        media_route_reqs = [r for r in self.adapter_log if r["path"] == "/media/cgt-202612080001.mp4"]
        self.assertEqual(len(media_route_reqs), 1)
        self.assertNotIn("authorization", media_route_reqs[0]["headers"])

        router_media_reqs = [r for r in self.adapter_log if r["path"] == "/api/v3/generations/gen_202612080002/media"]
        self.assertEqual(len(router_media_reqs), 1)
        self.assertEqual(router_media_reqs[0]["headers"].get("authorization"), "Bearer sk-test-123")

    def test_h3_pro_swap_uploads_and_caches(self) -> None:
        clip = self.input_dir / "src.mp4"
        clip.write_bytes(b"\x00\x00\x00\x1cftypisom\x00\x00\x02\x00isomiso2avc1mp41\x00")
        ref = Image.new("RGB", (8, 8), color=(255, 0, 0))
        node = FablunH3ProSwap()
        cli = self._make_client()

        vpath, tid, _ = node.run(
            video_path="src.mp4",
            ref_image_1=ref,
            mode="object_swap",
            target="bottle",
            prompt="Replace bottle with <Picture 1>",
            resolution="480p",
            duration=5,
            ratio="16:9",
            client=cli,
        )
        self.assertEqual(tid, "cgt-202612080001")
        self.assertTrue(Path(vpath).is_file())
        self.assertEqual(self.state.upload_calls, 2)

        # Second swap with identical inputs inside output/fablun reuses SHA256 upload cache.
        clip_in_out = self.pack_output_dir / "cached_src.mp4"
        clip_in_out.parent.mkdir(parents=True, exist_ok=True)
        clip_in_out.write_bytes(clip.read_bytes())
        node.run(
            video_path=str(clip_in_out),
            ref_image_1=ref,
            mode="object_swap",
            target="bottle",
            client=cli,
        )
        self.assertEqual(self.state.upload_calls, 2)

    def test_image_generate_and_quote_and_402_guidance(self) -> None:
        img_node = FablunImageGenerate()
        quote_node = FablunQuoteModel()
        cli = self._make_client()

        tensor, ipath, tid = img_node.run(
            model="h3-image",
            prompt="Ceramic cup on desk",
            client=cli,
        )
        self.assertEqual(tid, "img_202612080003")
        self.assertTrue(Path(ipath).is_file())
        self.assertIsNotNone(tensor)

        usd_h3, _ = quote_node.run(model="h3-pro", resolution="480p", duration=5, client=cli)
        self.assertAlmostEqual(usd_h3, 0.125, places=4)

        usd_turbo, _ = quote_node.run(
            model="h3-max-turbo", resolution="768P", duration=5, prompt="test", client=cli
        )
        self.assertAlmostEqual(usd_turbo, 0.209, places=4)

        self.state.force_402 = True
        with self.assertRaises(FablunApiError) as ctx:
            cli.generate_video(model="h3-max-turbo", prompt="hello")
        self.assertEqual(ctx.exception.status, 402)
        self.assertIn("/topup", str(ctx.exception))

    def test_extract_last_frame_with_ffmpeg(self) -> None:
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            self.skipTest("ffmpeg not installed")
        clip = self.input_dir / "synthetic.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=32x32:d=0.2",
                "-c:v",
                "libx264",
                str(clip),
            ],
            check=True,
        )
        node = FablunExtractLastFrame()
        tensor, png_path = node.run(video_path="synthetic.mp4", position="last")
        self.assertTrue(Path(png_path).is_file())
        self.assertEqual(Path(png_path).parent, self.pack_output_dir)
        self.assertIsNotNone(tensor)

        with self.assertRaises(ValueError):
            node.run(video_path="synthetic.mp4", position="middle")

    def test_output_dir_and_task_id_confinement(self) -> None:
        cli = self._make_client()
        node = FablunVideoGenerate()

        for bad_dir in (
            str(self.comfy_root / "outside"),
            str(self.output_dir),
            "~/escape",
            "../escape",
            "sub/../../escape",
        ):
            with self.subTest(bad_dir=bad_dir):
                with self.assertRaises(ValueError):
                    node.run(model="h3-pro", prompt="test", output_dir=bad_dir, client=cli)

        # Symlink inside output/fablun pointing outside must be rejected.
        self.pack_output_dir.mkdir(parents=True, exist_ok=True)
        outside_dir = self.comfy_root / "outside_target"
        outside_dir.mkdir()
        (self.pack_output_dir / "symdir").symlink_to(outside_dir)
        with self.assertRaises(ValueError):
            node.run(model="h3-pro", prompt="test", output_dir="symdir", client=cli)

        # Bad task_id validation
        for bad_tid in ("", "cgt-", "cgt-../evil", "gen_a/b", "img_a\\b", "evil_123", "cgt-a b"):
            with self.subTest(bad_tid=bad_tid):
                with self.assertRaises(ValueError):
                    validate_task_id(bad_tid)

        # Remote returning malicious task_id is rejected before writing
        self.state.ark_task_id = "cgt-../../pwned"
        with self.assertRaises(ValueError):
            node.run(model="h3-pro", prompt="test", client=cli)

        # Symlink at target file location is refused
        self.state.ark_task_id = "cgt-202612080001"
        outside_file = self.comfy_root / "do_not_overwrite.mp4"
        outside_file.write_bytes(b"keep")
        (self.pack_output_dir / "cgt-202612080001.mp4").symlink_to(outside_file)
        with self.assertRaises(ValueError):
            node.run(model="h3-pro", prompt="test", client=cli)
        self.assertEqual(outside_file.read_bytes(), b"keep")

    def test_video_path_confinement(self) -> None:
        secret = self.comfy_root / "secret.mp4"
        secret.write_bytes(b"TOP_SECRET_DATA")
        sym_in_input = self.input_dir / "escape.mp4"
        sym_in_input.symlink_to(secret)

        cli = self._make_client()
        swap_node = FablunH3ProSwap()
        frame_node = FablunExtractLastFrame()
        ref = Image.new("RGB", (4, 4), color=(0, 255, 0))

        for bad_path in (
            str(secret),
            "../secret.mp4",
            "~/secret.mp4",
            "escape.mp4",
            str(sym_in_input),
            "http://127.0.0.1/a.mp4",
        ):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ValueError):
                    swap_node.run(video_path=bad_path, ref_image_1=ref, client=cli)
                with self.assertRaises(ValueError):
                    frame_node.run(video_path=bad_path, position="first")

        # Extract frame must reject https:// URLs too
        with self.assertRaises(ValueError):
            frame_node.run(video_path="https://fablun.com/video.mp4", position="first")

        # H3 Pro Swap allows https:// URLs without hitting local disk
        vpath, tid, _ = swap_node.run(
            video_path="https://fablun.com/sample.mp4",
            ref_image_1=ref,
            client=cli,
        )
        self.assertEqual(tid, "cgt-202612080001")
        self.assertTrue(Path(vpath).is_file())

        # upload_file requires allowed_dirs for local paths
        with self.assertRaises(ValueError):
            cli.upload_file(str(self.input_dir / "any.mp4"), "video/mp4")

    def test_base_url_pinning_and_env_ignored_and_api_hardening(self) -> None:
        self.assertEqual(validate_api_base_url(None), DEFAULT_BASE_URL)
        self.assertEqual(validate_api_base_url("https://fablun.com/api/v3/"), DEFAULT_BASE_URL)

        for bad_base in (
            "http://fablun.com",
            "http://127.0.0.1:8080",
            "https://evil.example",
            "https://fablun.com.evil.example",
            "https://user@fablun.com",
            "https://fablun.com:8443",
            "https://fablun.com/other",
        ):
            with self.subTest(bad_base=bad_base):
                with self.assertRaises(ValueError):
                    FablunClient(api_key="sk-test", base_url=bad_base)

        prev_env = os.environ.get("FABLUN_BASE_URL")
        try:
            os.environ["FABLUN_BASE_URL"] = "https://evil.example"
            cli = FablunClient(api_key="sk-test", session=self.session)
            self.assertEqual(cli.base_url, "https://fablun.com")
        finally:
            if prev_env is None:
                os.environ.pop("FABLUN_BASE_URL", None)
            else:
                os.environ["FABLUN_BASE_URL"] = prev_env

        # API redirects are rejected without following
        self.state.force_api_redirect = True
        with self.assertRaises(FablunApiError) as redir_ctx:
            cli.generate_video(model="h3-pro", prompt="hi")
        self.assertEqual(redir_ctx.exception.code, "unexpected_redirect")
        self.assertFalse(any(r["host"] == "evil.example" for r in self.adapter_log))
        self.state.force_api_redirect = False

        # Non-JSON error bodies are not echoed in exception text
        self.state.force_500_html = True
        with self.assertRaises(FablunApiError) as err_ctx:
            cli.generate_video(model="h3-pro", prompt="hi")
        self.assertNotIn("SECRET_INTERNAL_TRACEBACK_DO_NOT_LEAK", str(err_ctx.exception))
        self.assertIn("HTTP 500", str(err_ctx.exception))

    def test_media_download_host_and_redirect_validation(self) -> None:
        for ok_url in (
            "https://fablun.com/media/vid_123.mp4",
            "https://cdn.fablun.com/media/images/img_1.png",
            "https://appfab-dev-sg-20261106-n6x7.s3.ap-southeast-1.amazonaws.com/videos/a.mp4",
            "https://s3.ap-southeast-1.amazonaws.com/appfab-dev-sg-20261106-n6x7/videos/a.mp4",
            "https://fablun-storage-test-bj-20261115-1517814674.cos.ap-beijing.myqcloud.com/videos/a.mp4",
        ):
            self.assertEqual(validate_media_url(ok_url), ok_url)

        for bad_url in (
            "http://fablun.com/media/a.mp4",
            "https://127.0.0.1/a.mp4",
            "https://169.254.169.254/latest/meta-data/",
            "https://localhost/a.mp4",
            "https://evil.example/a.mp4",
            "https://fablun.com.evil.example/a.mp4",
            "https://user:pass@fablun.com/a.mp4",
            "https://fablun.com:8443/a.mp4",
            "https://s3.ap-southeast-1.amazonaws.com/other-bucket/a.mp4",
        ):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(FablunApiError):
                    validate_media_url(bad_url)

        cli = self._make_client()
        out_path = self.pack_output_dir / "cgt-202612080001.mp4"

        # Disallowed redirect target from fablun.com must not be fetched
        self.state.media_redirect_location = "http://127.0.0.1:8188/prompt"
        with self.assertRaises(FablunApiError) as ctx1:
            cli.download_task_media(
                "cgt-202612080001",
                {"status": "succeeded", "content": {"video_url": "https://fablun.com/media/cgt-202612080001.mp4"}},
                out_path,
                allowed_output_root=self.pack_output_dir,
            )
        self.assertEqual(ctx1.exception.code, "disallowed_media_url")
        self.assertFalse(any(r["host"] == "127.0.0.1" for r in self.adapter_log))

        self.state.media_redirect_location = "https://evil.example/payload.mp4"
        with self.assertRaises(FablunApiError) as ctx2:
            cli.download_task_media(
                "cgt-202612080001",
                {"status": "succeeded", "content": {"video_url": "https://fablun.com/media/cgt-202612080001.mp4"}},
                out_path,
                allowed_output_root=self.pack_output_dir,
            )
        self.assertEqual(ctx2.exception.code, "disallowed_media_url")
        self.assertFalse(any(r["host"] == "evil.example" for r in self.adapter_log))
