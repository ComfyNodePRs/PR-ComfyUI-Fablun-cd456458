"""Unit tests for ComfyUI-Fablun custom nodes against a local mock HTTP server."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fablun_api import FablunApiError, FablunClient  # noqa: E402
from nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    FablunExtractLastFrame,
    FablunH3ProSwap,
    FablunImageGenerate,
    FablunQuoteModel,
    FablunVideoGenerate,
)


def _sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(24, 180, 96)).save(buf, format="PNG")
    return buf.getvalue()


class _MockFablunState:
    def __init__(self, base_url: str = "") -> None:
        self.base_url = base_url
        self.requests_seen: list[tuple[str, str, dict | None]] = []
        self.upload_calls = 0
        self.force_402 = False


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
            if self.path == "/api/v3/uploads":
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                state.upload_calls += 1
                state.requests_seen.append(("POST", self.path, None))
                self._send_json(
                    200,
                    {
                        "id": f"up_{state.upload_calls}",
                        "url": f"https://uploads.fablun.invalid/u{state.upload_calls}.bin",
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
                self._send_json(200, {"id": "cgt-202612080001", "status": "queued"})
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
                        "content": {"video_url": f"{state.base_url}/cdn/cgt.mp4"},
                    },
                )
            elif self.path == "/api/v3/generations/gen_202612080002":
                self._send_json(
                    200,
                    {
                        "id": "gen_202612080002",
                        "status": "succeeded",
                    },
                )
            elif self.path == "/api/v3/images/tasks/img_202612080003":
                self._send_json(
                    200,
                    {
                        "id": "img_202612080003",
                        "status": "succeeded",
                        "image_url": f"{state.base_url}/cdn/img.png",
                    },
                )
            elif self.path in ("/cdn/cgt.mp4", "/api/v3/generations/gen_202612080002/media"):
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.end_headers()
                self.wfile.write(mp4_bytes)
            elif self.path == "/cdn/img.png":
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
        self.base_url = f"http://127.0.0.1:{port}"
        self.state.base_url = self.base_url
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def test_node_mappings_complete(self) -> None:
        self.assertEqual(
            set(NODE_CLASS_MAPPINGS.keys()),
            {"FablunVideoGenerate", "FablunH3ProSwap", "FablunImageGenerate", "FablunExtractLastFrame", "FablunQuoteModel"},
        )
        self.assertEqual(set(NODE_DISPLAY_NAME_MAPPINGS.keys()), set(NODE_CLASS_MAPPINGS.keys()))

    def test_video_generate_ark_and_router_routes(self) -> None:
        node = FablunVideoGenerate()
        cli = FablunClient(api_key="sk-test-123", base_url=self.base_url)

        # Native H3 Pro route
        vpath1, tid1, _ = node.run(
            model="h3-pro",
            prompt="Ocean wave at sunset",
            resolution="480p",
            duration=5,
            aspect_ratio="16:9",
            first_frame=Image.new("RGB", (4, 4), color=(10, 20, 30)),
            output_dir=str(self.out_dir),
            client=cli,
        )
        self.assertEqual(tid1, "cgt-202612080001")
        self.assertTrue(Path(vpath1).is_file())

        # Unified router route (e.g. h3-max-turbo)
        vpath2, tid2, _ = node.run(
            model="h3-max-turbo",
            prompt="Cyberpunk skyline pan",
            resolution="768P",
            duration=5,
            aspect_ratio="16:9",
            output_dir=str(self.out_dir),
            client=cli,
        )
        self.assertEqual(tid2, "gen_202612080002")
        self.assertTrue(Path(vpath2).is_file())
        posted_paths = [p for m, p, _ in self.state.requests_seen if m == "POST"]
        self.assertIn("/api/v3/contents/generations/tasks", posted_paths)
        self.assertIn("/api/v3/generations", posted_paths)

    def test_h3_pro_swap_uploads_and_caches(self) -> None:
        clip = self.out_dir / "src.mp4"
        clip.write_bytes(b"\x00\x00\x00\x1cftypisom\x00\x00\x02\x00isomiso2avc1mp41\x00")
        ref = Image.new("RGB", (8, 8), color=(255, 0, 0))
        node = FablunH3ProSwap()
        cli = FablunClient(api_key="sk-test-123", base_url=self.base_url)

        vpath, tid, _ = node.run(
            video_path=str(clip),
            ref_image_1=ref,
            mode="object_swap",
            target="bottle",
            prompt="Replace bottle with <Picture 1>",
            resolution="480p",
            duration=5,
            ratio="16:9",
            output_dir=str(self.out_dir),
            client=cli,
        )
        self.assertEqual(tid, "cgt-202612080001")
        self.assertTrue(Path(vpath).is_file())
        self.assertEqual(self.state.upload_calls, 2)

        # Second swap with identical inputs reuses SHA256 upload cache.
        node.run(
            video_path=str(clip),
            ref_image_1=ref,
            mode="object_swap",
            target="bottle",
            output_dir=str(self.out_dir),
            client=cli,
        )
        self.assertEqual(self.state.upload_calls, 2)

    def test_image_generate_and_quote_and_402_guidance(self) -> None:
        img_node = FablunImageGenerate()
        quote_node = FablunQuoteModel()
        cli = FablunClient(api_key="sk-test-123", base_url=self.base_url)

        tensor, ipath, tid = img_node.run(
            model="h3-image",
            prompt="Ceramic cup on desk",
            output_dir=str(self.out_dir),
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
        ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        if not Path(ffmpeg).is_file():
            self.skipTest("ffmpeg not installed")
        clip = self.out_dir / "synthetic.mp4"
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
        tensor, png_path = node.run(video_path=str(clip), position="last", output_dir=str(self.out_dir))
        self.assertTrue(Path(png_path).is_file())
        self.assertIsNotNone(tensor)
