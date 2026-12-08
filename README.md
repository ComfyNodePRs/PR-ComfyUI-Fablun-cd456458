# ComfyUI-Fablun

Official ComfyUI custom nodes for [Fablun](https://fablun.com) — one API key and shared USD balance for **H3 Pro Object & Character Video Swap (`$0.025/s`)** plus frontier video & image models (**H3 Max, MAGI-2, Seedance 2.5, Kling 4.0, Veo 3.1, FLUX 3, GPT Image 2, Nano Banana**).

> **Try free:** Sign in at [fablun.com/dashboard](https://fablun.com/dashboard) with Google or GitHub for **$1.00 free H3 Pro credit** (~8 free 5s swaps, no card required). Top up pay-as-you-go from `$5` at [fablun.com/topup](https://fablun.com/topup) with 100% auto-refund on failed or cancelled jobs.

## Nodes Included

| Node | Display Name | Purpose |
|---|---|---|
| `FablunH3ProSwap` | **Fablun H3 Pro Swap (Object / Character)** | Swap products or characters in any MP4 clip using 1–4 reference images while locking camera motion, lighting, and audio. |
| `FablunVideoGenerate` | **Fablun Video Generate** | Text-to-Video, Image-to-Video, and First/Last-Frame transitions across H3 Pro, H3 Max, MAGI-2, Seedance 2.5, Kling 4.0, Veo 3.1, and more. |
| `FablunImageGenerate` | **Fablun Image Generate** | Text-to-Image and image editing across H3 Image, FLUX 3, GPT Image 2, Nano Banana Pro, Seedream 5.5, and Kling Image 4.0. |
| `FablunExtractLastFrame` | **Fablun Extract Video Frame** | Extract the last or first frame from an MP4 clip as a ComfyUI `IMAGE` tensor for multi-shot video relay workflows. |
| `FablunQuoteModel` | **Fablun Quote Model (USD)** | Zero-cost live USD cost estimate before submitting jobs. |

## Installation

### Option 1: ComfyUI Manager / Comfy Registry
Search for **`Fablun AI Video & Image`** (`fablun`) in ComfyUI Manager.

### Option 2: Manual Install
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Crimson-Pass/ComfyUI-Fablun.git
cd ComfyUI-Fablun
pip install -r requirements.txt
```

Set your API key once in your environment (recommended so workflows stay shareable without secrets):
```bash
export FABLUN_API_KEY="sk-fablun-..."
```
Or pass `api_key` directly in any node input.

## Security & File Paths
- **Official API Host Only:** All API requests and Bearer authentication headers are pinned exclusively to `https://fablun.com` (there is no workflow-controllable `base_url` input). Result media downloads are restricted to HTTPS on approved Fablun and storage hosts, including after redirects.
- **Confined Output Directory:** Generated videos, images, and extracted frames are written inside ComfyUI's `output/fablun/` folder. The optional `output_dir` input only accepts relative subfolders (or paths) inside `output/fablun/`.
- **Confined Local Video Inputs:** Local `video_path` inputs for `FablunH3ProSwap` and `FablunExtractLastFrame` are restricted to files inside ComfyUI's `input/` directory or `output/fablun/` (`FablunH3ProSwap` also accepts `https://` URLs).

## Example Workflows
- [`examples/h3_pro_object_swap.json`](./examples/h3_pro_object_swap.json) — E-commerce product swap inside a real reference video.
- [`examples/multi_shot_relay.json`](./examples/multi_shot_relay.json) — Generate shot 1 → extract last frame → relay directly into shot 2.

## License
MIT
