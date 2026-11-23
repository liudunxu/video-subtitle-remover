[简体中文](README.md) | English

# Video Subtitle Remover

![License](https://img.shields.io/badge/License-Apache%202.0-red.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![OS](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-green.svg)

Video Subtitle Remover (VSR) detects hardcoded subtitles with OCR and reconstructs the covered area using STTN, LaMa, ProPainter, or OpenCV while preserving the source resolution.

This repository focuses on **HTTP API and GPU service deployment** and also provides a CLI. The desktop GUI has been removed.

## Features

- Automatic subtitle-area detection or explicit `[ymin, ymax, xmin, xmax]` selections.
- Rectangle masks by default; opt-in `glyph` masks target white text with dark outlines instead of repainting the whole line.
- Synchronous and durable asynchronous removal, area detection, progress polling, and downloads.
- Source resolution, audio, and A/V start offsets are preserved.
- CUDA is the validated acceleration path. Other devices fall back to CPU for Glyph; this is not a cross-device quality guarantee.

## Documentation

- [API reference (Chinese)](docs/api.md): endpoints, options, async recovery, errors, and environment variables.
- [Glyph pipeline (Chinese)](docs/glyph_pipeline.md): current `glyph_v5` stages, invariants, and audit fields.
- [Vast.ai runbook (Chinese)](docs/vast_ai_gpu_service_runbook_zh.md): build, start, verify, update, and destroy.
- [AGENTS.md](AGENTS.md): project rules for contributors and coding agents.

## Quick start

Requires Python 3.11+ and FFmpeg (bundled in the GPU image, or available locally).

```bash
git clone https://github.com/liudunxu/video-subtitle-remover.git
cd video-subtitle-remover

uv sync --extra cuda12    # NVIDIA GPU, CUDA 12.6
# Alternatives: --extra cpu, --extra macos, --extra directml
```

Versions are pinned in `pyproject.toml`. With pip, install `requirements.txt` and then the matching PyTorch, PaddlePaddle, and ONNX Runtime wheels for your platform; do not mix CUDA families.

Start the API:

```bash
uv run python api.py
# http://127.0.0.1:6006

HOST=0.0.0.0 PORT=6006 uv run python api.py
```

Run the CLI:

```bash
uv run python backend/main.py \
  -i test/test.mp4 -o output.mp4 \
  --inpaint-mode sttn-det

# Repeat -c for multiple areas: YMIN YMAX XMIN XMAX
uv run python backend/main.py \
  -i input.mp4 -o output.mp4 \
  -c 900 1000 100 1800 \
  --inpaint-mode sttn-det
```

The CLI defaults to `sttn-auto`; the API defaults to detection-driven `sttn`. Run `python backend/main.py --help` for all CLI options.

## API quick start

Synchronous local upload:

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/remove-subtitle \
  -H 'X-Job-Id: example-sync-1' \
  -F 'video=@input.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"sttn"}}' \
  -o result.json
```

A synchronous request waits for upload, queueing, processing, and muxing. Client and proxy timeouts must cover the whole operation.

Durable asynchronous submission for long videos:

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/jobs/remove-subtitle \
  -H 'X-Job-Id: example-async-1' \
  -F 'video=@input.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"propainter","mask_strategy":"glyph"}}'

curl --fail-with-body -sS \
  http://127.0.0.1:6006/api/jobs/example-async-1
```

Download the URL returned in `download_url`. If the submit response is lost, query the same job ID before retrying. The async API is idempotent for identical video bytes and parameters; recovery and expiry rules are in the [API reference](docs/api.md).

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check; alias `/api/health` |
| `/api/capabilities` | GET | Features, defaults, and job-store identity |
| `/api/status` | GET | Runtime version, work directory, disk, and active jobs |
| `/api/remove-subtitle` | POST | Synchronous removal |
| `/api/jobs/remove-subtitle` | POST | Durable asynchronous submission |
| `/api/jobs/{job_id}` | GET | Async status and result |
| `/api/detect-subtitle-area` | POST | Subtitle-area detection |
| `/api/progress/{job_id}` | GET | Synchronous progress |
| `/download/{job_id}/{filename}` | GET | Result download |

Every JSON response has an `ok` field. Schema version `vsr-removal-v1` is returned by health, capability, status, submission, and detection responses; it is not guaranteed on progress or error responses.

## Common options

`sub_area` is `[ymin, ymax, xmin, xmax]` in source pixels. If omitted, the server detects an area by default. Explicit areas are not expanded unless `sub_area_margin` is set.

| Option | API default | Purpose |
|---|---|---|
| `mode` | `sttn` | `sttn`, `lama`, `propainter`, `lama_area`, or `blur_cover` |
| `mask_strategy` | `rectangle` | `rectangle` or `glyph`; Glyph supports STTN/ProPainter only |
| `auto_detect_area` | `true` | Detect an area when `sub_area` is omitted; fall back to full-frame OCR |
| `subtitle_area_deviation_pixel` | `12` | Rectangle-mask X expansion in pixels |
| `subtitle_area_deviation_pixel_y` | `16` | Rectangle-mask Y expansion in pixels |
| `sttn_band_margin` | `80` | STTN crop context; `0` uses the environment setting |
| `sttn_input_width` / `height` | `0` | Environment/default 432×240; supported larger sizes are 864×240 and 864×480 |
| `ocr_preset` | `default` | `default`, `fast`, `turbo`, `fuzzy`, `ultra`, `multiline`, `aggressive` |
| `ocr_sample_step` | `0` | Adaptive sampling; `1` is every frame; Glyph permits only `0/1/2` |
| `bbox_min_inside_ratio` | Glyph `0.995`, others `1.0` | Minimum OCR-box area inside the selection |
| `empty_detection_full_inpaint` | `false` | Whole-area STTN fallback on empty OCR; otherwise HTTP 422 |
| `post_lama_refine` | `false` | Optional residue refinement after STTN; may flatten texture |
| `auto_residual_cleanup` / `post_verify_blur` | `false` | Opt-in residual cleanup / OCR verification blur |

For 1080p portrait footage, 864×240 with margin 80 is a useful comparison point, not a global default or an artifact-free guarantee.

### Glyph

```json
{
  "sub_area": [900, 1050, 100, 1820],
  "options": {
    "mode": "propainter",
    "mask_strategy": "glyph",
    "ocr_sample_step": 1
  }
}
```

`glyph_v5` automatically handles short/narrow/bilingual/outlined-row retries, brief fades, supported horizontal transitions, background-title protection, and a narrow static-opening-title case. These are pipeline stages, not separate switches. Colored text, persistent OCR misses, complex motion, and long translucent captions remain unsupported or unvalidated. See the [current pipeline](docs/glyph_pipeline.md).

## Docker and Vast.ai

```bash
docker build -f docker/Dockerfile.gpu \
  -t liudunxu/video-subtitle-remover:vast-gpu .

docker run --gpus all -p 6006:6006 \
  liudunxu/video-subtitle-remover:vast-gpu
```

```bash
export VAST_API_KEY='<your-key>'
python scripts/vast_ai_manager.py status
python scripts/vast_ai_manager.py start
python scripts/vast_ai_manager.py logs <instance_id>
python scripts/vast_ai_manager.py stop
```

`stop` deletes every instance whose label starts with `video-subtitle-remover-api-`. The container synchronizes current source at startup: code updates normally require a push and instance restart, while dependencies, system packages, and model weights still require an image rebuild. Read the [runbook](docs/vast_ai_gpu_service_runbook_zh.md) before operating paid instances.

## Development

```bash
python -m pytest tests/ -q
python api.py --help
python backend/main.py --help
```

Unit tests mock model execution and do not run real GPU inference. API, mask, or job-lifecycle changes must keep their tests and documentation in sync. Visual quality still requires end-to-end checks on target footage.

```text
api.py                     HTTP API and synchronous orchestration
async_jobs.py              Durable async queue and recovery
backend/main.py            CLI and legacy processing chains
backend/inpaint/           STTN / LaMa / ProPainter / Glyph
backend/tools/             OCR, video I/O, masks, and training tools
docs/                      API, algorithm, and operations documentation
scripts/vast_ai_manager.py Vast.ai lifecycle manager
tests/                     Regression tests without real model inference
```

## Limitations

- Output uses constant-frame-rate encoding; validate VFR requirements separately.
- Empty OCR can mean missed text or an incorrect selection, not necessarily a subtitle-free video.
- Recovery stages use current-frame evidence and bounded temporal support; they do not cover every font or transition.
- Blur, seams, flicker, and reconstruction artifacts can remain. Short-clip experiments do not replace full-video review.

## License

[Apache-2.0](LICENSE). Based on the upstream Video Subtitle Remover; this branch focuses on API and service deployment.
