[简体中文](README.md) | English

# Video Subtitle Remover

Remove **burned-in subtitles** from a video. Use the [CLI](#cli) for local files or the [HTTP service](#http-api) for automatic area discovery, stroke masks and persistent jobs. For a separate subtitle track, drop the track with a container tool.

[Install](#install) · [Architecture](docs/architecture.md) · [API reference](docs/api.md) · [Glyph pipeline](docs/glyph_pipeline.md) · [Vast.ai runbook](docs/vast_ai_gpu_service_runbook_zh.md) · [Contributing](AGENTS.md) (guides in Chinese)

[![Illustrated Glyph workflow from a captioned frame through OCR and a stroke mask to a reconstructed frame](docs/diagrams/removal.svg)](docs/glyph_pipeline.md)

*Illustration of the optional Glyph workflow. OCR locates the text and Glyph masks its strokes. The default mode uses expanded rectangles.*

## Choose a starting point

- **General use**  Start with the API default `mode=sttn` or CLI `sttn-det`. STTN repairs expanded OCR rectangles.
- **Known band**  Set `sub_area` and `ocr_preset=fast` to skip area discovery and crop OCR input. Switch back to `default` if OCR misses small text.
- **White captions with dark outlines**  Use `mode=sttn` and `mask_strategy=glyph`. Narrower masks need extra scans and temporary space.
- **Rapid changes**  Set `ocr_sample_step=1` to run OCR on every frame at a higher cost.
- **Obscure text**  Use `mode=blur_cover` for visible local blur.

Colored or translucent text, moving backgrounds and titles can lead to missed or unwanted edits. Refinement, residual cleanup and verification blur are off by default. Try them individually. Check the [license terms](#credits-and-licenses) before using ProPainter.

## Install

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) with Python 3.11 or 3.12. Install a current [FFmpeg](https://ffmpeg.org/download.html) with `libx264` and put both `ffmpeg` and `ffprobe` on PATH. The pipeline prefers this pair. The repository includes fallback binaries for some platforms. On first use, LaMa and ProPainter need permission to assemble their weights in the corresponding model directory.

```bash
git clone --depth 1 https://github.com/liudunxu/video-subtitle-remover.git
cd video-subtitle-remover
ffmpeg -version
ffprobe -version
uv sync --python 3.12 --extra cpu
```

Choose **one** hardware extra in place of `cpu`. The following commands use `--no-sync` to keep it installed. See [pyproject.toml](pyproject.toml) for versions and package indexes.

| Platform | `--extra` | Entry points |
|---|---|---|
| Linux CPU | `cpu` | CLI and HTTP |
| Linux with NVIDIA CUDA 12.6 | `cuda12` | CLI and HTTP, recommended for GPU serving |
| Apple Silicon | `macos` | CLI and HTTP. STTN supports MPS with both mask strategies. OCR and ProPainter run on CPU. |
| Windows AMD / Intel GPU | `directml` | Native CLI. For HTTP, install the Linux environment under WSL2. |

Paddle and PyTorch detect available devices independently by default. The pipeline adjusts thread counts, prefetch depth and inference batches to CPU limits and available system and GPU memory. To run both OCR and repair on the CPU, set `Main.HardwareAcceleration` to `false` in the working directory’s `config/config.json` and restart.

The HTTP queue requires POSIX file locks. The service accepts server paths and remote URLs without authentication. Bind to localhost and configure authentication, network isolation and upload limits before exposing it externally.

For a quick setup check, extract 12 frames and use `preview.mp4` in place of `test/test.mp4` below. Use a longer clip with caption changes, motion and cuts to assess quality.

```bash
ffmpeg -n -ss 0.8 -i test/test.mp4 -t 0.48 -c:v libx264 -preset fast -crf 16 -c:a aac preview.mp4
```

## CLI

```bash
uv run --no-sync vsr-cli -i test/test.mp4 -o output.mp4 --inpaint-mode sttn-det
uv run --no-sync vsr-cli --help
```

Repeat `-c YMIN YMAX XMIN XMAX` to select multiple regions. For example, use `-c 900 1050 100 1820` on a 1920×1080 video. Omitting `-o` writes `<stem>_no_sub.mp4` beside the input. **The CLI defaults to `sttn-auto`, which skips detection and processes the full frame when no area is selected.** Use the API for Glyph.

## HTTP API

```bash
uv run --no-sync vsr-api --host 127.0.0.1 --port 6006
```

In a second terminal, run the example below. It uses [jq](https://jqlang.org/) to read the download URL. The region uses `[ymin, ymax, xmin, xmax]` in original pixels measured from the top left.

```bash
BASE=http://127.0.0.1:6006
curl -fsS "$BASE/health"
curl -fsS "$BASE/api/capabilities"

curl --fail-with-body -sS "$BASE/api/remove-subtitle" \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"sub_area":[382,469,0,852],"options":{"mode":"sttn","ocr_preset":"fast"}}' \
  -o result.json &&
  curl -fsSL "$(jq -er '.download_url' result.json)" -o cleaned.mp4
```

The example region fits the 852×480 sample. Adjust it for your footage or omit `sub_area` for automatic discovery. Synchronous requests wait for the processing lock and final output. **For long videos, use [asynchronous submission and download](docs/api.md#异步擦除).** Save the job ID and store ID to resume polling after a disconnect.

For integration, try the [Python polling and download example](docs/api.md#python-异步调用) or import the [OpenAPI 3.1 definition](docs/openapi.yaml) into your API client.

## Output and deployment

| Situation | Next step |
|---|---|
| Check the subtitle region first | [Detect the area](docs/api.md#区域检测) and inspect `sub_area`. |
| Synchronous STTN returns 422 | Check the region before adjusting OCR. See the [decision flow](docs/architecture.md#从选区到掩膜). |
| Glyph returns the original video | Check `processing.skipped_reason` and the [audit](docs/glyph_pipeline.md#审计与排障). |
| Verify A/V sync | Edited output uses H.264 CFR and preserves the full first audio track and relative start offset. [Check timing](docs/architecture.md#输出与验收) on variable-frame-rate sources. |
| Deploy a GPU service | Review the [image and startup flow](docs/vast_ai_gpu_service_runbook_zh.md). The manager’s `stop` command destroys all matching instances. |

## Development and verification

```bash
uv run --no-sync python -m pytest tests/ -q
uv run --no-sync vsr-api --help
uv run --no-sync vsr-cli --help
```

The regression suite needs no pretrained weights. After changing the pipeline, compare quality, processing time and resource use on real footage. For Glyph, compare `masks_sha256` and `jobs` in the audit JSON.

From a source checkout, run `uv run --no-sync python scripts/benchmark_removal.py --device auto` or use `--device cpu` for a CPU run. The [Glyph benchmark](scripts/benchmark_removal.py) uses real weights on a synthetic clip and reports cold and warm timings, peak memory and image errors including codec loss.

## Credits and licenses

Based on [YaoFANGUK/video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover). [liudunxu](https://github.com/liudunxu/video-subtitle-remover) maintains this API, CLI and service deployment. Upstream credits and copyright notices are retained.

The root project license is [Apache-2.0](LICENSE). Third-party code, weights and bundled binaries carry their own terms. See [STTN](https://github.com/researchmm/STTN) and its [MIT license](licenses/STTN.txt), and [ProPainter](https://github.com/sczhou/ProPainter) and its [S-Lab License 1.0](licenses/ProPainter.txt). **ProPainter permits non-commercial use and redistribution only. Contact its rights holders for commercial permission.** This also matters when distributing images containing ProPainter.
