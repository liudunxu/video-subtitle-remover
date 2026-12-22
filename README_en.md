[简体中文](README.md) | English

# Video Subtitle Remover

Remove burned-in subtitles from video with a local CLI or an HTTP service. The service supports synchronous requests and a persistent asynchronous queue. It can locate the subtitle band automatically or use coordinates from the original video. For removable subtitle tracks, use a container tool to drop the track without repainting video frames.

[HTTP API](docs/api.md) · [Glyph pipeline](docs/glyph_pipeline.md) · [Vast.ai runbook](docs/vast_ai_gpu_service_runbook_zh.md) · [Contributor guidelines](AGENTS.md) (in Chinese)

## Choose a starting point

| Footage or goal | Start with | Trade-off |
|---|---|---|
| General use | API default `mode=sttn` or CLI `sttn-det` | OCR locates text. STTN repairs expanded rectangles. Check foreground objects near the letters. |
| Known subtitle band, lower latency | Supply `sub_area` and `ocr_preset=fast` | Skips area discovery and crops the OCR input vertically. Return to `default` if small characters disappear from detection. |
| White letters with dark outlines on textured backgrounds | `mode=sttn` and `mask_strategy=glyph` | A tighter stroke mask costs additional scans and temporary disk space. |
| Brief or rapidly changing captions | `ocr_sample_step=1` | Runs OCR on every frame. |
| Obscure text | `mode=blur_cover` | Local blur remains visible. |

Test a clip containing caption changes, cuts and motion. Colored or translucent text, moving backgrounds and titles can lead to missed or unwanted edits. Refinement, residual cleanup and verification blur are off by default. Try them individually. Check the [license terms](#credits-and-licenses) before using ProPainter.

## Install

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) with Python 3.11 or 3.12. Install [FFmpeg](https://ffmpeg.org/download.html) with `libx264` and put both `ffmpeg` and `ffprobe` on PATH. The repository includes FFmpeg binaries for some platforms. Wheels use the system binaries. On first use, LaMa and ProPainter need permission to assemble their weights in the corresponding model directory.

```bash
git clone --depth 1 https://github.com/liudunxu/video-subtitle-remover.git
cd video-subtitle-remover
ffmpeg -version
ffprobe -version
uv sync --python 3.12 --extra cpu
```

Choose one hardware extra. Replace `cpu` with `macos` for Apple Silicon, `cuda12` for NVIDIA CUDA 12.6 or `directml` for Windows AMD/Intel GPUs. The commands below use `--no-sync` to keep the installed extra. See [pyproject.toml](pyproject.toml) for versions and indexes.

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

In a second terminal, run the example below. It uses [jq](https://jqlang.org/) to read the download URL. The region uses `[ymin, ymax, xmin, xmax]` in original pixels measured from the top left. Omit `sub_area` for automatic area discovery.

```bash
BASE=http://127.0.0.1:6006
curl -fsS "$BASE/health"
curl -fsS "$BASE/api/capabilities"

curl --fail-with-body -sS "$BASE/api/remove-subtitle" \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"sub_area":[382,469,0,852],"options":{"mode":"sttn","ocr_preset":"fast"}}' \
  -o result.json
curl -fSL "$(jq -er '.download_url' result.json)" -o cleaned.mp4
```

A synchronous request waits for the queue and processing. For longer jobs, submit asynchronously. This example uses Glyph for white outlined captions.

```bash
STORE=$(curl -fsS "$BASE/api/capabilities" | jq -er '.job_store_id')
curl --fail-with-body -sS "$BASE/api/jobs/remove-subtitle" \
  -H "X-Job-Store-Id: $STORE" \
  -H 'X-Job-Id: episode-0001' \
  -F 'video=@input.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"sttn","mask_strategy":"glyph"}}'
curl -fsS -H "X-Job-Store-Id: $STORE" "$BASE/api/jobs/episode-0001"
```

When the status is `succeeded`, append the top-level `download_url` path to `BASE` to download the file. Keep the `job_store_id` and job ID. Query the same job after a disconnect. IDs can be reused after expiration and cleanup. See the [API contract](docs/api.md) for retries, empty detections and errors.

## Output and deployment

- Edited video uses H.264 at the original resolution and a constant frame rate. The muxer preserves the full first audio track and relative A/V start, copying AAC and transcoding other codecs to AAC. Check sync on VFR sources. Glyph copies the source when it finds no editable strokes and reports `no_editable_glyphs`.
- NVIDIA CUDA is recommended for serving. Glyph falls back to CPU on other devices. The unauthenticated API accepts server paths and remote URLs. Restrict network access and configure authentication, isolation and upload limits before exposing it externally.
- See the [Vast.ai runbook](docs/vast_ai_gpu_service_runbook_zh.md) for the GPU image and instance lifecycle. Rebuild the image after dependency, system or model changes. The manager's `stop` command destroys all matching instances.

## Development and verification

```bash
uv run --no-sync python -m pytest tests/ -q
uv run --no-sync vsr-api --help
uv run --no-sync vsr-cli --help
```

The regression suite needs no pretrained weights. Compare the same footage, region, device and model. Separate cold-start costs from the median of repeated runs. Compare `ffprobe -v error -show_streams cleaned.mp4` with the source for resolution, frame count, stream offsets and duration. Inspect the first and last frame, outlines, occlusions and flicker. For Glyph, compare `masks_sha256` and `jobs` in the audit JSON.

## Credits and licenses

Based on [YaoFANGUK/video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover). [liudunxu](https://github.com/liudunxu/video-subtitle-remover) maintains this API, CLI and service deployment. Upstream credits and copyright notices are retained.

The root project license is [Apache-2.0](LICENSE). Third-party code, weights and bundled binaries carry their own terms. See [STTN](https://github.com/researchmm/STTN) and its [MIT license](licenses/STTN.txt), and [ProPainter](https://github.com/sczhou/ProPainter) and its [S-Lab License 1.0](licenses/ProPainter.txt). **ProPainter permits non-commercial use and redistribution only. Contact its rights holders for commercial permission.** This also matters when distributing images containing ProPainter.
