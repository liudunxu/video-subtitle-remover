简体中文 | [English](README_en.md)

# Video Subtitle Remover

![License](https://img.shields.io/badge/License-Apache%202.0-red.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![OS](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-green.svg)

Video Subtitle Remover（VSR）使用 OCR 定位硬字幕，再通过 STTN、LaMa、ProPainter 或 OpenCV 修复字幕区域，输出保持原始分辨率的视频。

本仓库面向 **HTTP API 与 GPU 服务化部署**，同时保留命令行工具；桌面 GUI 已移除。

## 功能

- 自动检测字幕区域，也支持调用方指定 `[ymin, ymax, xmin, xmax]`。
- 默认使用检测框生成矩形掩膜；可选 `glyph` 逐帧提取白色描边字形，减少整行背景重绘。
- 提供同步/异步擦除、区域检测、进度查询和结果下载接口。
- 保留源视频分辨率、音频和音视频起始偏移；无音轨时输出无声视频。
- 支持 NVIDIA CUDA；CPU、macOS 和 DirectML 可运行传统路径，但 Glyph 的非 CUDA 设备主要用于回退，不代表已完成画质验证。

## 文档导航

- [API 参考](docs/api.md)：端点、请求示例、参数、错误码、异步任务与环境变量。
- [Glyph 处理流程](docs/glyph_pipeline.md)：当前 `glyph_v5` 的掩膜补检、标题保护、推理和审计行为。
- [Vast.ai 运维手册](docs/vast_ai_gpu_service_runbook_zh.md)：镜像、启动、验证、更新和销毁。
- [AGENTS.md](AGENTS.md)：开发与自动化 agent 必须遵守的项目约定。

## 快速开始

### 环境要求

- Python 3.11+
- FFmpeg：本地运行需能使用项目内置或系统 FFmpeg；GPU Docker 镜像已包含。
- NVIDIA GPU 推荐使用 Docker/CUDA 环境。模型权重已按项目现有目录组织，不要在未确认来源时下载替换。

### 安装

```bash
git clone https://github.com/liudunxu/video-subtitle-remover.git
cd video-subtitle-remover

# NVIDIA GPU（CUDA 12.6）
uv sync --extra cuda12

# 其他环境三选一
uv sync --extra cpu       # CPU
uv sync --extra macos     # Apple Silicon
uv sync --extra directml  # Windows AMD/Intel GPU
```

依赖版本以 `pyproject.toml` 为准。使用 pip 时先安装 `requirements.txt`，再按平台安装 PyTorch、PaddlePaddle 和 ONNX Runtime；不要混用不同 CUDA 系列的 wheel。

### 启动 API

```bash
uv run python api.py
# 默认 http://127.0.0.1:6006

HOST=0.0.0.0 PORT=6006 uv run python api.py
```

健康检查与能力查询：

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/health
curl --fail-with-body -sS http://127.0.0.1:6006/api/capabilities
```

### 使用 CLI

```bash
uv run python backend/main.py \
  -i test/test.mp4 \
  -o output.mp4 \
  --inpaint-mode sttn-det

# 指定一个或多个字幕区域，坐标顺序为 YMIN YMAX XMIN XMAX
uv run python backend/main.py \
  -i input.mp4 -o output.mp4 \
  -c 900 1000 100 1800 \
  --inpaint-mode sttn-det
```

CLI 默认是 `sttn-auto`，与 API 默认的检测驱动 `sttn` 不同。完整选项运行 `python backend/main.py --help`。

## API 快速调用

### 同步擦除

上传本地视频并自动检测字幕区域：

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/remove-subtitle \
  -H 'X-Job-Id: example-sync-1' \
  -F 'video=@input.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"sttn"}}' \
  -o result.json
```

同步请求会一直等待上传、排队和处理结束。客户端及反向代理超时必须覆盖整个处理时间。

### 异步擦除

长视频建议使用异步接口。任务持久登记后返回，调用方通过稳定的 job ID 查询：

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/jobs/remove-subtitle \
  -H 'X-Job-Id: example-async-1' \
  -F 'video=@input.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"propainter","mask_strategy":"glyph"}}'

curl --fail-with-body -sS \
  http://127.0.0.1:6006/api/jobs/example-async-1
```

成功响应中的 `download_url` 可直接用于下载。提交响应丢失时先查询原 job ID，不要换新 ID 盲目重试；完整幂等、恢复和过期规则见 [API 参考](docs/api.md)。

### 主要端点

| 端点 | 方法 | 用途 |
|---|---|---|
| `/health` | GET | 健康检查；别名 `/api/health` |
| `/api/capabilities` | GET | 模型、OCR preset、功能开关和工作目录标识 |
| `/api/status` | GET | 版本、运行代码、工作目录、磁盘和活跃任务 |
| `/api/remove-subtitle` | POST | 同步擦除 |
| `/api/jobs/remove-subtitle` | POST | 异步上传并登记擦除任务 |
| `/api/jobs/{job_id}` | GET | 查询异步任务 |
| `/api/detect-subtitle-area` | POST | 自动检测字幕区域 |
| `/api/progress/{job_id}` | GET | 查询同步任务实时进度 |
| `/download/{job_id}/{filename}` | GET | 下载结果 |

## 常用配置

`sub_area` 使用原始视频像素坐标 `[ymin, ymax, xmin, xmax]`，原点在左上角。未传时默认自动检测；显式传入的区域默认不扩边，可通过 `options.sub_area_margin` 调整。

| 参数 | API 默认值 | 说明 |
|---|---|---|
| `mode` | `sttn` | `sttn` / `lama` / `propainter` / `lama_area` / `blur_cover` |
| `mask_strategy` | `rectangle` | 默认矩形掩膜；`glyph` 仅支持 STTN/ProPainter |
| `auto_detect_area` | `true` | 未传 `sub_area` 时先自动检测，失败或为空则全帧 OCR |
| `subtitle_area_deviation_pixel` | `12` | 矩形掩膜 X 方向外扩像素 |
| `subtitle_area_deviation_pixel_y` | `16` | 矩形掩膜 Y 方向外扩像素 |
| `sttn_band_margin` | `80` | STTN 裁剪带上下文余量；传 `0` 使用环境变量 |
| `sttn_input_width` / `height` | `0` | `0` 使用环境变量或 432×240；可选 864×240、864×480 |
| `ocr_preset` | `default` | `default` / `fast` / `turbo` / `fuzzy` / `ultra` / `multiline` / `aggressive` |
| `ocr_sample_step` | `0` | 自适应采样；`1` 为逐帧；Glyph 仅允许 `0/1/2` |
| `bbox_min_inside_ratio` | Glyph `0.995`，其他 `1.0` | OCR 框在选区内的最小面积占比 |
| `empty_detection_full_inpaint` | `false` | STTN 空 OCR 时是否整区重绘；默认返回 HTTP 422 |
| `post_lama_refine` | `false` | STTN 后残字修边，可能抹平纹理 |
| `auto_residual_cleanup` / `post_verify_blur` | `false` | 可选残字清理/复检模糊，不建议默认同时开启 |

1080p 竖屏可对照尝试 `sttn_input_width=864`、`sttn_input_height=240`、`sttn_band_margin=80`；这只是单个短片的经验折中，不是全局默认，也不保证复杂纹理无重建痕迹。

### Glyph 快速使用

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

Glyph 面向白色、深色描边字幕。它会自动进行短字/窄行/双语/描边补检、短暂淡出和水平转场补齐，以及背景标题和特定静止片头片名保护；这些不是独立开关。彩色字幕、持续 OCR 漏检、复杂运动或长期半透明字幕仍可能失败。详见 [Glyph 处理流程](docs/glyph_pipeline.md)。

## Docker 与 Vast.ai

```bash
docker build -f docker/Dockerfile.gpu \
  -t liudunxu/video-subtitle-remover:vast-gpu .

docker run --gpus all -p 6006:6006 \
  liudunxu/video-subtitle-remover:vast-gpu
```

Vast.ai 使用统一管理脚本：

```bash
export VAST_API_KEY='<your-key>'
python scripts/vast_ai_manager.py status
python scripts/vast_ai_manager.py start
python scripts/vast_ai_manager.py logs <instance_id>
python scripts/vast_ai_manager.py stop
```

`stop` 会删除所有标签以 `video-subtitle-remover-api-` 开头的实例。镜像启动时会同步最新代码，代码更新通常只需推送并重启实例；依赖、系统环境或模型权重变化仍需重建镜像。操作前请阅读 [运维手册](docs/vast_ai_gpu_service_runbook_zh.md)。

## 开发

```bash
python -m pytest tests/ -q
python api.py --help
python backend/main.py --help
```

单元测试通过 mock 避免加载真实模型和执行 GPU 推理。修改接口、掩膜或任务生命周期时，应运行对应测试并同步更新文档；真实画质仍需用目标视频做端到端验证。

主要目录：

```text
api.py                    HTTP API 与同步任务编排
async_jobs.py             持久化异步队列和恢复
backend/main.py           CLI 与传统处理链
backend/inpaint/          STTN / LaMa / ProPainter / Glyph
backend/tools/            OCR、视频 I/O、掩膜和训练工具
docs/                     API、算法和运维文档
scripts/vast_ai_manager.py Vast.ai 实例管理
tests/                    无需真实模型推理的回归测试
```

## 限制

- 输出按固定帧率（CFR）编码；可变帧率素材需先确认时间轴要求。
- 字幕检测为空可能是 OCR 漏检或选区不正确，不等于视频一定没有字幕。
- 自动补检只使用当前帧证据和受限的邻帧依据，不能保证所有字体、转场和背景都能恢复。
- 模型修复可能留下模糊、接缝或闪烁；短片实验不能替代完整视频检查。

## License

[Apache-2.0](LICENSE)。项目基于上游 Video Subtitle Remover，当前分支专注 API 与服务化部署。
