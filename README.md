简体中文 | [English](README_en.md)

# Video Subtitle Remover

定位并擦除烧录在画面里的**硬字幕**。用浏览器拖入视频，先看短片对比，再处理全片。也可以用命令行和 [HTTP API](docs/api.md) 批量处理。可关闭的软字幕轨直接用封装工具移除即可。

[工作台](docs/web.md) · [安装](#安装) · [模型与离线运行](docs/models.md) · [云端部署](docs/deployment.md) · [系统架构](docs/architecture.md) · [API 参考](docs/api.md) · [Glyph 算法](docs/glyph_pipeline.md) · [开发约定](AGENTS.md)

## 快速开始

已有源码和 [uv](https://docs.astral.sh/uv/getting-started/installation/)、Git、支持 libx264 的 FFmpeg 和 ffprobe 时，在仓库根目录执行以下命令。支持 Linux x86_64 和 Apple Silicon。首次下载可选[轻量安装](docs/deployment.md#首次安装)，跳过模型和样片。

```bash
bash install.sh
source .venv/bin/activate
vsr serve
```

打开 [http://127.0.0.1:6006/ui/](http://127.0.0.1:6006/ui/)，拖入视频，保持「均衡」和「自动定位」即可。预览只处理约 3 秒，仍会上传完整文件。处理全片会重新上传。

也可以直接运行 `vsr remove input.mp4`。安装脚本按硬件选择依赖并运行自检。随时用 `vsr doctor` 排查环境问题，`vsr models list --verify` 校验模型，`vsr update` 更新脚本安装的 Git 仓库。

[![Glyph 流程示意，从带字幕的原帧、OCR 检测框到字形掩膜和修复画面](docs/diagrams/removal.svg)](docs/glyph_pipeline.md)

*Glyph 流程示意。OCR 找到文字后，按笔画生成修复掩膜。默认模式使用外扩矩形。*

## 先选处理方式

- **常规字幕**　API 用默认 `mode=sttn`，`vsr remove` 可直接用默认设置。OCR 定位后修复外扩的矩形
- **已知字幕带**　传 `sub_area` 和 `ocr_preset=fast`，跳过区域搜索并缩小 OCR 输入。小字漏检时改回 `default`
- **白字深描边**　用 `mode=sttn` 和 `mask_strategy=glyph` 减少背景改动，需要额外扫描和临时磁盘
- **快速换字**　设 `ocr_sample_step=1` 逐帧检测，增加 OCR 开销
- **只需遮挡**　用 `mode=blur_cover` 局部模糊，画面仍会留下模糊痕迹

彩字、半透明字、复杂运动和题头文字可能漏擦或误擦。修边、残字清理、复检模糊默认关闭，按残留类型逐项试用。使用 ProPainter 前请先核对[许可](#来源与许可)。

## 安装

已有可用的云端服务时，直接用 [Python 客户端](#python-客户端)上传视频。本机只需 Python 3.11 或 3.12 和客户端脚本。

使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.11 或 3.12。请安装带 `libx264` 的新版 [FFmpeg](https://ffmpeg.org/download.html)，确保 `ffmpeg` 和 `ffprobe` 都在 PATH。程序优先使用这对系统工具，源码仓库附带部分平台的备用二进制文件。首次使用 LaMa 或 ProPainter 时会合并权重分片。只读源码目录可使用[模型缓存](docs/models.md)。

```bash
git clone --depth 1 https://github.com/liudunxu/video-subtitle-remover.git
cd video-subtitle-remover
ffmpeg -version
ffprobe -version
uv sync --python 3.12 --extra cpu
```

上例安装 CPU 依赖。按设备选择**一个**依赖组，替换命令中的 `cpu`。后续用 `--no-sync` 保留该组，版本和索引见 [pyproject.toml](pyproject.toml)。

| 环境 | `--extra` | 适用入口 |
|---|---|---|
| Linux CPU | `cpu` | CLI、HTTP |
| Linux + NVIDIA CUDA 12.6 | `cuda12` | CLI、HTTP，推荐用于 GPU 服务 |
| macOS Apple Silicon | `macos` | CLI、HTTP，STTN 含 Glyph 可用 MPS，OCR 和 ProPainter 使用 CPU |
| Windows AMD / Intel GPU | `directml` | 原生 CLI，HTTP 服务请在 WSL2 的 Linux 环境安装 |

默认自动选择硬件。Paddle 和 PyTorch 分别检测可用设备，程序根据 CPU 配额、可用内存和显存调整线程数、预取量和推理批量。要强制 OCR 和修复都使用 CPU，在工作目录的 `config/config.json` 中将 `Main.HardwareAcceleration` 设为 `false` 后重启。详见[设备选择与资源占用](docs/architecture.md#设备选择与资源占用)。

只想先验证环境时，可用下方命令截取 12 帧。将后续示例的 `test/test.mp4` 换成 `preview.mp4` 即可。检查画质请使用包含换字、运动与切镜的长片段。

```bash
ffmpeg -n -ss 0.8 -i test/test.mp4 -t 0.48 -c:v libx264 -preset fast -crf 16 -c:a aac preview.mp4
```

## 命令行

以下命令使用安装脚本创建的环境。自动定位和擦除与 API 共用同一条流程。坐标顺序为上、下、左、右，单位为原视频像素。

```bash
vsr remove input.mp4 --preview
vsr remove input.mp4
vsr remove input.mp4 --preset fine --area 900 1050 0 1920 -o clean.mp4
```

预览默认写到源文件旁的 `<文件名>_preview.mp4`，全片写到 `<文件名>_no_sub.mp4`。已有同名文件时退出，另用 `-o` 指定新路径。模式可选 `fast`、`balanced`（默认）、`fine`，详见[预设与预览](docs/api.md#预设与预览)。

### 传统命令行

```bash
uv run --no-sync vsr-cli -i test/test.mp4 -o output.mp4 --inpaint-mode sttn-det
uv run --no-sync vsr-cli --help
```

可重复传 `-c YMIN YMAX XMIN XMAX` 选择多个区域，例如在 1920×1080 视频上用 `-c 900 1050 100 1820`。省略 `-o` 时视频输出到源文件旁的 `<文件名>_no_sub.mp4`。**`vsr-cli` 默认 `sttn-auto` 跳过检测，未选区域时整帧参与处理**。使用 Glyph 可选 `vsr remove --preset fine` 或 HTTP API。

## HTTP API

HTTP 队列依赖 POSIX 文件锁。在本机启动服务时，建议只监听回环地址。

```bash
uv run --no-sync vsr-api --host 127.0.0.1 --port 6006
```

**对外部署前**，请启用 HTTPS、限制访问来源和上传大小，并在服务端设置环境变量 `VSR_API_KEY`。默认无认证，服务可读取本地文件和远程 URL。设置密钥后，健康检查和工作台静态页面仍公开。API 客户端使用 Bearer 凭据，视频默认只接受上传。若需读取服务端文件，将 `VSR_API_INPUT_ROOT` 指向专用输入目录。设置该目录也会禁用远程 URL。详见 [API 环境变量](docs/api.md#环境变量)。

### Python 客户端

在另一终端运行[标准库脚本](scripts/remove_subtitles.py)。使用云服务时，把 `BASE` 换成可信的 HTTPS 地址，并通过客户端环境变量 `VSR_API_KEY` 提供同一密钥。脚本会分块上传、按 `Retry-After` 轮询并下载。默认自动定位字幕，用 STTN 擦除。

```bash
BASE=http://127.0.0.1:6006
python3 scripts/remove_subtitles.py --base-url "$BASE" --input test/test.mp4 --output cleaned.mp4
```

- 使用 Glyph 时追加 `--payload '{"options":{"mask_strategy":"glyph"}}'`。其他参数见[擦除选项](docs/api.md#擦除-options)。
- 上传前会打印 `--job-id` 和 `--store-id`。断线或轮询超时后，保持服务地址和输出路径不变，用打印的两项替换 `--input test/test.mp4`，去掉 `--payload`。这样只查询原任务和下载结果。默认轮询上限为 3600 秒，可用 `--timeout` 调整。
- 下载中断时保留 `cleaned.mp4.part` 和 `cleaned.mp4.part.json`。恢复时会校验 ETag，文件版本变化时从头下载。**下载完整后会替换已有的同名输出**，不同任务请使用不同输出路径。

### 本机同步请求

下例用于未启用认证的本机服务，使用 [jq](https://jqlang.org/) 读取 JSON。选区按原视频的 `[ymin, ymax, xmin, xmax]` 排列，原点在左上角。

```bash
BASE=http://127.0.0.1:6006
curl -fsS "$BASE/health"
curl -fsS "$BASE/api/capabilities"

curl --fail-with-body -sS "$BASE/api/remove-subtitle" \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"sub_area":[382,469,0,852],"options":{"mode":"sttn","ocr_preset":"fast"}}' \
  -o result.json &&
  curl -fsS "$(jq -er '.download_url' result.json)" -o sync-cleaned.mp4
```

`test/test.mp4` 是 852×480 的样片。换成自己的视频时请重新确定坐标，或省略 `sub_area`。同步请求会等待处理锁和封装完成。长片建议使用[异步提交与下载](docs/api.md#异步擦除)。接入应用时参阅 [API 参考](docs/api.md)，或将 [OpenAPI 3.1 文件](docs/openapi.yaml) 导入调试工具。

## 输出和部署

| 遇到的情况 | 建议操作 |
|---|---|
| 需要先确认字幕位置 | [仅检测区域](docs/api.md#区域检测)，核对返回的 `sub_area` |
| 同步 STTN 返回 422 | 先检查选区，再调整 OCR。参阅[选区与掩膜决策图](docs/architecture.md#从选区到掩膜) |
| Glyph 输出和原片相同 | 检查 `processing.skipped_reason` 与[审计记录](docs/glyph_pipeline.md#审计与排障) |
| 想确认音画同步 | 实际修复输出 H.264 CFR，保留第一条音轨全长和音视频相对起点。按[验收步骤](docs/architecture.md#输出与验收)检查可变帧率素材 |
| 在已有云主机或 GPU 平台上部署 | 参考[无 Docker 部署指南](docs/deployment.md)，包含 CPU、CUDA、RunPod、SSH 转发和 Cloudflare Tunnel |
| 自动租用 Vast.ai 实例 | 先看[镜像与启动流程](docs/vast_ai_gpu_service_runbook_zh.md)。管理脚本的 `stop` 会销毁全部匹配实例 |

## 开发和验证

```bash
uv run --no-sync python -m pytest tests/ -q
uv run --no-sync vsr-api --help
uv run --no-sync vsr-cli --help
```

标准回归无需加载预训练权重。改动擦除流程后，请另用真实视频对照画质、耗时与资源占用。Glyph 可同时比较审计中的 `masks_sha256` 与 `jobs`。

需要量化对比时，在源码目录运行 `uv run --no-sync python scripts/benchmark_removal.py --device auto`。改为 `--device cpu` 可测纯 CPU。该[合成视频基准](docs/architecture.md#可重复的-glyph-基准)会加载真实权重，报告冷启动、后续运行、内存峰值和画面误差。

## 来源与许可

本项目基于 [YaoFANGUK/video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover)，由 [liudunxu](https://github.com/liudunxu/video-subtitle-remover) 维护 HTTP API、CLI 和服务部署。保留上游作者及版权声明。

项目根许可为 [Apache-2.0](LICENSE)。第三方代码、模型权重和打包的二进制文件需分别遵守其许可。参阅 [STTN](https://github.com/researchmm/STTN) 的 [MIT 许可](licenses/STTN.txt) 和 [ProPainter](https://github.com/sczhou/ProPainter) 的 [S-Lab License 1.0](licenses/ProPainter.txt)。**ProPainter 仅允许非商业使用和再分发，商业用途需联系权利方取得授权**，包括分发含该组件的镜像时也应核对许可。
