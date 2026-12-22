简体中文 | [English](README_en.md)

# Video Subtitle Remover

从视频画面里定位并擦除硬字幕，提供本地 CLI、同步 HTTP API 和可恢复的异步任务队列。使用原分辨率像素坐标选择字幕区域，支持自动定位。单独的软字幕轨可以直接用封装工具移除，无需 AI 重绘。

[HTTP API](docs/api.md) · [Glyph 算法与审计](docs/glyph_pipeline.md) · [Vast.ai 部署](docs/vast_ai_gpu_service_runbook_zh.md) · [开发约定](AGENTS.md)

## 先选处理方式

| 需求 | 推荐起点 | 取舍 |
|---|---|---|
| 通用字幕、未知画面 | API 默认 `mode=sttn`，CLI 用 `sttn-det` | OCR 定位后修复外扩的矩形，先检查遮挡物和字幕交界处 |
| 已知字幕带、优先缩短耗时 | 传 `sub_area` 和 `ocr_preset=fast` | 跳过区域搜索，限制 OCR 输入高度。小字漏检时改回 `default` |
| 白字深描边、纹理背景 | `mode=sttn` 和 `mask_strategy=glyph` | 按字形修复，通常改动范围更小，需要额外扫描和临时磁盘 |
| 字幕很短或快速切换 | `ocr_sample_step=1` | 逐帧 OCR，检测开销更高 |
| 只需遮挡文字 | `mode=blur_cover` | 局部模糊，仍有可见痕迹 |

先用包含换字、切镜和运动的片段对照原片。彩字、半透明字、复杂运动和题头文字可能漏擦或误擦。修边、残字清理、复检模糊默认关闭，按残留类型逐项试用。使用 ProPainter 前请先核对[许可](#来源与许可)。

## 安装

使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.11 或 3.12。请安装带 `libx264` 的 [FFmpeg](https://ffmpeg.org/download.html)，确保 `ffmpeg` 和 `ffprobe` 都在 PATH。源码仓库附带部分平台的 FFmpeg，wheel 使用系统版本。首次使用 LaMa 或 ProPainter 时会在对应模型目录内合并权重分片，需要写权限。

```bash
git clone --depth 1 https://github.com/liudunxu/video-subtitle-remover.git
cd video-subtitle-remover
ffmpeg -version
ffprobe -version
uv sync --python 3.12 --extra cpu
```

上例用于 CPU。按平台将 `cpu` 换成 **一个** 对应的依赖组，Apple Silicon 用 `macos`，NVIDIA CUDA 12.6 用 `cuda12`，Windows AMD/Intel 用 `directml`。不要混装不同硬件组。后续命令使用 `--no-sync` 保留已安装的硬件依赖。版本和索引见 [pyproject.toml](pyproject.toml)。

## 命令行

```bash
uv run --no-sync vsr-cli -i test/test.mp4 -o output.mp4 --inpaint-mode sttn-det
uv run --no-sync vsr-cli --help
```

可重复传 `-c YMIN YMAX XMIN XMAX` 选择多个区域，例如在 1920×1080 视频上用 `-c 900 1050 100 1820`。省略 `-o` 时视频输出到源文件旁的 `<文件名>_no_sub.mp4`。**CLI 默认 `sttn-auto` 跳过检测，未选区域时整帧参与处理**。使用 Glyph 请走 HTTP API。

## HTTP API

```bash
uv run --no-sync vsr-api --host 127.0.0.1 --port 6006
```

在另一个终端中运行以下示例。下载示例用 [jq](https://jqlang.org/) 读取 JSON。选区按原视频的 `[ymin, ymax, xmin, xmax]` 排列，原点在左上角。删除 `sub_area` 字段可自动找字幕带。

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

同步请求会等待排队和处理完成。长片建议使用异步接口，示例采用白色描边字幕的 Glyph 方案。

```bash
STORE=$(curl -fsS "$BASE/api/capabilities" | jq -er '.job_store_id')
curl --fail-with-body -sS "$BASE/api/jobs/remove-subtitle" \
  -H "X-Job-Store-Id: $STORE" \
  -H 'X-Job-Id: episode-0001' \
  -F 'video=@input.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"sttn","mask_strategy":"glyph"}}'
curl -fsS -H "X-Job-Store-Id: $STORE" "$BASE/api/jobs/episode-0001"
```

状态为 `succeeded` 时将响应顶层的 `download_url` 相对路径拼到 `BASE` 后下载。保存 `job_store_id` 和任务 ID，连接中断后先查询同一 ID。超期清理后原 ID 可复用。空检测、重试和错误处理见 [API 契约](docs/api.md)。

## 输出和部署

- 实际修复的视频使用 H.264、原分辨率和固定帧率。保留第一条音轨的完整长度和音视频相对起点，AAC 直接复制，其他格式转 AAC。VFR 素材需检查音画同步。Glyph 无有效字形时复制原片并报告 `no_editable_glyphs`。
- 推理服务建议用 NVIDIA CUDA。Glyph 在非 CUDA 设备使用 CPU。API 支持读取服务端路径和远程 URL，默认无认证，请限制访问来源，公网部署需配置鉴权、网络隔离和上传限制。
- GPU 镜像构建和实例生命周期见 [Vast.ai 手册](docs/vast_ai_gpu_service_runbook_zh.md)。变更依赖、模型或系统环境后需要重建镜像。管理脚本的 `stop` 会销毁所有匹配项。

## 开发和验证

```bash
uv run --no-sync python -m pytest tests/ -q
uv run --no-sync vsr-api --help
uv run --no-sync vsr-cli --help
```

标准回归无需加载预训练权重。比较效果时固定视频、选区、设备和模型，分开记录首次加载与多轮耗时中位数。用 `ffprobe -v error -show_streams cleaned.mp4` 对照分辨率、帧数、音轨起点和时长。检查首尾帧、描边、遮挡和背景闪烁，Glyph 还可以比较审计中的 `masks_sha256` 与 `jobs`。

## 来源与许可

本项目基于 [YaoFANGUK/video-subtitle-remover](https://github.com/YaoFANGUK/video-subtitle-remover)，由 [liudunxu](https://github.com/liudunxu/video-subtitle-remover) 维护 HTTP API、CLI 和服务部署。保留上游作者及版权声明。

项目根许可为 [Apache-2.0](LICENSE)。第三方代码、模型权重和打包的二进制文件需分别遵守其许可。参阅 [STTN](https://github.com/researchmm/STTN) 的 [MIT 许可](licenses/STTN.txt) 和 [ProPainter](https://github.com/sczhou/ProPainter) 的 [S-Lab License 1.0](licenses/ProPainter.txt)。**ProPainter 仅允许非商业使用和再分发，商业用途需联系权利方取得授权**，包括分发含该组件的镜像时也应核对许可。
