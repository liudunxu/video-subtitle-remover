# 模型下载与离线运行

`vsr remove` 和 HTTP 服务默认使用 `ocr` 和 `sttn`，合计约 147 MiB。完整 Git 仓库和包含模型的容器会优先使用 `backend/models`。轻量 wheel 不含权重，首次用到某个模型时才会下载。为减少首个请求的等待时间，可在启动服务前预取。

```bash
vsr models download ocr
vsr models download sttn
vsr models list --verify
```

`vsr models list` 只检查本地文件和大小，`--verify` 还会校验 SHA-256。两者都不联网。`bundled` 表示可用的内置文件或分片，`cached` 表示已缓存。未使用的模型显示 `missing` 属于正常情况。若出现 `invalid`，命令会返回非零退出码，可重新执行 `vsr models download 模型名` 修复缓存。

| 模型名 | 大小 | 用途 |
| --- | ---: | --- |
| `ocr` | 84.2 MiB | 默认 PP-OCRv5 Server 文本检测 |
| `ocr-fast` | 4.7 MiB | PP-OCRv5 Mobile，需配置 `PP_OCRv5_MOBILE`。API 的 `ocr_preset=fast` 只调整检测策略 |
| `sttn` | 63.2 MiB | 检测驱动的 STTN 和 STTN 字形修复 |
| `sttn-auto` | 63.2 MiB | 传统 CLI 的 STTN 智能擦除 |
| `lama` | 196.3 MiB | LaMa 修复、图片及传统 ProPainter 的单帧回退 |
| `propainter` | 190.0 MiB | ProPainter 修复，包含光流和补全权重 |

OCR 只能在 CPU 上运行时（如 Apple Silicon），Server 检测可占到 Glyph 处理时间的一半。在工作目录的 `config/config.json` 中把 `Main.SubtitleDetectMode` 设为 `PP_OCRv5_MOBILE` 并重启，全部 OCR 改用 `ocr-fast`，检测耗时约为原来的 1/4 至 1/10。代价是更容易漏检：仓库 `test/` 的 5 个片段各取 6 秒对比，有 1 个漏掉了亮背景上的一条短字幕，其余 4 个的 Glyph 掩膜与 Server 基本一致。Paddle 能使用 GPU 时不建议更换。

## 离线部署

在目标机准备好 Python 依赖和 FFmpeg。复制完整仓库的 `backend/models` 到目标机，保留其目录结构。也可复制另一台机器缓存中对应版本的模型目录。使用实际运行服务的账号导入。

```bash
export VSR_MODEL_DIR="$HOME/.cache/vsr/models"
export VSR_OFFLINE=1
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
vsr models download all --from-dir /mnt/usb/backend/models
vsr models list --verify
```

`--from-dir` 接受已合并的权重或原始 Git 分片，本地导入失败时不会改用网络。只需要默认流程时，把 `all` 换成 `ocr` 和 `sttn` 分两次运行。也可以在联网的目标机先运行 `vsr models download all`，再启用离线模式。服务进程应沿用相同的缓存路径和环境变量。

`VSR_OFFLINE=1` 禁止 VSR 下载权重，缺少模型时会提示导入命令。`PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True` 关闭 PaddleX 的模型源连通性检查。这两个设置只控制模型相关行为。

## 缓存和镜像

- 默认缓存位于 `$XDG_CACHE_HOME/vsr/models`，未设置时使用 `~/.cache/vsr/models`。可用 `VSR_MODEL_DIR` 指定可写持久目录。其下按[模型清单](../backend/model_manifest.json)的 Git 提交分目录，全部模型约 602 MiB。
- 默认从 GitHub 的固定提交下载。自建镜像可设置 `VSR_MODEL_BASE_URL=https://mirror.example.com/backend/models`，保持与仓库相同的子目录和分片。地址需使用 HTTPS，不带凭据、查询参数或片段。
- 下载中断后重跑原命令即可。支持 HTTP Range 的服务可断点续传，否则重传当前文件或分片。下载的分片直接追加到同一个临时文件，校验长度和 SHA-256 后原子替换。完整仓库首次使用 LaMa 和 ProPainter 会在原目录合并分片，只读目录则使用缓存。
- 先停止使用该缓存的服务和任务，再运行 `vsr models clean lama --yes` 清除指定模型，或 `vsr models clean all --yes` 清除当前版本的全部缓存权重和下载临时文件。内置模型、其他版本和用户文件会保留。
