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

## 评估过但未采用的方案

以下结论基于 2026 年 12 月的公开资料。权重发布或许可变化后需重新评估。

| 方案 | 未采用的原因 |
| --- | --- |
| [SEDiT](https://arxiv.org/abs/2605.14894)、[DeOverlay](https://arxiv.org/abs/2610.26081)、[SmartEraser](https://arxiv.org/abs/2611.38788)、[HintErase](https://arxiv.org/abs/2611.13711) | 字幕专用模型，未公开权重和推理代码 |
| [CLEAR](https://github.com/silent-commit/CLEAR) | 免掩膜，需要 GPU。MFVSR 字幕区 PSNR 为 12.0 dB，ProPainter 为 19.7 dB |
| [DiffuEraser](https://github.com/lixiaowen-xw/DiffuEraser) | 需要 GPU，官方给出 640×360 占 12 GB 显存、1280×720 占 33 GB。以 ProPainter 为先验，受同一非商用许可约束。MFVSR 字幕区比 ProPainter 高 1.7 dB，区外低 1.2 dB |
| [MiniMax-Remover](https://github.com/zibojia/MiniMax-Remover) | 需要 GPU。权重为 CC BY-NC 4.0。MFVSR 字幕区比 ProPainter 高 0.7 dB，区外低 3.4 dB |
| [EffectErase](https://github.com/FudanCVL/EffectErase)、[VOID](https://github.com/netflix/void-model) | 通用物体擦除，需要 GPU。前者仅限研究使用，后者要求 40 GB 以上显存和额外的分割、VLM 预处理 |
| [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) | 可在 CPU 运行的单帧修复。权重不在其 MIT 许可范围内，上游未授权商用和再分发 |
| PP-OCRv6 检测 | 升级依赖后没有超出 PP-OCRv5 Mobile 的收益，详见下文 |

[MFVSR](https://arxiv.org/abs/2610.18461) 是字幕擦除评测集，向模型提供矩形框掩膜。Glyph 使用笔画掩膜，这些分数不能直接换算成本仓库的收益。本仓库尚未在该评测集上测试。

PP-OCRv6 检测模型需要 `paddleocr>=3.7` 和 `paddlepaddle>=3.1`，在当前锁定的 `paddlepaddle==3.0.0` 上[加载失败](https://github.com/PaddlePaddle/PaddleOCR/issues/18434)。用 paddleocr 3.8.0 和 paddlepaddle 3.2.2 在 Apple Silicon 的 CPU 上对比了仓库 `test/` 的 5 个片段各 6 秒，使用 `default` 预设，只比较 Glyph 掩膜：

- tiny、small、medium 三档都和 Mobile 一样，漏掉了亮背景上的那条短字幕。
- 检测总耗时 medium 约为 Server 的 3/4，small 约 1/6，tiny 和 Mobile 约 1/10。两路并行测得，仅作相对比较。
- medium 在一个片段上比 Server 少覆盖 19% 的掩膜像素，tiny 在另一个片段上少覆盖 16%。
