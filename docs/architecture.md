# 系统架构与视频处理流程

[快速上手](../README.md) · **系统架构** · [HTTP API](api.md) · [Glyph 算法](glyph_pipeline.md) · [GPU 部署](vast_ai_gpu_service_runbook_zh.md)

本地处理一段视频可直接用 CLI。需要自动寻找字幕带、按字形修复或查询任务状态时，使用 HTTP 服务。

[入口与调度](#系统架构) · [选区决策](#从选区到掩膜) · [工作目录](#工作目录与恢复) · [验收](#输出与验收) · [源码索引](#源码索引)

## 系统架构

[![CLI 直接调用传统修复。同步 HTTP 和持久化异步任务共用处理入口，可选择传统、区域或 Glyph 路径。](diagrams/architecture.svg)](diagrams/architecture.svg)

图中展示有实际修改的视频。仅检测请求直接返回坐标。Glyph 无可编辑字形时直接复制原片，跳过模型推理与重新编码。

| 入口 | 如何调度 | 从哪里拿结果 |
|---|---|---|
| `vsr-cli` | 本地进程调用 `SubtitleRemover`，默认 `sttn-auto` | `-o` 指定的文件或源文件旁的输出 |
| [同步擦除](api.md#同步擦除) | 请求线程等待处理锁，直至处理完成才返回 | POST 响应中的绝对 `download_url` |
| [异步擦除](api.md#异步擦除) | 先持久化再排队，单个工作线程取任务 | 查询到 `succeeded` 后拼接服务地址与相对 `download_url` |
| [独立检测](api.md#区域检测) | 请求线程在处理锁内检测，不执行修复 | 响应中的 `sub_area`，未找到时为 `null` |

**并发边界**　HTTP 服务可以并发接收上传、查询状态和下载。同步请求的自动定位与擦除分别获取 `PROCESS_LOCK`，异步工作线程获得同一把可重入锁后才将任务从 `queued` 置为 `running`。同一进程的模型处理串行执行。同步请求不进入持久队列，两类请求之间没有统一的先到先执行承诺。

## 从选区到掩膜

**选区**决定去哪里找字幕，**掩膜**决定修复哪些像素。以 API 默认的 `mode=sttn`、`mask_strategy=rectangle` 为例，先决定搜索范围，再根据 OCR 结果决定是否修复。

```mermaid
flowchart TD
    A{有选区？} -->|是| B[按设置扩边并裁到帧内]
    A -->|否| C[自动定位字幕带]
    C -->|找到| D[使用检测区域]
    C -->|为空或失败| E[使用全帧]
    B --> F{检测到文字？}
    D --> F
    E --> F
    F -->|有| G[外扩检测框后修复]
    F -->|无，默认| H[返回 422]
    F -->|无，允许兜底| I[整区重绘]
    classDef check fill:#165785,stroke:#739fc4,color:#fff
    class A,F check
    classDef result fill:#0b655f,stroke:#68b9ae,color:#fff
    class G result
    classDef warning fill:#874019,stroke:#d7a681,color:#fff
    class H,I warning
```

- **手动选区**按 `[ymin, ymax, xmin, xmax]` 传原图像素。默认 `sub_area_margin=0`，与画面无交集时返回 400。矩形外扩默认水平 12、垂直 16 像素，可能超出 OCR 选区。
- **自动定位**仅在未指定选区且 `auto_detect_area=true` 时运行。关闭定位且没有选区时使用全帧。`auto_detected_area` 表示是否采用了自动找到的区域。
- **整区重绘**会影响背景。`empty_detection_full_inpaint=true` 只在空检测触发重绘时设置 `fallback_triggered=true`。`sttn_skip_detection=true` 直接跳过擦除 OCR，仍可能先自动定位，此时 `fallback_triggered=false`。没有选区时整帧都有可能被重绘。
- **Glyph** 用当前帧笔画生成掩膜，先做受限补检与标题保护，再按镜头分窗。参阅[处理顺序](glyph_pipeline.md#当前执行顺序)和[窗口示意](glyph_pipeline.md#推理传播与编码)。

## 工作目录与恢复

每个 HTTP 服务进程独占一个 `VSR_API_WORK_DIR`。所有权锁避免两个进程恢复同一任务。客户端用 `job_store_id` 确认服务地址仍对应原工作目录。

```text
VSR_API_WORK_DIR/
├── .async-owner.lock           服务进程持有
├── .async-store-id             工作目录标识
├── incoming/receive-…/         异步上传暂存
└── jobs/<job_id>/
    ├── .async-job.json         异步状态、指纹和执行参数
    ├── .async-job.lock         异步工作线程领取任务时持有
    ├── source.mp4              异步输入示例
    └── …                       输出视频、Glyph 审计等
```

同步任务也用 `jobs/<job_id>/` 存放文件，进度仅在内存中。异步状态使用临时文件和原子替换写入。**重启只自动恢复排队中的任务**，中断与状态损坏的判断见[恢复表](api.md#队列与恢复)。任务目录默认保留 6 小时，清理后幂等记录一起失效。

## 输出与验收

实际修复视频按源分辨率输出 H.264 CFR。封装时复制视频流，保留第一条音轨全长和相对起点，AAC 直接复制，其他格式转 AAC 320k。FFmpeg 出错会使任务失败。可用以下命令比较示例输入和输出。

```bash
for video in test/test.mp4 cleaned.mp4; do
  ffprobe -v error -show_entries format=filename,duration:stream=codec_name,width,height,nb_frames,start_time,duration \
    -of json "$video"
done
```

| 关注点 | 对照方式 |
|---|---|
| 擦除效果 | 逐帧查看首尾、换字、切镜、遮挡和复杂纹理。区分漏检、误擦和模型重建痕迹 |
| 速度 | 固定视频、选区、模型、硬件与采样步长。分别记录冷启动、预热后多次耗时中位数和处理帧数 |
| 资源 | 对照显存峰值、磁盘余量和 [Glyph 临时空间估算](glyph_pipeline.md#资源与验证边界)。按实际占用时长和实例单价估算费用 |
| 音画同步 | 核对帧数、时长和音视频起点。可变帧率素材再检查片头、片中和片尾同步 |

## 源码索引

| 关注点 | 主要入口 |
|---|---|
| 请求、参数与结果 | [api.py](../api.py) 中的 `RemoverAPIHandler`、`_process_removal`、`_removal_result` |
| 队列、幂等与恢复 | [async_jobs.py](../async_jobs.py) 中的 `AsyncJobs` |
| CLI 与传统修复 | [backend/main.py](../backend/main.py) 与[配置单例](../backend/config.py) |
| OCR、矩形掩膜与裁剪 | [subtitle_detect.py](../backend/tools/subtitle_detect.py)、[inpaint_tools.py](../backend/tools/inpaint_tools.py)、[sttn_det_inpaint.py](../backend/inpaint/sttn_det_inpaint.py) |
| 字形、分窗与合成 | [glyph_pipeline.py](../backend/inpaint/glyph_pipeline.py) 与 [glyph_masks.py](../backend/tools/glyph_masks.py) |
| 音频封装 | [ffmpeg_cli.py](../backend/tools/ffmpeg_cli.py) 中的 `mux_audio_onto_video` |
| 容器和实例 | [启动自检](../docker/entrypoint-api-gpu.sh)、[代码同步](../docker/runtime_code.sh)、[实例管理](../scripts/vast_ai_manager.py) |

开发和运维约束以 [AGENTS.md](../AGENTS.md) 为准。
