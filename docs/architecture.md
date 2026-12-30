# 系统架构与视频处理流程

[快速上手](../README.md) · **系统架构** · [HTTP API](api.md) · [Glyph 算法](glyph_pipeline.md) · [GPU 部署](vast_ai_gpu_service_runbook_zh.md)

`vsr remove` 在本机直接调用与 HTTP 服务相同的擦除流程，支持自动寻找字幕带和按字形修复。[工作台](web.md) 用异步 API 提交、查询、取消和下载任务。

[入口与调度](#系统架构) · [选区决策](#从选区到掩膜) · [工作目录](#工作目录与恢复) · [验收](#输出与验收) · [源码索引](#源码索引)

## 系统架构

[![CLI 直接调用传统修复。同步 HTTP 和持久化异步任务共用处理入口，可选择传统、区域或 Glyph 路径。](diagrams/architecture.svg)](diagrams/architecture.svg)

图中展示有实际修改的视频。仅检测请求直接返回坐标。Glyph 无可编辑字形时直接复制原片，跳过模型推理与重新编码。

| 入口 | 如何调度 | 从哪里拿结果 |
|---|---|---|
| `vsr remove` | 本地进程调用 `_process_removal`，共用 API 预设和参数校验 | 临时目录完成处理后发布到输出路径，拒绝覆盖 |
| `vsr-cli` | 本地进程调用 `SubtitleRemover`，默认 `sttn-auto` | `-o` 指定的文件或源文件旁的输出 |
| [同步擦除](api.md#同步擦除) | 请求线程等待处理锁，直至处理完成才返回 | POST 响应中的绝对 `download_url` |
| [异步擦除](api.md#异步擦除) | 先校验请求参数并持久化，再由单个工作线程取任务 | 按 `Location` 和 `Retry-After` 查询到 `done=true`，仅 `succeeded` 时拼接服务地址与相对 `download_url` |
| [独立检测](api.md#区域检测) | 请求线程在处理锁内检测，不执行修复 | 响应中的 `sub_area`，未找到时为 `null` |

**并发边界**　HTTP 服务可以并发接收上传、查询状态和下载。同步请求的自动定位与擦除分别获取 `PROCESS_LOCK`，异步工作线程获得同一把可重入锁后才将任务从 `queued` 置为 `running`。同一进程的模型处理串行执行。同步请求不进入持久队列，两类请求之间没有统一的先到先执行承诺。

**预览**　`preview=true` 时，先按原视频尺寸校验手动选区，再对长片最多定位 9 个候选画面，拼成约 3 秒的静音对照视频。自动定位和擦除只处理这个短片。异步任务在成功后同时发布对照片和结果，原上传文件不在下载列表中。全片任务独立运行。

## 从选区到掩膜

**选区**决定去哪里找字幕，**掩膜**决定修复哪些像素。以 API 默认的 `mode=sttn`、`mask_strategy=rectangle` 为例，先决定搜索范围，再根据 OCR 结果决定是否修复。

```mermaid
flowchart TD
    A{有选区？} -->|是| B[按设置扩边并裁到帧内]
    A -->|否| C[自动定位字幕带]
    C -->|找到| D[使用检测区域]
    C -->|为空或失败| E[使用全帧]
    B --> F{有通过筛选的字幕框？}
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
- **检测驱动 STTN** 先做长宽筛选。过滤后没有可用框时按空检测处理。给字幕段扩展时间范围时保留各段的框，合并短区间供模型共享邻帧。字幕换位时，批内联合掩膜只决定裁剪带，各帧按所属段的掩膜推理和合成。连续相同的框复用缩放后的掩膜与混合权重。
- **整区重绘**会影响背景。`empty_detection_full_inpaint=true` 只在空检测触发重绘时设置 `fallback_triggered=true`。`sttn_skip_detection=true` 直接跳过擦除 OCR，仍可能先自动定位，此时 `fallback_triggered=false`。没有选区时整帧都有可能被重绘。
- **Glyph** 用当前帧笔画生成掩膜，先做受限补检与标题保护，再按镜头分窗。参阅[处理顺序](glyph_pipeline.md#当前执行顺序)和[窗口示意](glyph_pipeline.md#推理传播与编码)。

## 设备选择与资源占用

`config/config.json` 中的 `Main.HardwareAcceleration=false` 让 OCR 和修复都使用 CPU。默认开启时，PaddleOCR 仅在 Paddle 支持 CUDA 且能看到设备时使用 GPU。修复按模型支持情况优先选择 CUDA、Apple MPS、DirectML，无法加速时使用 CPU。Glyph 实际使用的设备记录在 `processing.device`。要求 GPU 的服务仍需通过启动自检。

| 处理阶段 | 可用的加速路径 | 减少资源占用的方式 |
|---|---|---|
| 区域定位、字幕检测 | Paddle CUDA | 定位采样点相邻时连续读帧。擦除 OCR 结束后释放检测器引用，保留已检测的框 |
| STTN | CUDA、Apple MPS，传统 CLI 还支持 DirectML | 只编码修复用到的邻帧和参考帧。较大的注意力矩阵可按查询行分块，每行仍看到全部上下文。相同矩形掩膜只传输一份 |
| ProPainter | CUDA | 双向光流复用每帧的特征，按内存余量分批计算相邻帧对。像素双向传播只汇总最终输出，跳过无目标的局部邻域。传统单帧批次仅使用 LaMa |
| LaMa / OpenCV | LaMa 可用 CUDA 和 MPS，OpenCV 使用 CPU | 检测驱动的视频路径每批分别装入最多 4 帧和 1 帧 |

CPU 线程上限参考逻辑核数、进程亲和性、Linux 容器的 `/sys/fs/cgroup/cpu.max` 和用户设置的 OpenMP、MKL 线程限制。初始化硬件时只调低超出上限的 PyTorch 线程数。CPU OCR 至多 10 线程，可选修边至多 8 线程。

主机可用内存由 psutil 读取，Linux 还参考标准 cgroup v2 挂载下的 `memory.max` 和 `memory.current`。CUDA 按所选设备的空闲显存和 PyTorch 可复用缓存估算，MPS 取主机可用内存与建议工作集剩余额度的较小值。预取队列最多 10 帧，约占主机可用内存的 1/32 以内。卷积、光流等阶段各按约四分之一的当前可用空间估算批量，读不到余量时按 256 MiB 估算，最小批量为 1。

STTN 逐帧编解码和 ProPainter 解码在 CPU、CUDA 和 MPS 的可用路径上用实际帧校准批量。当可用批量至少为 2 且输入够三批时，分别用整批和半批预热、计时，不重复推理。只有半批的每帧耗时低 10% 以上才改用半批。设备、数据类型和形状匹配时，同一层复用结果，仍受当前内存余量限制。CUDA 内存不足时减半重试并记住缩小后的批量，单帧仍失败时返回错误。不会因此降低模型分辨率、改变 Glyph 窗口或自动切成整区重绘。

串行 HTTP 擦除最多复用一套修复网络，按设备、模型、精度和权重文件区分。每次请求重新设置处理参数，不缓存用户帧、掩膜或 OCR 结果。切换权重、任务异常或 cuDNN 重试时清空缓存。模型加载后和进入、退出擦除阶段时，如果设备可用空间未知或低于 2 GiB，也会放弃保留权重。CLI 单独加载。

传统视频路径在独占的原帧上写回结果，重叠裁剪带先保留所需的原始像素。若实际缓冲帧数超过主机内存预算，只把当前批次的 BGR 帧写入系统临时目录并映射读取，批次结束后释放。此时磁盘需容纳最多 `批量 × 宽 × 高 × 3` 字节。Glyph 使用[按位存储的掩膜和流式合成](glyph_pipeline.md#资源与验证边界)。

## 工作目录与恢复

每个 HTTP 服务进程独占一个 `VSR_API_WORK_DIR`。所有权锁避免两个进程恢复同一任务。客户端用 `job_store_id` 确认服务地址仍对应原工作目录。

接收 multipart 前，服务按磁盘余量、并发上传和待处理异步任务的预计输出[检查空间](api.md#保留与清理)。异步上传时边写文件边计算摘要，参数和视频摘要共同构成幂等指纹。队列恢复时按已保存的原片大小重建输出预算。临时映射和实际编码产物大小仍取决于素材。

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

同步任务也用 `jobs/<job_id>/` 存放文件，进度仅在内存中。启用[鉴权或输入目录限制](api.md#鉴权与视频来源)时，同步产物须有对应的 `.published-<文件名>` 标记才能下载。异步下载只允许成功状态记录中的产物。下载前打开文件并登记引用计数，按打开文件的身份和版本生成 ETag，支持[单段续传](api.md#断点续传)。

异步状态通过临时文件和原子替换写入。成功时保存视频相对路径、兜底标记及可选的 Glyph 审计摘要。处理错误仅记录错误码、异常类型和可用的 HTTP 状态码。**重启只自动恢复排队中的任务**，中断与状态损坏的判断见[恢复表](api.md#队列与恢复)。任务目录默认保留 6 小时，清理后幂等记录一起失效。

排队中取消会立即写入终态并释放名额。运行中取消通过当前处理线程的事件传递，在检测、推理、写帧或封装边界停止，沿用原有资源清理。发布结果前在同一把状态锁下再次检查事件。任务作用域同时收集[各阶段耗时](api.md#处理耗时)，退出时清除上下文。

## 输出与验收

实际修复视频按源分辨率输出 H.264 CFR。画面以 BGR 交给 FFmpeg，转 YUV 时使用精确舍入。OpenCV 解码一侧的转换仍会让未改动的像素亮度平均低约 1 级。封装时复制视频流，保留第一条音轨全长和相对起点，AAC 直接复制，其他格式转 AAC 320k。优先选用 PATH 中配套的 FFmpeg 和 ffprobe。部分旧版 FFmpeg 可能把延迟起播的 AAC 末包标短，因此对起点大于零的 AAC 再核对封装后的音轨，缺失或时长缩短超过 1 毫秒会使任务失败。可用以下命令比较示例输入和输出。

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

### 可重复的 Glyph 基准

在源码目录执行以下命令。脚本生成 96 帧的 640×360 运动背景，含空白帧、单帧字幕和跨窗口换字，使用固定选区和 `fast` OCR。默认在同一进程运行两轮，可用 `--runs` 增加重复次数，`--mode propainter` 切换模型。

```bash
python scripts/benchmark_removal.py --mode sttn --device cpu
python scripts/benchmark_removal.py --mode sttn --device auto
```

标准输出为 JSON。首轮含按需加载，后续轮可复用权重。计时涵盖擦除、编码和封装，不含测试片生成与评分。`peak_rss_mib` 是当前进程累计内存峰值，`torch_cuda_peak_mib` 是当轮 PyTorch 已分配显存峰值，不含 Paddle 或外部 FFmpeg 进程。

将 `input` 与每轮输出对照，`text_mae`、`nontext_mae`、`flash_mae`、`blank_mae` 分别衡量全部字形、其余像素、单帧字形和无字幕帧相对干净底图的平均绝对误差。`temporal_mae` 衡量相邻两帧字形并集内，画面变化与底图变化的偏差。均按 BGR 通道统计，单位为 0–255 像素值，越低越好。数值包含编解码损失，不能直接当作残字率或真实视频质量保证。

## 源码索引

| 关注点 | 主要入口 |
|---|---|
| 统一命令与环境管理 | [cli.py](../backend/cli.py)、[setup_runtime.py](../backend/setup_runtime.py)、[模型管理](../backend/model_store.py) |
| 浏览器和预览 | [工作台](../backend/web/)、[片段抽样](../backend/preview.py) |
| 请求、参数与结果 | [api.py](../api.py) 中的 `RemoverAPIHandler`、`_process_removal`、`_removal_result` |
| 队列、幂等与恢复 | [async_jobs.py](../async_jobs.py) 中的 `AsyncJobs` |
| 取消与计时 | [job_control.py](../backend/job_control.py) 中的 `job_scope`、`check_cancelled` 和 `measure` |
| 流式上传、轮询和续传 | [Python 客户端](../scripts/remove_subtitles.py) |
| CLI 与传统修复 | [backend/main.py](../backend/main.py) 与[配置单例](../backend/config.py) |
| OCR、矩形掩膜与裁剪 | [subtitle_detect.py](../backend/tools/subtitle_detect.py)、[inpaint_tools.py](../backend/tools/inpaint_tools.py)、[sttn_det_inpaint.py](../backend/inpaint/sttn_det_inpaint.py) |
| 字形、分窗与合成 | [glyph_pipeline.py](../backend/inpaint/glyph_pipeline.py) 与 [glyph_masks.py](../backend/tools/glyph_masks.py) |
| 音频封装 | [ffmpeg_cli.py](../backend/tools/ffmpeg_cli.py) 中的 `mux_audio_onto_video` |
| 容器和实例 | [启动自检](../docker/entrypoint-api-gpu.sh)、[代码同步](../docker/runtime_code.sh)、[实例管理](../scripts/vast_ai_manager.py) |

开发和运维约束以 [AGENTS.md](../AGENTS.md) 为准。
