# VSR HTTP API 参考

本文描述当前 API 契约，默认地址为 `http://127.0.0.1:6006`。Glyph 的内部算法见 [Glyph 处理流程](glyph_pipeline.md)。

## 通用约定

- JSON 响应统一包含 `{"ok": true|false, ...}`。
- `api_schema_version` 当前为 `vsr-removal-v1`，由健康、能力、状态、提交和检测响应提供；进度、下载及所有错误响应不保证包含该字段。
- 请求可携带 `X-Request-ID`，响应头原样返回；未提供时由服务端生成。
- 自定义 job ID 必须匹配 `[A-Za-z0-9_-]{1,64}`。同步请求可省略，异步请求必须通过 `X-Job-Id` 提供。
- `sub_area` 为 `[ymin, ymax, xmin, xmax]`，使用原始视频像素坐标，原点在左上角。合法范围为 `0 ≤ ymin < ymax ≤ height`、`0 ≤ xmin < xmax ≤ width`。
- `multipart/form-data` 使用文件字段 `video` 和文本字段 `payload`；`payload` 内容是 JSON。大文件不要用 base64 JSON。
- POST 需要正确的 `Content-Length`。JSON 请求体使用 UTF-8，最大 1 MiB。长度为负、正文不完整或编码错误返回 400。
- JSON 请求可通过 `video_url` 提供 HTTP(S) URL、`file://` URL 或服务端本地路径。远端服务无法读取调用方电脑上的本地路径。

### 端点

| 端点 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | 轻量健康检查，别名 `/api/health` |
| `/api/capabilities` | GET | 能力、功能默认值、已弃用路由使用量和 `job_store_id` |
| `/api/status` | GET | 版本、运行时代码、运行时长、工作目录、磁盘和活跃任务 |
| `/api/remove-subtitle` | POST | 同步擦除 |
| `/api/jobs/remove-subtitle` | POST | 异步上传、持久登记和排队 |
| `/api/jobs/{job_id}` | GET | 异步任务状态与结果 |
| `/api/detect-subtitle-area` | POST | 字幕区域检测 |
| `/api/progress/{job_id}` | GET | 同步任务进度 |
| `/download/{job_id}/{filename}` | GET | 下载产物 |

旧路由 `/api/remove`、`/remove`、`/api/detect`、`/detect-subtitle-area` 暂保留，响应带 `Deprecation: true` 和指向规范路由的 `Link` 头。新客户端不要使用。

`/health` 与 `/api/status` 中的 `runtime_commit_id`、`runtime_source`（`git` 或 `image`）和 `image_commit_id` 可用于核对实际运行代码。

## 异步擦除

`GET /api/capabilities` 的 `features.async_jobs=true` 表示支持异步任务。

### 提交

```bash
BASE=http://127.0.0.1:6006
STORE=$(curl -fsS "$BASE/api/capabilities" | jq -er '.job_store_id')
curl --fail-with-body -sS "$BASE/api/jobs/remove-subtitle" \
  -H "X-Job-Store-Id: $STORE" \
  -H 'X-Job-Id: episode-0001' \
  -F 'payload={"sub_area":[900,1000,100,1800],"options":{"mode":"sttn","mask_strategy":"glyph"}}' \
  -F 'video=@input.mp4;type=video/mp4'
```

异步接口只接受 multipart 上传。服务完整接收视频、校验参数，并持久化输入和状态后返回 HTTP 202。新任务在排队期间即可查询，不需要保持提交连接。

```bash
curl --fail-with-body -sS -H "X-Job-Store-Id: $STORE" "$BASE/api/jobs/episode-0001"
```

状态包括：

| 状态 | 含义 |
|---|---|
| `receiving` | 已预留 ID，正在接收或校验上传 |
| `queued` | 已持久化，等待执行 |
| `running` | 正在处理 |
| `succeeded` | 已成功，顶层 `download_url` 为相对路径，例如 `/download/episode-0001/source_no_sub.mp4` |
| `failed` | 已确定失败，包含错误信息 |
| `unknown` | 状态或执行结果不确定，需要人工核查，不能自动当作未执行 |

异步状态只暴露下载路径和 `fallback_triggered` 等公共字段。下载时使用原任务的服务地址和 store ID。同步接口直接返回绝对下载 URL，Glyph 的 `processing.audit_url` 也在同步响应中提供。

```bash
curl -fsS -H "X-Job-Store-Id: $STORE" "$BASE/api/jobs/episode-0001" -o status.json
# 仅在 succeeded 后执行
URL=$(jq -er 'select(.status == "succeeded") | .download_url' status.json) &&
  curl -fsS -H "X-Job-Store-Id: $STORE" "$BASE$URL" -o episode-0001.mp4
```

### 幂等与工作目录标识

- 同一 ID 重复提交会核验上传字节和请求参数。完全一致返回原任务（HTTP 200）；内容不同返回 HTTP 409 `JOB_INPUT_CONFLICT`。
- 同一 ID 正在接收时，并发重复提交返回 HTTP 409 `JOB_RECEIVING`。
- 提交响应丢失时先查询原 ID；实例不可达、查询 404 或状态 `unknown` 都不能证明原任务从未执行。
- 能力接口的 `job_store_id` 标识当前工作目录。提交、查询和下载可携带 `X-Job-Store-Id`；不匹配返回 HTTP 409 `JOB_STORE_MISMATCH`，避免实例地址复用后误认任务。
- 客户端应同时保存实例地址、job ID 和 store ID。任务状态只保存在该 VSR 工作目录，不保证跨实例恢复。

### 队列与恢复

- `VSR_ASYNC_MAX_PENDING` 默认 `16`，限制接收、排队和运行中的总任务数。容量不足返回 HTTP 429 `QUEUE_FULL`，不会创建新任务。
- payload 可设置 Unix 秒 `queue_deadline_at` 作为最晚启动时间。排队超期变为 `failed` / `QUEUE_EXPIRED`；已运行任务不会因此中断。
- 异步请求体接收总时限由 `VSR_ASYNC_RECEIVE_TIMEOUT_SECONDS` 控制，默认 3600 秒。
- 服务重启后自动恢复 `queued` 任务。
- 重启时原 `receiving` 任务标记为 `failed` / `RECEIVE_INTERRUPTED`；原 `running` 任务标记为 `unknown`，不自动重跑。

### 保留与清理

任务目录默认在离开活跃状态 6 小时后清理，包括输入、输出和 `.async-job.json`。上传、排队、运行、同步处理及下载打开期间受到保护。清理后查询返回 404，原 ID 不再具有幂等记录，再次提交会作为新任务。

磁盘可用空间不超过 10% 时输出 `vsr_disk_low` 日志；通知需在现有日志监控中配置告警。

## 同步擦除

### 请求

同步接口支持两种输入：

```bash
# multipart 本地上传
curl --fail-with-body -sS http://127.0.0.1:6006/api/remove-subtitle \
  -H 'X-Job-Id: sync-0001' \
  -F 'video=@input.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"sttn"}}' \
  -o result.json

# JSON + 服务端可访问的 URL
curl --fail-with-body -sS http://127.0.0.1:6006/api/remove-subtitle \
  -H 'Content-Type: application/json' \
  -H 'X-Job-Id: sync-0002' \
  -d '{"video_url":"https://example.com/input.mp4","options":{"mode":"sttn"}}' \
  -o result.json
```

字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `video_url` | string | JSON 请求的视频来源；multipart 上传时省略 |
| `sub_area` | array/null | 可选字幕选区 |
| `options` | object | 擦除、OCR 和后处理参数 |
| `detect_options` | object | 自动区域检测参数，与 `options` 同级 |
| `progress_job_id` | string | JSON 请求的旧式任务 ID 字段；推荐统一使用 `X-Job-Id` |

同步 POST 会等待上传、排队、推理和封装完成；并发处理共用处理锁。客户端和反向代理超时需覆盖全过程。

### 进度与下载

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/progress/sync-0001
curl --fail --location "$(jq -er '.download_url' result.json)" -o output.mp4
```

进度包含 `found`、`phase`、`percent` 和 `stage`。上传、区域检测或排队早期可能尚未登记进度，`found=false` 不等于失败，最终以 POST 响应为准。

成功响应包含：

```json
{
  "ok": true,
  "job_id": "sync-0001",
  "request_id": "2267e968a79c",
  "api_schema_version": "vsr-removal-v1",
  "filename": "input_no_sub.mp4",
  "download_url": "http://127.0.0.1:6006/download/sync-0001/input_no_sub.mp4",
  "area": [900, 1050, 100, 1820],
  "auto_detected_area": false,
  "options": {"mode": "sttn"},
  "fallback_triggered": false,
  "elapsed_seconds": 123.4
}
```

`options` 实际返回规范化后的完整配置；上例仅为节选。Glyph 还返回 `processing` 和 `processing.audit_url`。

## 擦除 options

以下均为 API 默认值；CLI/模型层默认值可能不同。参数可放在 `options`，已列入白名单的字段也可放在请求顶层，顶层值优先。

### 模式、选区与 OCR

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `mode` | `sttn` | `sttn`、`lama`、`propainter`、`lama_area`、`blur_cover` |
| `mask_strategy` | `rectangle` | `rectangle` 或 `glyph`；Glyph 仅支持 STTN/ProPainter |
| `auto_detect_area` | `true` | 未传 `sub_area` 时先检测；失败/为空回退全帧 OCR |
| `sub_area_margin` | `0`，0–400 | 仅扩张调用方显式传入的区域，并裁到帧内；完全在帧外返回 400 |
| `ocr_preset` | `default` | `default`、`fast`、`turbo`、`fuzzy`、`ultra`、`multiline`、`aggressive`；未知名称回退 `default` |
| `ocr_sample_step` | `0`，0–30 | `0` 自适应，`1` 逐帧；Glyph 仅允许 `0/1/2`，其中 `0` 等同 2 |
| `bbox_min_inside_ratio` | Glyph `0.995`，其他 `1.0` | OCR 框与选区交集面积占检测框面积的下限，范围 0–1 |
| `empty_detection_full_inpaint` | `false` | STTN 空检测时 `false` 返回 422；`true` 整区 STTN_AUTO 重绘 |
| `glyph_ocr_max_side` | `640`，640–1280 | Glyph OCR 最长边；亮背景短字可试 960，模型输入不变 |
| `ocr_bbox_y_pad` | `0` | 已弃用的兼容字段；使用 `subtitle_area_deviation_pixel_y` |

显式 `sub_area` 默认只裁到帧内。检测驱动 STTN 用选区过滤 OCR 框，再对框外扩。跳过检测或空检测整区兜底时，STTN_AUTO 直接以选区为掩膜，不应用 OCR 框外扩。字幕贴边时请显式增加 `sub_area_margin`。

自动区域检测与独立检测接口默认值不同：擦除前检测默认请求 `sample_count=48` 和 `crop_to_band=false`，强制 `multi_group_union=true`、`padding_x` 至少 96。非 HPI 快速路径可将未显式指定的采样数限制为 24，并默认裁带检测。Glyph 自动区域保持上下范围并扩展到全帧宽，显式区域不自动放宽。

擦除阶段的 `options.ocr_preset` 与找区域阶段的 `detect_options.ocr_preset` 分开设置。传统矩形路径的 `default` 沿用模型阈值。选择 `fast` 或 `turbo` 且已有单个选区、`bbox_min_inside_ratio>0` 时，OCR 只看选区上下各留 32 像素的全宽带，框映射回原图后仍按原窗口过滤。上下文不会扩大选区。裁剪可能影响小字和贴边文字，漏检时可切回 `default` 或尝试 `fuzzy`。

传统 OCR 自适应采样步长为 2 帧，达到 30 fps 时为 3 帧，达到 60 fps 时为 4 帧。只将采样帧转换成图像，探测和擦除复用同一次检测结果。采样间隔过大会漏掉短字幕。PaddleOCR 构造参数根据版本映射，无法设置框阈值时按预测结果的 `dt_scores` 过滤。

### 矩形掩膜与模型

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `subtitle_area_deviation_pixel` | `12`，0–180 | 矩形掩膜 X 外扩；不是区域检测 padding |
| `subtitle_area_deviation_pixel_y` | `16`，0–300 | 矩形掩膜 Y 外扩 |
| `sttn_skip_detection` | `false` | 仅 `mode=sttn` 时跳过 OCR，整区 STTN_AUTO 重绘 |
| `sttn_neighbor_stride` | `5`，1–30 | STTN 邻帧步长；ProPainter 不使用 |
| `sttn_reference_length` | `20`，1–60 | 参考帧采样间隔，值越大参考帧越稀疏。Glyph 两模型共用 |
| `sttn_max_load_num` | `120`，2–240 | 传统 STTN 的批次上限至少为步长与参考间隔的乘积。Glyph 不支持显式覆盖 |
| `sttn_input_width` / `sttn_input_height` | `0` | `0` 使用环境变量或 432×240；宽高须分别为 432/240 的倍数，最大 864×480，非法组合回退 432×240 |
| `sttn_band_margin` | `80`，0–400 | STTN 掩膜裁剪带上下文；`0` 使用环境变量 |
| `propainter_max_load_num` | `70`，2–180 | 传统 ProPainter 单次装载帧数；Glyph 固定 80/20 窗口 |
| `lama_super_fast` | `false` | 仅整区 LaMa 路径（`lama_area` 或 `lama_rect` 修边）改用 OpenCV Telea，不加载 LaMa 权重 |

STTN_DET 按掩膜带高度加上下 margin 裁剪，至少覆盖模型输入高度并裁到帧内。区间包含首尾检测帧，长段按上限均分为连续批次。缩小掩膜时保留非零覆盖，合成时核心完全替换，外侧按 sigma=2 羽化。增大输入尺寸会增加显存和计算量，建议先检查 OCR 框再调尺寸。

矩形路径的 `lama` 按字幕带每次最多推理 4 帧，仅写回掩膜内的像素。`propainter` 在小尺寸或边缘不足时补齐模型输入至至少 128×128 且宽高为 8 的倍数，输出裁回原尺寸。Glyph 保持固定的 432×240 模型输入。

Glyph 固定 432×240、80 帧窗口和 20 帧重叠；显式传旧矩形外扩、装载帧数、大模型输入、整区兜底或额外后处理会返回 400，避免看似生效实际被忽略。

### 后处理与模糊

| 参数 | 默认值 | 说明 |
|---|---|---|
| `post_lama_refine` | `false` | STTN 输出上的残字修边；默认 `post_refine_method=telea_text`，不是切换主模型到 LaMa |
| `auto_residual_cleanup` | `false` | 残字扫描和 OpenCV inpaint；`residual_*` 参数控制阈值、轮次和形态学 |
| `post_verify_blur` | `false` | 输出 OCR 复检后模糊仍有文字的框；`post_verify_blur_*` 控制采样和模糊 |
| `blur_kernel` / `blur_passes` | `51` / `2` | `blur_cover` 的高斯核和叠加次数 |
| `blur_pad` / `blur_feather` | `24` / `20` | 模糊框扩边和羽化像素，分别传 `0` 可关闭 |
| `blur_temporal_window` | `3` | 向前、后各取指定数量的有检测结果的帧合并框，`0` 按当前帧各框独立处理 |
| `blur_cover_allow_passthrough` | `false` | 模糊模式空检测时是否原样返回；默认返回 422 |

`multiline` preset 在传统 STTN 路径检测到三行及以上时，可自动启用修边和残字清理；调用方显式 `false` 优先。Glyph 中它只调整 OCR 阈值，不启用这些后处理。

修边从 STTN 输出中提取残字，按帧号顺序写回。文字修边、残字清理和复检模糊在首次实际改动时才启动编码，按需重新读取此前未改动的帧。整段无改动时直接沿用上游文件。发生改动的每个阶段编码一次，音频回灌复制视频流。编码或封装出错会使任务失败。

## 区域检测

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/detect-subtitle-area \
  -H 'Content-Type: application/json' \
  -d '{"video_url":"https://example.com/input.mp4","detect_options":{"sample_count":72}}'
```

常用 `detect_options`：

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `sample_count` | `72`，1–160 | 采样上限；非 HPI 快速路径可能减少实际采样 |
| `padding_x` / `padding_y` | `16` / `16`，0–240 | 检测结果的最终 X/Y padding |
| `raw_area_buffer_y` | `60`，0–120 | 原始区域上下缓冲 |
| `min_center_y_pct` / `max_center_y_pct` | `50` / `82` | 候选文字中心 Y 范围 |
| `preferred_center_y_pct` | `68` | 位置评分先验 |
| `allow_outside_band` | `false` | 是否允许主带外候选 |
| `crop_to_band` | `false` | 是否按字幕带裁剪检测输入 |
| `band_extra_pct` | `10`，0–30 | 裁剪带额外范围 |
| `early_stop_hit_frames` | `0`，0–80 | 达到命中帧数后提前停止；`0` 禁用 |
| `non_hpi_fast` | `true` | 无 HPI 时允许快速区域估计 |
| `multi_group_union` | `false` | 不做带宽过滤，合并得分至少为最高组 60% 的组 |
| `ocr_preset` / `bbox_min_inside_ratio` | `default` / `1.0` | OCR preset 与选区包含比例 |

响应同时提供：

- `sub_area`：`[ymin, ymax, xmin, xmax]`，可直接传给擦除接口。
- `area`：`{"x","y","width","height"}` 对象，不要与擦除响应中的数组 `area` 混淆。
- `raw_sub_area` / `raw_area`：最终 padding 前的区域，已包含 `raw_area_buffer_y`。
- `confidence`、`boxes`、`video_size`、`fps`、`detect_options` 和 `frames_sampled`。

没有检测到区域时仍可能返回 HTTP 200，此时 `area` / `sub_area` 为 `null`、`confidence=0`，调用方必须检查。

## 输出与错误

实际修复的视频按源分辨率和帧率编码为 H.264 CFR。封装时用 `ffprobe` 读取源流起点，复制视频流并加入 faststart，保留第一条音轨全长和相对起点。AAC 直接复制，其他音频转为 AAC 320k，不使用 `-shortest`。转码可能引入 AAC 编码延迟。无音轨时保持无声。VFR 输入应核对时间轴。传统路径对部分容器时长与解码时长不一致的短尾差可冻结末帧补齐，明显不完整的输出会失败。

`blur_cover_allow_passthrough=true` 的空检测回退和 Glyph 无有效字形时均复制源文件，保留原封装和编码。后一种情况在同步响应中标记 `processing.skipped_reason=no_editable_glyphs`；这可能是无字幕，也可能是漏检。

| HTTP | 常见原因 |
|---|---|
| 400 | 参数、坐标、job ID、Glyph 不兼容组合或异步请求格式错误 |
| 404 | 路由、任务或下载文件不存在；任务也可能已过期清理 |
| 409 | job 幂等冲突、正在接收、ID 被占用或 store ID 不匹配 |
| 411 | 缺少所需 Content-Length |
| 413 | 请求体、上传或远程视频超过限制 |
| 422 | STTN/blur_cover 检测为空且未允许兜底 |
| 429 | 异步待处理容量已满 |
| 499 | 上传过程中客户端断开 |
| 500 | 服务或处理失败；响应不回传 traceback |
| 502 | 视频 URL 下载失败 |

调用方必须同时检查 HTTP 状态和 `ok`，不要只依据输出文件是否存在判断任务成功。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `6006` | API 监听地址；容器内必须使用 `0.0.0.0` |
| `VSR_API_WORK_DIR` | 系统临时目录下 `video_subtitle_remover_api` | 任务和异步状态工作目录 |
| `VSR_API_MAX_UPLOAD_MB` / `VSR_API_MAX_DOWNLOAD_MB` | `2048` / `2048` | 上传和远程下载大小上限 |
| `VSR_API_DOWNLOAD_TIMEOUT` | `300` | 远程视频下载超时秒数 |
| `VSR_API_JOB_TTL_SECONDS` | `21600` | 非活跃 job 目录保留时长 |
| `VSR_ASYNC_MAX_PENDING` | `16` | 异步接收、排队和运行总容量 |
| `VSR_ASYNC_RECEIVE_TIMEOUT_SECONDS` | `3600` | 异步请求体接收总时限 |
| `VSR_STTN_BAND_MARGIN` | `40` | STTN 模型层 margin；API 默认显式传 80 |
| `VSR_STTN_INPUT_WIDTH` / `VSR_STTN_INPUT_HEIGHT` | `432` / `240` | STTN 模型输入尺寸 |
| `VSR_REQUIRE_GPU` | Docker 中 `1` | 启动时强制检查 Torch、Paddle 和 ONNX Runtime CUDA |

启动时同步代码的 `APP_GIT_REF`、`APP_GIT_URL`、`APP_CODE_DIR`、`APP_GIT_TOKEN` 见 [Vast.ai 运维手册](vast_ai_gpu_service_runbook_zh.md)。
