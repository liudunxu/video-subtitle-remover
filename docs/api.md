# VSR HTTP API 参考

[快速上手](../README.md) · [系统架构](architecture.md) · **HTTP API** · [Glyph 算法](glyph_pipeline.md) · [GPU 部署](vast_ai_gpu_service_runbook_zh.md)

服务默认监听 `http://127.0.0.1:6006`。先选请求类型，再查[端点](#端点)、[擦除参数](#擦除-options)、[错误码](#输出与错误)或[环境变量](#环境变量)。

| 目的 | 输入 | 成功时如何取结果 |
|---|---|---|
| [同步擦除](#同步擦除) | multipart 或 JSON | 等待 HTTP 200，直接访问 `download_url`。Glyph 还有 `processing.audit_url` |
| [异步擦除](#异步擦除) | multipart 和 `X-Job-Id` | 新任务 HTTP 202。查询到 `succeeded` 后用服务地址拼接 `download_url` |
| [区域检测](#区域检测) | multipart 或 JSON | HTTP 200 返回 `sub_area` 或 `null`，不生成修复视频 |

**`ok=true` 只表示这次 HTTP 请求成功。** 查询失败任务也可以返回 HTTP 200 和 `ok=true`，异步任务必须检查 `status`。服务默认无认证，请限制访问来源与可读目录。

## 通用约定

- JSON 响应统一包含 `{"ok": true|false, ...}`。
- `api_schema_version` 当前为 `vsr-removal-v1`，由健康、能力、状态、提交和检测响应提供。进度、下载及所有错误响应不保证包含该字段。
- 请求可携带 `X-Request-ID`，响应头原样返回。未提供时由服务端生成。
- 自定义 job ID 必须匹配 `[A-Za-z0-9_-]{1,64}`。同步请求可省略，异步请求必须通过 `X-Job-Id` 提供。
- `sub_area` 为 `[ymin, ymax, xmin, xmax]`，使用原始视频像素坐标，原点在左上角。要求 `0 ≤ ymin < ymax`、`0 ≤ xmin < xmax`。建议 `ymax ≤ height`、`xmax ≤ width`。擦除接口探测到帧尺寸后会扩边并裁到帧内。
- `multipart/form-data` 使用文件字段 `video` 和文本字段 `payload`。`payload` 内容是 JSON。文件路径由服务端根据上传内容生成，不能通过请求字段指定内部上传路径。
- POST 需要正确的 `Content-Length`。JSON 请求体使用 UTF-8，最大 1 MiB。长度为负、正文不完整或编码错误返回 400。
- 同步擦除和区域检测的 JSON 请求可通过 `video_url` 提供 HTTP(S) URL、`file://` URL 或服务端本地路径。远端服务无法读取调用方电脑上的本地路径。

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

`/health` 与 `/api/status` 中的 `runtime_commit_id`、`runtime_source`（`git`、`image` 或 `unknown`）和 `image_commit_id` 可用于核对实际运行代码。

## 异步擦除

确认 `GET /api/capabilities` 返回 `features.async_jobs=true`，并保存服务地址、工作目录标识与任务 ID。下图为新任务成功路径。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant A as HTTP 服务
    participant Q as 持久队列
    participant W as 工作线程
    C->>A: 查询能力
    A-->>C: job_store_id
    C->>A: 上传视频与任务 ID
    A->>Q: 保存输入和 queued 状态
    A-->>C: 202 已受理
    Q->>W: 取出任务，等待处理锁
    W->>Q: 写入 running
    loop 任务未结束
        C->>A: 查询原 ID
        A-->>C: status 与进度
    end
    W->>Q: 写入 succeeded 和结果路径
    C->>A: 查询原 ID
    A-->>C: succeeded 与 download_url
    C->>A: 下载结果，携带原目录标识
    A-->>C: 视频文件
```

### 提交

在仓库根目录执行，示例使用 [jq](https://jqlang.org/)。服务完整接收视频、校验参数并持久化后才返回 202。提交断线时，先用原 ID 查询。

```bash
BASE=http://127.0.0.1:6006
JOB=episode-0001
STORE=$(curl -fsS "$BASE/api/capabilities" | jq -er '.job_store_id') &&
curl --fail-with-body -sS "$BASE/api/jobs/remove-subtitle" \
  -H "X-Job-Store-Id: $STORE" \
  -H "X-Job-Id: $JOB" \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"sub_area":[382,469,0,852],"options":{"mode":"sttn","mask_strategy":"glyph"}}'
```

### 查询与下载

在同一终端运行。每次执行查询一次，处于 `receiving`、`queued` 或 `running` 时稍后再查。仅在成功后下载，异步响应不含同步接口的 `processing` 审计摘要。

```bash
curl --fail-with-body -sS -H "X-Job-Store-Id: $STORE" \
  "$BASE/api/jobs/$JOB" -o status.json &&
jq '{status,phase,percent,stage,error,fallback_triggered}' status.json &&
URL=$(jq -er 'select(.status == "succeeded") | .download_url' status.json) &&
curl -fsS -H "X-Job-Store-Id: $STORE" "$BASE$URL" -o "$JOB.mp4"
```

### 幂等与工作目录标识

- 同一 ID 重复提交会核验上传字节和请求参数，文件名及内部上传路径不计入指纹。完全一致返回原任务（HTTP 200），内容不同返回 HTTP 409 `JOB_INPUT_CONFLICT`。
- 同一 ID 正在接收时，并发重复提交返回 HTTP 409 `JOB_RECEIVING`。
- 提交响应丢失时先查询原 ID。实例不可达、查询 404 或状态 `unknown` 都不能证明原任务从未执行。
- 能力接口的 `job_store_id` 标识当前工作目录。提交、查询和下载可携带 `X-Job-Store-Id`。不匹配返回 HTTP 409 `JOB_STORE_MISMATCH`，避免实例地址复用后误认任务。
- 同一 ID 被同步目录占用时返回 `JOB_ID_IN_USE`，无法确认原指纹时可能返回 `JOB_STATE_UNKNOWN`。任务状态仅保存在原工作目录。

### 队列与恢复

| 状态 | 当前含义 | 服务重启后 |
|---|---|---|
| `receiving` | 已预留 ID，正在接收或校验 | `failed`，错误码 `RECEIVE_INTERRUPTED` |
| `queued` | 输入已持久化，等待处理 | 未过期则重新排队，过期则 `failed` |
| `running` | 正在处理 | `unknown`，错误码 `PROCESS_INTERRUPTED`，不重跑 |
| `succeeded` | 可下载，顶层提供相对 `download_url` 和 `fallback_triggered` | 保留结果直至清理 |
| `failed` | 确定失败，检查 `error.code` | 保留错误直至清理 |
| `unknown` | 无法确定是否已执行或已生成结果 | 不自动重跑，先核查输出和日志 |

- 接收、排队和运行合计默认最多 16 个任务。超出 `VSR_ASYNC_MAX_PENDING` 时返回 HTTP 429 `QUEUE_FULL`，不创建新任务。
- `payload.queue_deadline_at` 使用 Unix 秒，限制最晚启动时间。排队超期变为 `failed`，错误码 `QUEUE_EXPIRED`。已运行任务不受影响。
- 异步上传总时限由 `VSR_ASYNC_RECEIVE_TIMEOUT_SECONDS` 控制，默认 3600 秒。超时返回 HTTP 408。
- 状态文件损坏时按 `unknown` 处理，错误码 `JOB_STATE_UNREADABLE`。结果无法确认时可能返回 `RESULT_UNCERTAIN`。请先核实原任务，再决定是否使用新 ID。

### 保留与清理

非活跃任务目录默认保留 6 小时，清理时一并删除输入、输出和 `.async-job.json`。上传、排队、运行、同步处理及已打开的下载受到保护。状态不可读的目录跳过自动清理。清理后查询返回 404，原 ID 的幂等记录随之失效。

磁盘可用空间不超过 10% 时输出 `vsr_disk_low` 日志。可在现有日志监控中配置告警。

## 同步擦除

### 请求

下列两种输入任选其一。使用 JSON 时，路径必须能从服务端访问。

```bash
# multipart 本地上传
curl --fail-with-body -sS http://127.0.0.1:6006/api/remove-subtitle \
  -H 'X-Job-Id: sync-0001' \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"sttn"}}' \
  -o result.json

# JSON + 服务端本地路径，假定服务从仓库根目录启动
curl --fail-with-body -sS http://127.0.0.1:6006/api/remove-subtitle \
  -H 'Content-Type: application/json' \
  -H 'X-Job-Id: sync-0002' \
  -d '{"video_url":"test/test.mp4","options":{"mode":"sttn"}}' \
  -o result.json
```

### 请求字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `video_url` | string | JSON 请求的视频来源。multipart 上传时省略 |
| `sub_area` | array/null | 可选字幕选区 |
| `options` | object | 擦除、OCR 和后处理参数 |
| `detect_options` | object | 自动区域检测参数，与 `options` 同级 |
| `progress_job_id` | string | JSON 请求的旧式任务 ID 字段。推荐统一使用 `X-Job-Id` |

同步 POST 会等待上传、获取处理锁、推理和封装完成。客户端和反向代理超时需覆盖全过程。同步请求没有幂等保证，复用 ID 会重新执行并共享进度记录。建议每次使用新 ID，下载使用当次返回的 URL。

### 进度与下载

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/progress/sync-0001
curl --fail --location "$(jq -er '.download_url' result.json)" -o output.mp4
```

进度示例使用第一种请求的 ID。进度包含 `found`、`phase`、`percent` 和 `stage`。上传、区域检测或排队早期可能尚未登记进度，`found=false` 不等于失败，最终以 POST 响应为准。

下面是一次手动选区请求的响应节选。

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

`options` 实际返回规范化后的完整配置。Glyph 还返回 `processing` 和 `processing.audit_url`。

## 擦除 options

以下均为 API 默认值。CLI/模型层默认值可能不同。参数可放在 `options`，已列入白名单的字段也可放在请求顶层，顶层值优先。

### 模式、选区与 OCR

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `mode` | `sttn` | `sttn`、`lama`、`propainter`、`lama_area`、`blur_cover` |
| `mask_strategy` | `rectangle` | `rectangle` 或 `glyph`。Glyph 仅支持 STTN/ProPainter |
| `auto_detect_area` | `true` | 未传 `sub_area` 时先检测。失败/为空回退全帧 OCR |
| `sub_area_margin` | `0`，0–400 | 仅扩张调用方显式传入的区域，并裁到帧内。完全在帧外返回 400 |
| `ocr_preset` | `default` | `default`、`fast`、`turbo`、`fuzzy`、`ultra`、`multiline`、`aggressive`。未知名称回退 `default` |
| `ocr_sample_step` | `0`，0–30 | `0` 自适应，`1` 逐帧。Glyph 仅允许 `0/1/2`，其中 `0` 等同 2 |
| `bbox_min_inside_ratio` | Glyph `0.995`，其他 `1.0` | OCR 框与选区交集面积占检测框面积的下限，范围 0–1 |
| `empty_detection_full_inpaint` | `false` | STTN 矩形路径空检测时，`false` 返回 422，`true` 启用整区重绘 |
| `glyph_ocr_max_side` | `640`，640–1280 | Glyph OCR 最长边。亮背景短字可试 960，模型输入不变 |
| `ocr_bbox_y_pad` | `0` | 已弃用的兼容字段，请使用 `subtitle_area_deviation_pixel_y` |

[选区与掩膜决策图](architecture.md#从选区到掩膜)展示了自动定位与擦除 OCR 的区别。显式 `sub_area` 默认只裁到帧内。检测驱动 STTN 用选区过滤 OCR 框，再对框外扩。跳过检测或空检测整区兜底时，STTN_AUTO 直接以选区为掩膜，不应用 OCR 框外扩。字幕贴边时请显式增加 `sub_area_margin`。

擦除前的自动定位会调整[独立检测参数](#检测参数-detect_options)，默认请求 `sample_count=48` 和 `crop_to_band=false`，强制 `multi_group_union=true`、`padding_x` 至少 96。非 HPI 快速路径可将未显式指定的采样数限制为 24，并默认裁带检测。Glyph 自动区域保持上下范围并扩展到全帧宽，显式区域不自动放宽。

擦除前的自动定位会尽量覆盖片头、中段和片尾。总帧数已知、早停阈值至少为 2 且小于可用采样点数时，先在原有采样点里均匀选取与阈值相同数量的帧。命中不足时按时间顺序检查剩余采样点，达到阈值即停。此调整不增加采样上限。显式设 `early_stop_hit_frames=0` 可关闭早停。独立检测仍按时间顺序采样。

擦除阶段的 `options.ocr_preset` 与找区域阶段的 `detect_options.ocr_preset` 分开设置。传统矩形路径的 `default` 沿用模型阈值。选择 `fast` 或 `turbo` 且已有单个选区、`bbox_min_inside_ratio>0` 时，OCR 只看选区上下各留 32 像素的全宽带，框映射回原图后仍按原窗口过滤。上下文不会扩大选区。裁剪可能影响小字和贴边文字，漏检时可切回 `default` 或尝试 `fuzzy`。

传统 OCR 自适应采样步长为 2 帧，达到 30 fps 时为 3 帧，达到 60 fps 时为 4 帧。只将采样帧转换成图像，探测和擦除复用同一次检测结果。采样间隔过大会漏掉短字幕。PaddleOCR 构造参数根据版本映射，无法设置框阈值时按预测结果的 `dt_scores` 过滤。

传统 OCR 额外检查容器标记的末帧。相邻帧中框数一致、对应框重叠、相对段首的偏移在容差内，且合并不改变长宽筛选结果时，逐框取覆盖该段检测范围的外接矩形。帧号断开时重新开始。若容器帧数不准，短促的片尾字幕建议用 `ocr_sample_step=1`。

### 矩形掩膜与模型

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `subtitle_area_deviation_pixel` | `12`，0–180 | 矩形掩膜的水平外扩像素数，独立于区域检测 padding |
| `subtitle_area_deviation_pixel_y` | `16`，0–300 | 矩形掩膜 Y 外扩 |
| `sttn_skip_detection` | `false` | 仅 `mode=sttn` 时跳过 OCR，整区 STTN_AUTO 重绘 |
| `sttn_neighbor_stride` | `5`，1–30 | STTN 邻帧步长。ProPainter 不使用 |
| `sttn_reference_length` | `20`，1–60 | 参考帧采样间隔，值越大参考帧越稀疏。Glyph 两模型共用 |
| `sttn_max_load_num` | `120`，2–240 | 传统 STTN 的批次上限至少为步长与参考间隔的乘积。Glyph 不支持显式覆盖 |
| `sttn_input_width` / `sttn_input_height` | `0` | `0` 使用环境变量或 432×240。宽高须分别为 432/240 的倍数，最大 864×480，非法组合回退 432×240 |
| `sttn_band_margin` | `80`，0–400 | STTN 掩膜裁剪带上下文。`0` 使用环境变量 |
| `propainter_max_load_num` | `70`，2–180 | 传统 ProPainter 单次装载帧数。Glyph 固定 80/20 窗口 |
| `lama_super_fast` | `false` | 仅整区 LaMa 路径（`lama_area` 或 `lama_rect` 修边）改用 OpenCV Telea，不加载 LaMa 权重 |

STTN_DET 按掩膜带高度加上下 margin 裁剪，至少覆盖模型输入高度并裁到帧内。区间包含首尾检测帧，长段按上限均分为连续批次。缩小掩膜时保留非零覆盖，合成时核心完全替换，外侧按 sigma=2 羽化。增大输入尺寸会增加显存和计算量，建议先检查 OCR 框再调尺寸。

若多个全宽裁剪带包含完全相同的掩膜像素，仅推理一次。矩形路径的 `lama` 按字幕带每次最多装入和推理 4 帧，仅写回掩膜内的像素。`propainter` 在小尺寸或边缘不足时补齐模型输入至至少 128×128 且宽高为 8 的倍数，输出裁回原尺寸。Glyph 保持固定的 432×240 模型输入。

Glyph 固定 432×240、80 帧窗口和 20 帧重叠。显式传旧矩形外扩、装载帧数、大模型输入、整区兜底或额外后处理会返回 400，避免看似生效实际被忽略。

### 后处理与模糊

| 参数 | 默认值 | 说明 |
|---|---|---|
| `post_lama_refine` | `false` | 对 STTN 输出做残字修边，默认 `post_refine_method=telea_text`，主模型保持 STTN |
| `auto_residual_cleanup` | `false` | 残字扫描和 OpenCV inpaint。`residual_*` 参数控制阈值、轮次和形态学 |
| `post_verify_blur` | `false` | 输出 OCR 复检后模糊仍有文字的框。`post_verify_blur_*` 控制采样和模糊 |
| `blur_kernel` / `blur_passes` | `51` / `2` | `blur_cover` 的高斯核和叠加次数 |
| `blur_pad` / `blur_feather` | `24` / `20` | 模糊框扩边和羽化像素，分别传 `0` 可关闭 |
| `blur_temporal_window` | `3` | 向前、后各取指定数量的有检测结果的帧合并框，`0` 按当前帧各框独立处理 |
| `blur_cover_allow_passthrough` | `false` | 模糊模式空检测时是否原样返回。默认返回 422 |

`multiline` preset 在传统 STTN 路径检测到三行及以上时，可自动启用修边和残字清理。调用方显式 `false` 优先。Glyph 中它只调整 OCR 阈值，不启用这些后处理。

修边从 STTN 输出中提取残字，按帧号顺序写回。文字修边、残字清理和复检模糊在首次实际改动时才启动编码，按需重新读取此前未改动的帧。整段无改动时直接沿用上游文件。发生改动的每个阶段编码一次，音频回灌复制视频流。编码或封装出错会使任务失败。

`post_refine_edge_threshold=0`、`post_refine_diff_threshold=0` 和 `post_refine_feather=0` 分别关闭边缘检测、差异过滤和修边羽化。`residual_dark_nbhd_radius=0` 关闭二维邻域，纵向检查仍由 `residual_dark_vertical_strip_px` 控制。

复检模糊默认从首帧起每 5 帧采样一次，额外检查容器标记的末帧。容器帧数不准时，可设 `post_verify_blur_sample_every=1` 逐帧复检。命中帧向前后各扩展 `post_verify_blur_boundary` 帧（默认 3），范围包含两端。第二遍复用成功的 OCR 结果，包括空检测。

复检时，采样帧或邻帧的 OCR 发生异常会在该帧重试一次。重试仍失败或全片未解码出任何帧时，任务失败，同步请求返回 500。若所有采样均正常且未检测到文字，直接沿用上游视频。

`post_verify_blur_max_ratio` 为候选帧占实际解码帧数的百分比上限（默认 85）。占比等于上限时仍执行模糊，超过上限则跳过。设为 0 时跳过复检，`post_verify_blur_force=true` 时忽略上限。

## 区域检测

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/detect-subtitle-area \
  -H 'Content-Type: application/json' \
  -d '{"video_url":"test/test.mp4","detect_options":{"sample_count":72}}'
```

### 检测参数 detect_options

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `sample_count` | `72`，1–160 | 采样上限。非 HPI 快速路径可能减少实际采样 |
| `padding_x` / `padding_y` | `16` / `16`，0–240 | 检测结果的最终 X/Y padding |
| `raw_area_buffer_y` | `60`，0–120 | 原始区域上下缓冲 |
| `min_center_y_pct` / `max_center_y_pct` | `50` / `82` | 候选文字中心 Y 范围 |
| `preferred_center_y_pct` | `68` | 位置评分先验 |
| `allow_outside_band` | `false` | 是否允许主带外候选 |
| `crop_to_band` | `false` | 是否按字幕带裁剪检测输入 |
| `band_extra_pct` | `10`，0–30 | 裁剪带额外范围 |
| `early_stop_hit_frames` | `0`，0–80 | 达到命中帧数后提前停止。`0` 禁用 |
| `non_hpi_fast` | `true` | 无 HPI 时允许快速区域估计 |
| `multi_group_union` | `false` | 不做带宽过滤，合并得分至少为最高组 60% 的组 |
| `ocr_preset` / `bbox_min_inside_ratio` | `default` / `1.0` | OCR preset 与选区包含比例 |

### 无 HPI 时的实际配置

上表列出请求默认值。Paddle 高性能推理插件（HPI）不可用且 `non_hpi_fast=true` 时，区域检测会调整以下参数。用响应中的 `detect_options` 核对最终值。

- `ocr_preset=default` 会改用 `fast`。未指定 `sample_count` 时最多采样 24 帧，未指定 `early_stop_hit_frames` 时命中 8 帧即可提前结束。
- 未指定 `crop_to_band` 时启用裁带并设 `band_extra_pct=6`。`max_center_y_pct≤82` 时调整至 90。
- 要关闭这些自动调整，在 `detect_options` 中设置 `non_hpi_fast=false`。这只影响区域检测，擦除时的 OCR 仍由 `options` 控制。

### 检测结果

| 字段 | 含义 |
|---|---|
| `sub_area` | `[ymin, ymax, xmin, xmax]`，可直接传给擦除接口 |
| `area` | 包含 `x`、`y`、`width`、`height` 的对象。擦除响应中的同名字段为数组 |
| `raw_sub_area` / `raw_area` | 最终 padding 前的区域，已包含 `raw_area_buffer_y` |
| `confidence` / `boxes` | 检测置信度与文字框信息 |
| `video_size` / `fps` | 源视频尺寸与帧率 |
| `detect_options` / `frames_sampled` | 实际检测参数与采样帧 |

没有检测到区域时仍可能返回 HTTP 200，此时 `area` / `sub_area` 为 `null`、`confidence=0`，调用方必须检查。

## 输出与错误

实际修复的视频按源分辨率和帧率编码为 H.264 CFR。封装时用 `ffprobe` 读取源流起点，复制视频流并加入 faststart，保留第一条音轨全长和相对起点。AAC 直接复制，其他音频转为 AAC 320k，不使用 `-shortest`。转码可能引入 AAC 编码延迟。无音轨时保持无声。VFR 输入应核对时间轴。传统路径对部分容器时长与解码时长不一致的短尾差可冻结末帧补齐，明显不完整的输出会失败。

`blur_cover_allow_passthrough=true` 的空检测回退和 Glyph 无有效字形时均复制源文件，保留原封装和编码。后一种情况在同步响应中标记 `processing.skipped_reason=no_editable_glyphs`。这可能是无字幕，也可能是漏检。

| HTTP | 常见原因 |
|---|---|
| 400 | 参数、坐标、job ID、Glyph 不兼容组合或异步请求格式错误 |
| 404 | 路由、任务或下载文件不存在。任务也可能已过期清理 |
| 408 | 异步上传超过接收总时限 |
| 409 | job 幂等冲突、正在接收、ID 被占用或 store ID 不匹配 |
| 411 | 缺少所需 Content-Length |
| 413 | 请求体、上传或远程视频超过限制 |
| 422 | STTN/blur_cover 检测为空且未允许兜底 |
| 429 | 异步待处理容量已满 |
| 499 | 上传过程中客户端断开 |
| 500 | 服务或处理失败。同步擦除与检测返回通用错误、`error_type` 和 `job_id`，不回传异常详情或 traceback |
| 502 | 视频 URL 下载失败 |

错误码表描述 HTTP 请求本身。异步任务受理后遇到模型或封装错误，请查看[任务状态](#队列与恢复)中的 `error`。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `6006` | API 监听地址。容器内必须使用 `0.0.0.0` |
| `VSR_API_WORK_DIR` | 系统临时目录下 `video_subtitle_remover_api` | 任务和异步状态工作目录 |
| `VSR_API_MAX_UPLOAD_MB` / `VSR_API_MAX_DOWNLOAD_MB` | `2048` / `2048` | 上传和远程下载大小上限 |
| `VSR_API_DOWNLOAD_TIMEOUT` | `300` | 远程视频下载超时秒数 |
| `VSR_API_JOB_TTL_SECONDS` | `21600` | 非活跃 job 目录保留时长 |
| `VSR_ASYNC_MAX_PENDING` | `16` | 异步接收、排队和运行总容量 |
| `VSR_ASYNC_RECEIVE_TIMEOUT_SECONDS` | `3600` | 异步请求体接收总时限 |
| `VSR_STTN_BAND_MARGIN` | `40` | STTN 模型层 margin。API 默认显式传 80 |
| `VSR_STTN_INPUT_WIDTH` / `VSR_STTN_INPUT_HEIGHT` | `432` / `240` | STTN 模型输入尺寸 |
| `VSR_REQUIRE_GPU` | Docker 中 `1` | 启动时强制检查 Torch、Paddle 和 ONNX Runtime CUDA |

启动时同步代码的 `APP_GIT_REF`、`APP_GIT_URL`、`APP_CODE_DIR`、`APP_GIT_TOKEN` 见 [Vast.ai 运维手册](vast_ai_gpu_service_runbook_zh.md)。
