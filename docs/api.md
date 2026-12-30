# VSR HTTP API 参考

[快速上手](../README.md) · [系统架构](architecture.md) · **HTTP API** · [Glyph 算法](glyph_pipeline.md) · [GPU 部署](vast_ai_gpu_service_runbook_zh.md)

服务默认监听 `http://127.0.0.1:6006`。可以将 [OpenAPI 3.1 文件](openapi.yaml) 导入 Apifox、Postman 或 Swagger Editor，修改服务地址后调试。文件覆盖 10 个规范端点和常用参数，完整说明见[擦除参数](#擦除-options)、[错误码](#输出与错误)和[环境变量](#环境变量)。

| 目的 | 输入 | 成功时如何取结果 |
|---|---|---|
| [同步擦除](#同步擦除) | multipart 或 JSON | 等待 HTTP 200，直接访问 `download_url`。Glyph 还有 `processing.audit_url` |
| [异步擦除](#异步擦除) | multipart 和 `X-Job-Id` | 按 `Location` 轮询至 `done=true`，仅 `succeeded` 可下载。见 [Python 示例](#python-异步调用) |
| [区域检测](#区域检测) | multipart 或 JSON | HTTP 200 返回 `sub_area` 或 `null`，不生成修复视频 |

**`ok=true` 只表示这次 HTTP 请求成功。** 查询失败任务也可以返回 HTTP 200 和 `ok=true`，异步任务必须检查 `status`。本页 curl 示例默认使用未启用认证的本机服务。对外部署请先阅读[鉴权与视频来源](#鉴权与视频来源)。

## 第一次调用

按 [README](../README.md#http-api) 启动服务，在仓库根目录另开终端。以下命令用 [jq](https://jqlang.org/) 从响应读取成片地址，默认自动定位字幕并用 STTN 擦除。可将 `test/test.mp4` 换成自己的短片。

```bash
BASE=http://127.0.0.1:6006
curl --fail-with-body -sS "$BASE/api/remove-subtitle" -F 'video=@test/test.mp4' -o result.json &&
curl -fsS "$(jq -er '.download_url' result.json)" -o cleaned.mp4
```

若服务返回错误，查看 `result.json` 中的 `error_code`、`error` 和 `request_id`。处理大文件或预计会超过代理超时时间时，使用[异步擦除](#异步擦除)。

### 默认行为

**只传需要覆盖的参数。** 同步擦除只需上传视频。异步还需要 `X-Job-Id`，便于断线后查询。CPU、GPU 和批量大小由服务端根据硬件选择，调用方无需指定设备。

| 场景 | 留空时的行为 | 何时覆盖 |
|---|---|---|
| 定位字幕 | 自动找字幕带，找不到时全帧 OCR | 已知字幕带时传 `sub_area`，默认不扩大手动选区 |
| 修复 | STTN 按 OCR 框修复，水平外扩 12、垂直外扩 16 像素，裁剪带上下文 80 像素 | 白字深描边且希望少改背景时只传 `{"options":{"mask_strategy":"glyph"}}` |
| OCR | 矩形路径 `ocr_sample_step=0` 按帧率采样 | 高频换字时设为 `1`，增加检测开销 |
| 空检测 | 默认 STTN 擦除阶段返回 422，避免意外重绘整区 | 确认选区且允许整区修复后才开启兜底 |
| 后处理 | 默认关闭修边、残字清理和复检模糊 | 发现残留再按需开启 |

用 `curl -fsS "$BASE/api/capabilities" | jq .defaults` 查询当前服务。每个字段都可省略。

- `removal` 是默认矩形擦除的常用设置。切换 Glyph 时不要带入矩形外扩参数。
- `detection` 是独立区域检测的请求默认值。显式传入采样数等参数会影响自动调整，实际生效值见检测响应的 `detect_options`。
- `poll_interval_seconds` 是建议轮询间隔，优先按每次响应的 `Retry-After` 等待。

## 预设与预览

同步和异步擦除共用以下两个可选顶层字段。用 `GET /api/capabilities` 查看 `presets` 的实际参数和 `features.preview`。请求里的 `options` 可以覆盖预设，兼容的同名顶层选项优先级最高。

| `preset` | 预设覆盖的选项 | 适用情况 |
|---|---|---|
| `balanced`（默认） | 无 | 常规字幕，使用原有默认值 |
| `fast` | `ocr_preset=fast` | 清晰字幕，缩小检测输入。小字可能漏检，OCR 权重仍由服务端选择 |
| `fine` | `mask_strategy=glyph`、`ocr_sample_step=1` | 白字深描边，逐帧检测。沿用 [Glyph 限制](glyph_pipeline.md)，增加计算量 |

`preview` 只接受 JSON 布尔值，默认 `false`。下面的同步示例同时保存处理前后的静音片段。

```bash
BASE=http://127.0.0.1:6006
curl --fail-with-body -sS "$BASE/api/remove-subtitle" -F 'video=@input.mp4' \
  -F 'payload={"preset":"balanced","preview":true}' -o preview.json &&
curl -fsS "$(jq -er '.preview.source_url' preview.json)" -o before.mp4 &&
curl -fsS "$(jq -er '.download_url' preview.json)" -o after.mp4
```

预览仍需完整上传。服务将长片分成前、中、后三段，在选区或默认下半幅内优先挑选有亮色边缘的画面，各取约 1 秒。3 秒以内的视频取整段。FFmpeg 生成单独的静音对照片，再按所选模式擦除。成功响应中的 `preview.segments` 按播放顺序列出各段在原视频中的 `start` 和 `duration`，单位为秒，实际边界按帧对齐。异步结果中的两个视频地址均为相对路径。预览和成片共用鉴权、保留时间及下载规则。

抽样可能漏掉字幕，片段拼接也会改变时序上下文。处理全片时请重新提交原视频，省略 `preview`，异步请求使用新的任务 ID。全片沿用[音视频输出规则](#输出与错误)。

## 鉴权与视频来源

服务端启动前可设置 `VSR_API_KEY`。启用后，健康检查和[工作台](web.md)的静态资源仍然公开。API 客户端在查询、提交、取消和下载时都应传 `Authorization: Bearer <密钥>`，凭据缺失或无效时返回 HTTP 401。该密钥由整个服务共享，持有者可以操作其他任务。对外部署请使用 HTTPS 并限制来源。

工作台使用内部路由 `POST /ui/jobs/{job_id}/authorize` 为浏览器播放器申请下载权限。请求体为空，必须携带原 `X-Job-Store-Id`，启用鉴权时还必须传 Bearer 密钥。仅已成功的异步任务可用。启用鉴权的服务签发限该任务下载路径、最长一小时的 HttpOnly、SameSite=Strict Cookie。经 HTTPS 代理时应传入 `X-Forwarded-Proto: https` 以设置 Secure。Cookie 只能访问该次任务已发布的文件，不能用于其他 API。程序接入直接使用 Bearer 即可。

| 服务端设置 | multipart 上传 | 服务端路径或 `file://` | HTTP(S) 视频 URL |
|---|---|---|---|
| 均未设置 | 允许 | 服务进程可读的文件 | 允许 |
| 只设置 `VSR_API_KEY` | 允许 | 禁止 | 禁止 |
| 设置 `VSR_API_INPUT_ROOT`，可同时设置密钥 | 允许 | 只允许指定目录内的文件，解析软链接后校验 | 禁止 |

输入目录建议使用专用绝对路径，避免包含工作目录和密钥文件。单独设置目录不会开启鉴权。可以用能力接口的 `features.local_video_paths` 和 `features.remote_video_urls` 判断哪些来源可用。异步提交始终只接受上传。

客户端从环境读取密钥。使用 curl 时，对可信服务的每次请求添加认证头，例如下方的能力查询。请勿把密钥写进 URL、请求体或日志。

```bash
curl -fsS -H "Authorization: Bearer $VSR_API_KEY" "$BASE/api/capabilities"
```

## 通用约定

- API JSON 响应包含 `ok` 和 `request_id`。HTTP 错误另有稳定的 `error_code` 和供人阅读的 `error` 字符串。下载返回文件原文，包括审计 JSON。
- `api_schema_version` 当前为 `vsr-removal-v1`，由健康、能力、状态、提交和检测响应提供。进度、下载及所有错误响应不保证包含该字段。
- `X-Request-ID` 标识一次 HTTP 调用，响应头原样返回，省略时由服务端生成。一个任务的多次请求可以有不同的请求 ID。响应带 `Cache-Control: no-store`。
- 自定义 job ID 必须匹配 `[A-Za-z0-9_-]{1,64}`。同步请求可省略，异步请求必须通过 `X-Job-Id` 提供。
- `sub_area` 为 `[ymin, ymax, xmin, xmax]`，使用原始视频像素坐标，原点在左上角。要求 `0 ≤ ymin < ymax`、`0 ≤ xmin < xmax`。建议 `ymax ≤ height`、`xmax ≤ width`。擦除接口探测到帧尺寸后会扩边并裁到帧内。
- `multipart/form-data` 使用文件字段 `video` 和可选文本字段 `payload`。在调试工具中将 `video` 设为 File，`payload` 设为 Text 并填入 JSON 对象文本，例如 `{"options":{"mode":"sttn"}}`。让客户端生成含 boundary 的 Content-Type。内部上传路径由服务端生成。
- `options` 和 `detect_options` 传 JSON 对象，避免二次序列化。错误的对象类型、非法坐标和无法解析的数值返回 400。自动定位的参数错误在处理前拒绝，实际检测失败或无结果时仍回退全帧 OCR。
- 提交视频或参数时需要正确的 `Content-Length`。JSON 请求体使用 UTF-8，最大 1 MiB。multipart 只接受一个视频，所有文本字段合计最多 1 MiB。长度为负、正文不完整或编码错误返回 400。
- 在[视频来源限制](#鉴权与视频来源)允许时，同步擦除和区域检测的 JSON 请求可通过 `video_url` 提供 HTTP(S) URL、`file://` URL 或服务端本地路径。远端服务无法读取调用方电脑上的本地路径。

### 端点

| 端点 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | 轻量健康检查，别名 `/api/health` |
| `/api/capabilities` | GET | 能力、功能默认值、已弃用路由使用量和 `job_store_id` |
| `/api/status` | GET | 版本、运行时代码、运行时长、工作目录、磁盘和活跃任务 |
| `/api/remove-subtitle` | POST | 同步擦除 |
| `/api/jobs/remove-subtitle` | POST | 异步上传、持久登记和排队 |
| `/api/jobs/{job_id}` | GET | 异步任务状态与结果 |
| `/api/jobs/{job_id}/cancel` | POST | [取消异步任务](#取消异步任务)，必须带原工作目录标识 |
| `/api/detect-subtitle-area` | POST | 字幕区域检测 |
| `/api/progress/{job_id}` | GET | 同步任务进度 |
| `/download/{job_id}/{filename}` | GET | 下载产物 |

旧路由 `/api/remove`、`/remove`、`/api/detect`、`/detect-subtitle-area` 暂保留，响应带 `Deprecation: true` 和指向规范路由的 `Link` 头。新客户端不要使用。

`/health` 与 `/api/status` 中的 `runtime_commit_id`、`runtime_source`（`git`、`image` 或 `unknown`）和 `image_commit_id` 可用于核对实际运行代码。

接口沿用 `vsr-removal-v1` 的字段和路由。轮询响应头参考 [Azure 异步请求模式](https://learn.microsoft.com/en-us/azure/architecture/patterns/async-request-reply)，完成标志与任务错误参考 [Google AIP-151](https://google.aip.dev/151)，错误码与请求标识参考 [AWS SDK 错误处理](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/error-handling.html)。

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

服务完整接收视频、校验参数并持久化后才返回 202。提交前保存 `BASE`、`STORE` 和 `JOB`，断线时先查询原 ID。下例选区适用于仓库样片，处理其他视频可删掉 `sub_area` 自动定位。

```bash
BASE=http://127.0.0.1:6006
JOB=$(python -c 'import uuid; print(uuid.uuid4().hex)')
STORE=$(curl -fsS "$BASE/api/capabilities" | jq -er 'select(.features.async_jobs) | .job_store_id') &&
echo "BASE=$BASE STORE=$STORE JOB=$JOB" &&
curl --fail-with-body -sS -i "$BASE/api/jobs/remove-subtitle" \
  -H "X-Job-Store-Id: $STORE" \
  -H "X-Job-Id: $JOB" \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"sub_area":[382,469,0,852],"options":{"mode":"sttn","mask_strategy":"glyph"}}'
```

首次提交响应示例（节选）。同一输入重复提交时 HTTP 200 也带 `Location`，直接读取返回的当前状态。

```http
HTTP/1.0 202 Accepted
Location: /api/jobs/episode-0001
Retry-After: 2
X-Request-ID: 2267e968a79c
Content-Type: application/json; charset=utf-8

{
  "ok": true,
  "request_id": "2267e968a79c",
  "api_schema_version": "vsr-removal-v1",
  "job_id": "episode-0001",
  "job_store_id": "1eb39abe77f7416789bf0e465ed5c643",
  "status_url": "/api/jobs/episode-0001",
  "status": "queued",
  "done": false,
  "percent": 0
}
```

### 查询与下载

在同一终端运行下面的命令，每次查询一次。提交响应的 `Location` 和正文 `status_url` 都是 `/api/jobs/{job_id}`。查询和下载均使用原服务地址，携带原 `X-Job-Store-Id`。

- `done=false` 时，按响应头 `Retry-After` 指定的秒数等待后再查询，目前为 2 秒。`percent` 仅供展示。
- `done=true` 时停止轮询。只有 `status=succeeded` 才下载。遇到 `failed` 或 `unknown`，按[恢复表](#队列与恢复)处理。
- Glyph 成功后检查 `processing.skipped_reason`。若值为 `no_editable_glyphs`，下载的是原片副本。使用相同的下载方式读取 `processing.audit_url`。旧任务可能没有 `processing`。

```bash
curl --fail-with-body -sS -H "X-Job-Store-Id: $STORE" \
  "$BASE/api/jobs/$JOB" -o status.json &&
jq '{status,done,phase,percent,stage,error,fallback_triggered,processing,timings_seconds,expires_at}' status.json &&
URL=$(jq -er 'select(.status == "succeeded") | .download_url' status.json) &&
curl -fsS -H "X-Job-Store-Id: $STORE" "$BASE$URL" -o "$JOB.mp4"
```

### Python 异步调用

从仓库根目录运行 [Python 标准库客户端](../scripts/remove_subtitles.py)，无需安装模型或第三方 Python 包。脚本先查询能力，再分块上传视频、按 `Retry-After` 轮询和下载。需要认证时请在客户端环境中设置 `VSR_API_KEY`。

```bash
BASE=http://127.0.0.1:6006
python3 scripts/remove_subtitles.py --base-url "$BASE" \
  --input test/test.mp4 --output cleaned.mp4
```

默认使用服务端参数。要改用 Glyph，在上传命令后追加 `--payload '{"options":{"mask_strategy":"glyph"}}'`。可以用 `--timeout 7200` 将轮询上限从 1 小时改为 2 小时。轮询超时不会取消服务端任务。

脚本上传前打印 `--job-id` 和 `--store-id`。断线后将下面的 `JOB`、`STORE` 换成原来的值，沿用同一服务地址和输出路径。恢复命令只查询和下载，不再次上传。

```bash
python3 scripts/remove_subtitles.py --base-url "$BASE" \
  --job-id "$JOB" --store-id "$STORE" --output cleaned.mp4
```

保留下载中断时的 `cleaned.mp4.part` 和 `cleaned.mp4.part.json`。**完整下载后会替换同名输出**，不同任务请使用不同输出路径。上传中断无法续传，请先查原 ID，按[恢复规则](#队列与恢复)处理。脚本遇到 429、507 或任务失败会退出并显示错误码。

### 取消异步任务

当 `features.job_cancellation=true` 时，向下列端点发送空请求体，必须提供原 `X-Job-Store-Id`。同步请求不支持取消。

```bash
curl --fail-with-body -sS -X POST -H "X-Job-Store-Id: $STORE" \
  "$BASE/api/jobs/$JOB/cancel"
```

| 当前状态 | HTTP | 返回结果 |
|---|---|---|
| 排队中或已取消 | 200 | `done=true`、`status=failed`、`error.code=JOB_CANCELLED` |
| 运行中 | 202 | `cancel_requested=true`。按 `Retry-After` 继续查询，直至 `done=true` |
| 接收中、已成功、其他失败或结果未知 | 409 | `JOB_NOT_CANCELLABLE`，查询原任务 |
| 任务不存在或已清理 | 404 | `JOB_NOT_FOUND` |

运行中的模型调用可能需要一段时间才能结束。服务在安全位置停止并释放资源，最终结果以查询为准。取消不会发布半成品，也不会删除幂等记录。相同输入重提原 ID 仍返回原任务，需要重新处理时请使用新 ID。

### 断点续传

当 `features.range_downloads=true` 时，同步和异步产物均支持单段字节范围。首次下载保存带引号的 `ETag` 和文件总长度。若本地已有前 1024 字节，续传时发送 `Range: bytes=1024-` 和 `If-Range: <原 ETag>`，异步任务仍携带原目录标识。

- 收到 206 时，核对 `ETag`、`Content-Range` 起点、总长度和实际字节数后再拼接。
- 收到 200 时，用完整文件替换之前的部分内容。文件版本改变、弱校验值或不支持的范围单位均会返回完整文件。
- 无效、越界或多段字节范围返回 416 和 `Content-Range: bytes */文件长度`。请检查本地文件及任务版本。

异步目录仅开放已成功发布的视频和可选的审计文件。启用密钥或输入目录限制后，同步下载也只开放已标记发布的产物。切换配置前请先下载旧的同步结果，旧目录可能缺少发布标记。

### 幂等与工作目录标识

- 服务端在上传落盘时同步计算视频摘要。同一 ID 重复提交会核验上传字节和请求参数，文件名及内部上传路径不计入指纹。完全一致返回原任务（HTTP 200），内容不同返回 HTTP 409 `JOB_INPUT_CONFLICT`。
- 同一 ID 正在接收时，并发重复提交返回 HTTP 409 `JOB_RECEIVING`。
- 提交响应丢失时先查询原 ID。实例不可达、查询 404 或状态 `unknown` 都不能证明原任务从未执行。
- 上传或校验失败可能已占用 ID。查询确认 `failed` 且 `error.code=RECEIVE_INTERRUPTED` 后，修正请求并使用新 ID。再次提交原 ID 可能得到 `409 JOB_STATE_UNKNOWN`。
- 能力接口的 `job_store_id` 标识当前工作目录。提交、查询和下载可携带 `X-Job-Store-Id`。不匹配返回 HTTP 409 `JOB_STORE_MISMATCH`，避免实例地址复用后误认任务。
- 同一 ID 被同步目录占用时返回 `JOB_ID_IN_USE`，无法确认原指纹时可能返回 `JOB_STATE_UNKNOWN`。任务状态仅保存在原工作目录。

### 队列与恢复

| 状态 | 当前含义 | 服务重启后 |
|---|---|---|
| `receiving` | 已预留 ID，正在接收或校验 | `failed`，错误码 `RECEIVE_INTERRUPTED` |
| `queued` | 输入已持久化，等待处理 | 未过期则重新排队，过期则 `failed` |
| `running` | 正在处理 | `unknown`，错误码 `PROCESS_INTERRUPTED`，不重跑 |
| `succeeded` | 可下载，顶层提供相对 `download_url` 和 `fallback_triggered`，Glyph 另有 `processing` | 保留结果直至清理 |
| `failed` | 确定失败，检查 `error.code` | 保留错误直至清理 |
| `unknown` | 无法确定是否已执行或已生成结果 | 不自动重跑，先核查输出和日志 |

- 接收、排队和运行合计默认最多 16 个任务。超出 `VSR_ASYNC_MAX_PENDING` 时返回 HTTP 429 `QUEUE_FULL`，不创建新任务。至少等待 `Retry-After` 秒，再用相同 ID 和内容重试，连续遇到 429 时增加间隔。
- `payload.queue_deadline_at` 使用 Unix 秒，限制最晚启动时间。排队超期变为 `failed`，错误码 `QUEUE_EXPIRED`。已运行任务不受影响。
- 异步上传总时限由 `VSR_ASYNC_RECEIVE_TIMEOUT_SECONDS` 控制，默认 3600 秒。超时返回 HTTP 408。
- 状态文件损坏时按 `unknown` 处理，错误码 `JOB_STATE_UNREADABLE`。结果无法确认时可能返回 `RESULT_UNCERTAIN`。请先核实原任务，再决定是否使用新 ID。

### 处理耗时

同步成功响应和已执行的异步任务终态可包含 `timings_seconds`。单位为秒，未执行或未计时的阶段可能为 0。旧任务可能没有该字段。

| 字段 | 含义 |
|---|---|
| `queue` | 同步等待处理锁的时间，异步从排队到开始执行的等待时间 |
| `ocr` | 区域定位、擦除检测及复检中的 OCR 调用耗时 |
| `inference` | STTN、LaMa 或 ProPainter 修复模型调用耗时 |
| `encoding` | 向 FFmpeg 写帧、等待编码完成和封装音轨的耗时 |

FFmpeg 可与推理同时运行。各项不覆盖上传、全部解码和其他处理开销，请勿相加估算总时长。同步总耗时见 `elapsed_seconds`。

### 保留与清理

同步成功响应和有时间记录的异步终态提供 `expires_at`，以 Unix 秒表示预计过期时间。请在此之前下载，实际清理时间受定期扫描和活跃保护影响。非活跃任务目录默认保留 6 小时，清理时一并删除输入、输出和 `.async-job.json`。上传、排队、运行、同步处理及已打开的下载受到保护。状态不可读的目录跳过自动清理。清理后查询返回 404，原 ID 的幂等记录随之失效。

接收 multipart 前，服务按工作盘实时余量检查本次和并发上传的 `Content-Length`，并为每个待处理的异步任务估留一份与输入相当的输出空间。磁盘保留量取总容量的 10% 与 2 GiB 的较小值。预计不足时返回 507，新异步任务不会占用 ID。预算只覆盖上传和估算的输出，实际输出、临时映射文件、服务端路径复制或远程拉取仍可能耗尽磁盘。工作盘可用空间不超过 10% 或上传空间不足时可见 `vsr_disk_low` 日志。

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
| `preset` | string | `fast`、`balanced`（默认）或 `fine` |
| `preview` | boolean | 默认 `false`，设为 `true` 则只处理静音预览 |
| `options` | object | 擦除、OCR 和后处理参数 |
| `detect_options` | object | 自动区域检测参数，与 `options` 同级 |
| `progress_job_id` | string | JSON 请求的旧式任务 ID 字段。推荐统一使用 `X-Job-Id` |

同步 POST 会等待上传、获取处理锁、推理和封装完成。客户端和反向代理超时需覆盖全过程。同步请求没有幂等保证，复用 ID 会重新执行并共享进度记录。建议每次使用新 ID，下载使用当次返回的 URL。

### 进度与下载

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/progress/sync-0001
curl --fail --location "$(jq -er '.download_url' result.json)" -o output.mp4
```

进度示例使用第一种请求的 ID。进度包含 `found`、`phase`、`percent` 和 `stage`。`stage=sampling` 表示正在抽取预览，`stage=area_detection` 表示正在自动定位。这两个阶段暂无完成比例。上传或排队早期可能尚未登记进度，`found=false` 不等于失败，最终以 POST 响应为准。

下载响应默认在 `Content-Disposition` 中提供服务端文件名。工作台在下载路径后加 `?download=1` 省略该文件名，由浏览器按本地原片名保存。此参数不改变鉴权、可下载文件范围或 Range 行为。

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
  "elapsed_seconds": 123.4,
  "timings_seconds": {"queue": 1.5, "ocr": 37.2, "inference": 65.1, "encoding": 9.8},
  "expires_at": 1798617442.86
}
```

`options` 返回规范化后的配置，包含默认值和内部表示，例如请求中的 `post_verify_blur_max_ratio=85` 会回显为 `0.85`。重复提交请使用原请求，直接回传响应中的 `options` 可能改变数值或触发 Glyph 参数冲突。Glyph 还返回 `processing` 和绝对地址 `processing.audit_url`。

## 擦除 options

以下为 API 和 `vsr remove` 的默认值。传统 `vsr-cli` 和模型层默认值可能不同。参数可放在 `options`，已列入白名单的字段也可放在请求顶层，顶层值优先。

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

擦除阶段的 `options.ocr_preset` 与找区域阶段的 `detect_options.ocr_preset` 可分开设置。省略 `detect_options` 时，定位阶段兼容读取 `options` 中的同名参数。若只希望调整擦除 OCR，显式传 `"detect_options": {}` 并把擦除参数放在 `options` 内。

传统矩形路径的 `default` 沿用模型阈值。选择 `fast` 或 `turbo` 且已有单个选区、`bbox_min_inside_ratio>0` 时，OCR 只看选区上下各留 32 像素的全宽带，框映射回原图后仍按原窗口过滤。上下文不会扩大选区。裁剪可能影响小字和贴边文字，漏检时可切回 `default` 或尝试 `fuzzy`。

传统 OCR 自适应采样步长为 2 帧，达到 30 fps 时为 3 帧，达到 60 fps 时为 4 帧。只将采样帧转换成图像，探测和擦除复用同一次检测结果。采样间隔过大会漏掉短字幕。PaddleOCR 构造参数根据版本映射，无法设置框阈值时按预测结果的 `dt_scores` 过滤。

传统 OCR 额外检查容器标记的末帧。相邻帧中框数一致、对应框重叠、相对段首的偏移在容差内，且合并不改变长宽筛选结果时，逐框取覆盖该段检测范围的外接矩形。帧号断开时重新开始。若容器帧数不准，短促的片尾字幕建议用 `ocr_sample_step=1`。

### 矩形掩膜与模型

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `subtitle_area_deviation_pixel` | `12`，0–180 | 矩形掩膜的水平外扩像素数，独立于区域检测 padding |
| `subtitle_area_deviation_pixel_y` | `16`，0–300 | 矩形掩膜 Y 外扩 |
| `sttn_skip_detection` | `false` | 仅 `mode=sttn` 时跳过擦除阶段 OCR，整区 STTN_AUTO 重绘。省略选区仍会按 `auto_detect_area` 定位 |
| `sttn_neighbor_stride` | `5`，1–30 | STTN 邻帧步长。ProPainter 不使用 |
| `sttn_reference_length` | `20`，1–60 | 参考帧采样间隔，值越大参考帧越稀疏。Glyph 两模型共用 |
| `sttn_max_load_num` | `120`，2–240 | 传统 STTN 的批次上限至少为步长与参考间隔的乘积。Glyph 不支持显式覆盖 |
| `sttn_input_width` / `sttn_input_height` | `0` | `0` 使用环境变量或 432×240。宽高须分别为 432/240 的倍数，最大 864×480，非法组合回退 432×240 |
| `sttn_band_margin` | `80`，0–400 | STTN 掩膜裁剪带上下文。`0` 使用环境变量 |
| `propainter_max_load_num` | `70`，2–180 | 传统 ProPainter 单次装载帧数。Glyph 固定 80/20 窗口 |
| `lama_super_fast` | `false` | 仅整区 LaMa 路径（`lama_area` 或 `lama_rect` 修边）改用 OpenCV Telea，不加载 LaMa 权重 |

STTN_DET 先过滤不符合长宽条件的框。若全部被过滤，同样按空检测处理。字幕换位时，联合掩膜只用于定位裁剪带，模型输入和合成按每帧所属字幕段的框处理。位置不变的连续帧复用掩膜。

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

仓库样片的字幕靠近底边。示例将候选文字中心的最大 Y 坐标放宽到画面高度的 95%。

```bash
curl --fail-with-body -sS http://127.0.0.1:6006/api/detect-subtitle-area \
  -H 'Content-Type: application/json' \
  -d '{"video_url":"test/test.mp4","detect_options":{"sample_count":12,"max_center_y_pct":95}}'
```

### 检测参数 detect_options

| 参数 | 默认值/范围 | 说明 |
|---|---|---|
| `sample_count` | `72`，1–160 | 采样上限。非 HPI 快速路径可能减少实际采样 |
| `padding_x` / `padding_y` | `16` / `16`，0–240 | 检测区域 X/Y 外扩。另固定上下各扩 50 像素并裁到帧内，`padding_y=0` 时也生效 |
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

没有检测到区域时仍可能返回 HTTP 200，此时 `area` / `sub_area` 为 `null`、`confidence=0`，调用方必须检查。如果 `boxes` 非空而 `selected_boxes` 为空，对照 `(y + height / 2) / video_size.height × 100` 与响应里的 `min_center_y_pct`、`max_center_y_pct`，确认文字中心落在允许范围内。

## 输出与错误

实际修复的视频按源分辨率和帧率编码为 H.264 CFR。封装时用 `ffprobe` 读取源流起点，复制视频流并加入 faststart，保留第一条音轨全长和相对起点。AAC 直接复制，其他音频转为 AAC 320k，不使用 `-shortest`。转码可能引入 AAC 编码延迟。无音轨时保持无声。VFR 输入应核对时间轴。传统路径对部分容器时长与解码时长不一致的短尾差可冻结末帧补齐，明显不完整的输出会失败。

`blur_cover_allow_passthrough=true` 的空检测回退和 Glyph 无有效字形时均复制源文件，保留原封装和编码。后一种情况在同步和异步结果中标记 `processing.skipped_reason=no_editable_glyphs`。这可能是无字幕，也可能是漏检。请使用服务返回的完整下载地址，保留文件名中的处理后缀。

### HTTP 请求失败

按 HTTP 状态码和 `error_code` 分支，展示 `error`，排障时保留 `request_id`。例如把 `options` 写成字符串时返回 HTTP 400。

```json
{"ok":false,"request_id":"sample-1","error_code":"INVALID_REQUEST","error":"options must be a JSON object"}
```

| HTTP | `error_code` | 建议操作 |
|---|---|---|
| 400 | `INVALID_REQUEST` | 按提示检查参数类型、坐标、任务 ID、Glyph 组合和请求格式 |
| 401 | `UNAUTHORIZED` | 设置有效的 Bearer 凭据 |
| 403 | `SOURCE_FORBIDDEN` | 改用上传，或使用允许目录中的文件 |
| 404 | `NOT_FOUND`、`JOB_NOT_FOUND`、`FILE_NOT_FOUND` | 核对路由、原工作目录、任务保留时间和完整文件名 |
| 408 | `UPLOAD_TIMEOUT` | 异步上传超时，先查询原 ID |
| 409 | `JOB_RECEIVING`、`JOB_STATE_UNKNOWN` | 暂停提交，按原 ID 查询 |
| 409 | `JOB_INPUT_CONFLICT`、`JOB_ID_IN_USE` | 检查是否修改过提交内容或复用了同步任务 ID |
| 409 | `JOB_STORE_MISMATCH` | 找回原工作目录对应的服务，保留原标识 |
| 409 | `QUEUE_DEADLINE_INVALID` | `queue_deadline_at` 应为有限的 Unix 秒数，检查原 ID 后再提交 |
| 409 | `JOB_NOT_CANCELLABLE` | 查询任务状态，只有排队或运行中的任务可以取消 |
| 411 | `LENGTH_REQUIRED` | 提供正确的 Content-Length |
| 413 | `PAYLOAD_TOO_LARGE` | 检查请求体、上传或远程视频大小上限 |
| 416 | `RANGE_NOT_SATISFIABLE` | 检查下载偏移和文件总长度，仅请求一段字节 |
| 422 | `SUBTITLE_DETECTION_FAILED` | STTN 或 blur_cover 未获得可用的字幕检测结果。检查选区和 OCR 配置 |
| 429 | `QUEUE_FULL` | 该次未受理，按 `Retry-After` 退避重试 |
| 499 | `CLIENT_DISCONNECTED` | 检查上传连接和超时 |
| 500 | `INTERNAL_ERROR` | 保存请求 ID。异步提交先查原任务，避免重复执行 |
| 502 | `VIDEO_FETCH_FAILED` | 检查视频 URL 在服务端是否可访问 |
| 507 | `INSUFFICIENT_STORAGE` | 等待空间释放或扩容。若上传中断，先查原 ID 再决定是否重试 |

### 异步任务失败

查询请求本身成功时，HTTP 200 仍可能返回下列结果（节选）。此时检查 `error.code`。`REMOVAL_FAILED` 表示处理失败，若服务能确定对应的 HTTP 错误，`error.http_status` 提供上表的状态码。其他情况见[队列与恢复](#队列与恢复)。

```json
{
  "ok": true,
  "done": true,
  "status": "failed",
  "error": {"code": "REMOVAL_FAILED", "type": "RequestError", "http_status": 422}
}
```

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `6006` | API 监听地址。容器内必须使用 `0.0.0.0` |
| `VSR_API_KEY` | 空 | 服务端和客户端共享的 Bearer 密钥，空值关闭鉴权 |
| `VSR_API_INPUT_ROOT` | 空 | 允许读取的服务端目录。设置目录或密钥均会禁用 HTTP(S) 视频来源 |
| `VSR_API_WORK_DIR` | `vsr serve` 使用 `$XDG_STATE_HOME/vsr` 或 `~/.local/state/vsr`，`vsr-api` 和 `api.py` 使用系统临时目录下 `video_subtitle_remover_api` | 任务和异步状态工作目录。切换入口要复用原任务时显式指定同一目录，先停止旧服务 |
| `VSR_API_MAX_UPLOAD_MB` / `VSR_API_MAX_DOWNLOAD_MB` | `2048` / `2048` | 上传和远程下载大小上限 |
| `VSR_API_DOWNLOAD_TIMEOUT` | `300` | 远程视频下载超时秒数 |
| `VSR_API_JOB_TTL_SECONDS` | `21600` | 非活跃 job 目录保留时长 |
| `VSR_ASYNC_MAX_PENDING` | `16` | 异步接收、排队和运行总容量 |
| `VSR_ASYNC_RECEIVE_TIMEOUT_SECONDS` | `3600` | 异步请求体接收总时限 |
| `VSR_STTN_BAND_MARGIN` | `40` | STTN 模型层 margin。API 默认显式传 80 |
| `VSR_STTN_INPUT_WIDTH` / `VSR_STTN_INPUT_HEIGHT` | `432` / `240` | STTN 模型输入尺寸 |
| `VSR_REQUIRE_GPU` | Docker 中 `1` | 启动时强制检查 Torch、Paddle 和 ONNX Runtime CUDA |

启动时同步代码的 `APP_GIT_REF`、`APP_GIT_URL`、`APP_CODE_DIR`、`APP_GIT_TOKEN` 见 [Vast.ai 运维手册](vast_ai_gpu_service_runbook_zh.md)。
