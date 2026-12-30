# VSR Vast.ai GPU 服务运维手册

[快速上手](../README.md) · [系统架构](architecture.md) · [HTTP API](api.md) · [Glyph 算法](glyph_pipeline.md) · **GPU 部署**

[查看与启动](#2-日常操作) · [核对版本](#3-健康检查与版本核对) · [试跑视频](#4-最小端到端验证) · [更新服务](#5-代码与镜像更新) · [销毁实例](#6-停止与止损) · [排障](#7-常见问题)

> [!WARNING]
> `start` 在没有运行实例时可能产生费用。`stop` 会销毁标签前缀匹配的**所有实例**及其本地数据。操作前先查 `status`，需要保留的文件先下载。

## 1. 服务组成

[GitHub Actions](../.github/workflows/vast-gpu-dockerhub.yml) 手动构建 linux/amd64 镜像。[容器入口](../docker/entrypoint-api-gpu.sh) 每次启动先检查 GPU，再[同步应用代码](../docker/runtime_code.sh)。两条路径可以使用不同提交。

```mermaid
flowchart TD
    A[Actions 构建镜像] -->|通过 Docker Hub 发布| C[Vast.ai 启动容器]
    C --> D{GPU 自检}
    D -->|失败| E[停止启动，检查日志]
    D -->|通过| F{代码同步}
    G[GitHub · 默认 main] -->|浅同步| F
    F -->|成功| H[Git 代码与镜像模型]
    F -->|失败| I[回退镜像内 /app]
    H --> J[HTTP 服务 · 容器端口 6006]
    I --> J
    classDef check fill:#165785,stroke:#739fc4,color:#fff
    class D,F check
    classDef result fill:#0b655f,stroke:#68b9ae,color:#fff
    class J result
    classDef warning fill:#874019,stroke:#d7a681,color:#fff
    class E,I warning
```

| 项目 | 默认值 |
|---|---|
| Docker Hub tag | `liudunxu/video-subtitle-remover:vast-gpu` |
| Vast.ai 标签 | `video-subtitle-remover-api-mvp` |
| 管理范围 | 所有以 `video-subtitle-remover-api-` 开头的标签 |
| 容器端口 | `6006/tcp`，公网端口由平台分配 |
| 磁盘 / 最低显存 | 70 GB / 12000 MB |
| 报价上限 | `$0.35/hr` |
| 工作目录 | `/workspace/video_subtitle_remover_api` |

凭证只通过环境变量或平台 secret 注入。不要将 `VAST_API_KEY`、Docker Hub token、`APP_GIT_TOKEN` 写入仓库、镜像或日志。

## 2. 日常操作

在仓库根目录使用已安装 `requests` 的 Python 环境。注入 `VAST_API_KEY` 后运行[管理脚本](../scripts/vast_ai_manager.py)。选择与删除约束见 [AGENTS.md](../AGENTS.md)。

```bash
# 只读，先核对 ID、状态与公网地址
python scripts/vast_ai_manager.py status
```

确认需要启动服务后执行下一条命令。若有 `loading` 实例，先查该实例，避免在其尚未就绪时重复创建。

```bash
python scripts/vast_ai_manager.py start
```

```mermaid
flowchart TD
    A{有运行实例？} -->|有| B[复用首个运行实例]
    A -->|无| C[锁定镜像，筛选报价]
    C -->|无合格报价| D[停止，不加价]
    C -->|有合格报价| E[创建一台实例]
    B --> F[复核 ID、标签和端口]
    E --> F
    F --> G{健康与 GPU 自检}
    G -->|均通过| H[报告就绪与公网地址]
    G -->|未通过| I[报错并检查计费状态]
    classDef check fill:#165785,stroke:#739fc4,color:#fff
    class A,G check
    classDef result fill:#0b655f,stroke:#68b9ae,color:#fff
    class H result
    classDef warning fill:#874019,stroke:#d7a681,color:#fff
    class D,I warning
```

| 步骤 | 脚本行为 |
|---|---|
| 复用 | 优先核实已运行实例，无需访问 Docker Hub。验证失败时不另租替代实例 |
| 选型 | 默认按 RTX 3090 Ti → RTX 3090 → RTX 4090 搜索。只选 verified、可租、单卡、显存和磁盘足够且有直接端口的 on-demand 报价，排除 CN |
| 计价 | 按 `--disk` 申请的容量查询 `dph_total`，超过 `--max-price` 的报价不参与排名。默认上限 `$0.35/hr`，仅显式传 `0` 取消上限 |
| 排名 | 优先已验证的 `machine_id`，再比较区域、CPU 等级、价格、可靠性和 CPU 核数。区域依次优先东南亚、东亚、其他亚洲和美洲 |
| 就绪 | `actual_status=running` 且 `6006/tcp` 已映射。公网 `GET /health` 返回 HTTP 200 和 `ok=true`，近期日志中的最后一次 GPU 检查须为 `GPU runtime check passed` |
| 记录 | 仅新建且通过验证的实例追加至 [known-good 记录](../scripts/vast_known_good.json)。复用时不重复写入，`--no-save-known-good` 可关闭写入 |

**创建结果不明确或验证失败时，实例可能仍在计费。** 先用 `status` 和平台控制台确认已有实例，再根据日志处理。脚本不会自动删除验证失败的实例。日志已经轮转时，需重新核实 GPU 自检结果。

```bash
# 将示例值换成 status 输出中的实际 ID 和地址
INSTANCE_ID=12345678
BASE_URL='http://192.0.2.1:12345'
python scripts/vast_ai_manager.py logs "$INSTANCE_ID"
python scripts/vast_ai_manager.py health "$BASE_URL"
```

单独执行 `health` 无需 API key，仅检查 HTTP 状态和 JSON 中的 `ok`。

## 3. 健康检查与版本核对

公网部署请限制来源并启用 HTTPS。建议通过容器环境注入独立的 `VSR_API_KEY`，客户端使用同一个密钥。实例管理脚本不会自动配置服务鉴权，切勿将 Vast.ai 管理密钥用作服务凭据。默认不设置服务密钥时，服务允许匿名访问和读取服务端文件。详见[鉴权与视频来源](api.md#鉴权与视频来源)。

下例使用 Bash。启用密钥时请将 `BASE_URL` 设为可信的 HTTPS 服务地址，避免向明文公网端口发送凭据。

```bash
auth=()
if [[ -n "$VSR_API_KEY" ]]; then
  auth=(-H "Authorization: Bearer $VSR_API_KEY")
fi
curl -fsS "$BASE_URL/health"
curl -fsS "${auth[@]}" "$BASE_URL/api/status"
curl -fsS "${auth[@]}" "$BASE_URL/api/capabilities"
```

| 检查目的 | 字段与判断 |
|---|---|
| 确认运行版本 | `/health` 或 `/api/status` 的 `runtime_commit_id` 是实际运行提交，`image_commit_id` 是镜像构建提交 |
| 查明代码来源 | `runtime_source=git` 表示启动时同步成功，`image` 表示使用镜像代码。`unknown` 时结合启动日志核实 |
| 确认任务归属 | `/api/capabilities` 提供 `job_store_id`。保存后在异步提交、查询、取消和下载时传 `X-Job-Store-Id` |
| 查看容量 | `/api/status` 的 `disk_free_gb` 是工作目录所在磁盘的余量。`active_jobs` 是内存进度记录数，可能包含已完成项，不能据此判断队列是否已清空 |

`/health` 保持匿名访问，不执行实际模型推理。

## 4. 最小端到端验证

在本地仓库使用 `test/test.mp4` 和 [jq](https://jqlang.org/)，沿用上一步的 `BASE_URL` 和 `auth`。从同步响应中取任务 ID 和文件名，始终向同一个服务请求结果。

```bash
curl --fail-with-body -sS "${auth[@]}" "$BASE_URL/api/remove-subtitle" \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"sub_area":[382,469,0,852],"options":{"mode":"sttn","ocr_preset":"fast"}}' \
  -o smoke-result.json &&
artifact=$(jq -er '"/download/" + .job_id + "/" + .filename' smoke-result.json) &&
curl -fsS "${auth[@]}" "$BASE_URL$artifact" -o smoke-output.mp4
```

1. 检查 `ok=true` 和 `fallback_triggered=false`，确认未触发整区重绘。
2. 按[验收步骤](architecture.md#输出与验收)核对解码、分辨率、帧数、音轨和时长，抽帧检查换字、切镜与背景。
3. 查看日志，排查 GPU 回退、FFmpeg、清理与下载错误。异步接入还需验证[同 ID 重试、查询、下载和重启恢复](api.md#异步擦除)。

## 5. 代码与镜像更新

| 改动 | 生效方式 |
|---|---|
| 仅文档、图示或本地管理脚本 | 更新仓库或本地检出即可，无需重启远端服务 |
| 服务 Python 代码，依赖不变 | 推送目标分支并重启实例，复核运行提交 |
| 依赖、CUDA、模型、FFmpeg 或容器启动脚本 | 构建并发布新镜像，按新 digest 部署 |

### 只修改服务代码

确认没有未完成的任务，推送目标提交后重启实例。核对 `runtime_source=git` 与 `runtime_commit_id`，重跑健康、GPU 日志和视频检查。

启动使用 blobless 浅克隆和 sparse checkout，排除 `backend/models`、`backend/ffmpeg`、`design` 和 `test`。模型与 FFmpeg 软链到镜像内的副本。同步失败时回退到 `/app`，这时即使健康检查通过也可能仍在运行旧代码。

| 变量 | 默认值或用途 |
|---|---|
| `APP_GIT_REF` | `main` |
| `APP_GIT_URL` | `https://github.com/liudunxu/video-subtitle-remover.git` |
| `APP_CODE_DIR` | `/workspace/video-subtitle-remover` |
| `APP_GIT_TOKEN` | 私有仓库可选令牌 |

### 修改依赖、CUDA、系统包或模型权重

镜像依赖见 [requirements.txt](../requirements.txt) 和 [Dockerfile.gpu](../docker/Dockerfile.gpu)。在具备 NVIDIA 容器运行环境的 Linux amd64 主机上可本地试跑。

```bash
docker build -f docker/Dockerfile.gpu \
  -t liudunxu/video-subtitle-remover:vast-gpu .
docker run --rm --gpus all -p 127.0.0.1:6006:6006 \
  liudunxu/video-subtitle-remover:vast-gpu
```

确认 `ffmpeg`、`ffprobe` 和 `libx264` 可用，OpenCV 使用 PaddleX 依赖的同一份 `opencv-contrib-python`。LaMa 与 ProPainter 权重首次使用时从分片合并，模型目录需可写。长片按 [Glyph 磁盘估算](glyph_pipeline.md#资源与验证边界) 预留空间。

发布前核对第三方代码与权重许可，特别是 [ProPainter 非商业使用限制](../licenses/ProPainter.txt)。配置 GitHub Actions secrets `DOCKERHUB_USERNAME` 和 `DOCKERHUB_TOKEN`，手动触发 `Build Vast GPU API Image to Docker Hub`，同时发布指定 tag 和带 Git SHA 的 tag。

新建时脚本默认把 tag 解析为 linux/amd64 镜像 digest。`start` 会优先复用已运行实例，重启也不会切换镜像。更换镜像前先保存结果并确认目标实例，部署后重新核对 `image_commit_id`。

## 6. 停止与止损

**先下载所需结果，再用 `status` 确认全部匹配实例均可销毁。**

```bash
python scripts/vast_ai_manager.py stop
```

脚本删除所有标签以 `video-subtitle-remover-api-` 开头的实例，包括 running、loading 和 stopped。其他服务不得共用该前缀。脚本删除前复核 ID 和标签，结束后重新查询。核对输出中的删除 ID 与剩余匹配项。

任务目录默认在非活跃后保留 6 小时。实例销毁后不能依赖该磁盘恢复任务。

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| 实例 running 但健康检查失败 | 使用 `6006/tcp` 对应的公网 HostPort，确认容器监听 `0.0.0.0:6006`，查看代码同步与启动日志 |
| GPU 自检失败 | 检查 Torch、PaddlePaddle、ONNX Runtime 的 CUDA 支持和 PaddleOCR、PaddleX 导入。保留 `VSR_REQUIRE_GPU=1` |
| 版本与预期不符 | 核对运行提交、镜像提交和代码来源。回退时检查 GitHub 连通性、分支、仓库 URL 和私有仓库权限 |
| 重启后任务为 `unknown` | 原运行任务不自动重跑。先查原输出与影响，再决定是否重新提交。参阅[恢复表](api.md#队列与恢复) |
| 磁盘或下载异常 | 检查 `disk_free_gb`、`vsr_disk_low` 日志和任务目录。核对原工作目录标识与文件保留时间 |
