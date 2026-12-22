# VSR Vast.ai GPU 服务运维手册

本文只描述当前 Video Subtitle Remover API。实例选择和删除的强制边界见 [AGENTS.md](../AGENTS.md)，日常操作统一使用 `scripts/vast_ai_manager.py`。

## 1. 服务组成

```text
GitHub 源码
  ├─ 代码更新：容器启动时浅同步 APP_GIT_REF
  └─ 环境更新：GitHub Actions 构建 linux/amd64 Docker 镜像
                         ↓
                    Docker Hub
                         ↓
              Vast.ai 单 GPU 实例 :6006
                         ↓
        /health + GPU 日志 + 最小擦除 smoke test
```

固定值：

| 项目 | 值 |
|---|---|
| Docker Hub tag | `liudunxu/video-subtitle-remover:vast-gpu` |
| Vast.ai 标签 | `video-subtitle-remover-api-mvp` |
| 标签前缀 | `video-subtitle-remover-api-` |
| 容器端口 | `6006` |
| 默认磁盘 | 70GB |
| 最低显存 | 12000MB |
| 默认价格上限 | `$0.35/hr` |
| 默认工作目录 | `/workspace/video_subtitle_remover_api` |

凭证只通过环境变量或平台 secret 注入。不要把 `VAST_API_KEY`、Docker Hub token、`APP_GIT_TOKEN` 写入仓库、镜像、命令输出或文档。

## 2. 日常操作

```bash
export VAST_API_KEY='<your-key>'

# 查看匹配实例及公网 URL
python scripts/vast_ai_manager.py status

# 有运行实例则复用；否则解析镜像 digest、选 offer、创建并验证
python scripts/vast_ai_manager.py start

# 查看容器日志
python scripts/vast_ai_manager.py logs <instance_id>

# 独立检查公网健康接口
python scripts/vast_ai_manager.py health http://<public-ip>:<port>
```

`start` 只选择 verified、可租、单 GPU、至少一个直接端口的 on-demand offer。默认按 RTX 3090 Ti → RTX 3090 → RTX 4090 搜索，并执行区域、CPU、价格和 known-good 排名；没有上限内 offer 会失败，不会自动加价。

常用显式参数：

```bash
python scripts/vast_ai_manager.py start \
  --max-price 0.35 \
  --disk 70 \
  --min-vram-mb 12000 \
  --show-logs

# 0 表示禁用价格上限，只有明确接受价格风险时才使用
python scripts/vast_ai_manager.py start --max-price 0
```

成功标准必须同时满足：

1. `actual_status=running`；
2. `6006/tcp` 已映射，公网 URL 可用；
3. `GET /health` 返回 HTTP 200；
4. Vast 日志包含 `GPU runtime check passed`。

满足后脚本才会把机器追加到 `scripts/vast_known_good.json`。使用 `--no-save-known-good` 可禁止写入。

## 3. 健康检查与版本核对

```bash
curl --fail-with-body -sS http://<public-ip>:<port>/health
curl --fail-with-body -sS http://<public-ip>:<port>/api/status
curl --fail-with-body -sS http://<public-ip>:<port>/api/capabilities
```

重点字段：

- `runtime_source`：`git` 表示启动同步代码，`image` 表示回退镜像代码。
- `runtime_commit_id`：当前实际运行提交。
- `image_commit_id`：构建镜像时的提交。
- `job_store_id`：异步工作目录标识，调用方应保存并通过 `X-Job-Store-Id` 核对。
- `disk_free_gb` / `active_jobs`：容量和任务状态。

`/health` 返回 200 只证明 HTTP 服务可用，不证明模型推理和输出正确；首次启动仍要检查 GPU 日志并执行 smoke test。

## 4. 最小端到端验证

使用短小的已知字幕视频，避免首次验证就提交长任务：

```bash
BASE_URL='http://<public-ip>:<port>'

curl --fail-with-body -sS "$BASE_URL/api/remove-subtitle" \
  -H 'X-Job-Id: vast-smoke-0001' \
  -F 'video=@test/test.mp4;type=video/mp4' \
  -F 'payload={"options":{"mode":"sttn"}}' \
  -o smoke-result.json

curl --fail --location \
  "$(jq -er '.download_url' smoke-result.json)" \
  -o smoke-output.mp4
```

至少检查：

- HTTP 状态和 `ok=true`，没有意外 `fallback_triggered`；
- 输出可解码，分辨率、帧数、时长和音轨符合源视频；
- 抽帧确认字幕确实被处理，不是原样返回或整区误擦；
- 日志没有 GPU 回退、FFmpeg、清理或下载错误。

异步接入还需验证提交后断连、相同 ID 重试、状态查询、下载和服务重启恢复，不能只测同步 200。

## 5. 代码与镜像更新

### 只修改 Python/文档等代码

1. 推送目标提交到 `APP_GIT_URL` 的 `APP_GIT_REF`（默认 `main`）。
2. 重启现有 Vast.ai 实例，使 entrypoint 重新同步。
3. 核对 `runtime_source=git` 和 `runtime_commit_id`。
4. 重跑健康检查、GPU 日志检查和必要 smoke test。

启动同步使用浅层、blobless + sparse checkout；`backend/models` 与 `backend/ffmpeg` 使用镜像内副本软链。GitHub 不可达或同步失败时服务回退镜像代码，因此“实例 running”不代表新代码已经生效。

可选环境：

| 变量 | 默认/用途 |
|---|---|
| `APP_GIT_REF` | `main` |
| `APP_GIT_URL` | `https://github.com/liudunxu/video-subtitle-remover.git` |
| `APP_CODE_DIR` | `/workspace/video-subtitle-remover` |
| `APP_GIT_TOKEN` | 私有仓库可选 token，不得记录到日志 |

### 修改依赖、CUDA、系统包或模型权重

镜像使用 `requirements.txt` 和 `docker/Dockerfile.gpu` 中的固定版本。重建后确认 `ffmpeg`、`ffprobe` 和 `libx264` 可用，OpenCV 使用 PaddleX 依赖的同一份 `opencv-contrib-python`。LaMa 与 ProPainter 权重首次使用时从分片合并，模型目录需可写。长片还要按 [Glyph 磁盘估算](glyph_pipeline.md#资源与验证边界) 预留临时空间。

分发镜像或提供商业服务前，核对第三方代码与权重许可，特别是 [ProPainter 非商业使用限制](../licenses/ProPainter.txt)。

必须重建并发布镜像，然后创建或重建实例使用新 digest。仅重启不会更新这些 baked 内容。

手动构建：

```bash
docker build -f docker/Dockerfile.gpu \
  -t liudunxu/video-subtitle-remover:vast-gpu .

docker run --gpus all -p 6006:6006 \
  liudunxu/video-subtitle-remover:vast-gpu
```

GitHub Actions 工作流为 `.github/workflows/vast-gpu-dockerhub.yml`，需要 secrets：

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

手动触发 `Build Vast GPU API Image to Docker Hub`，可覆盖镜像名和 tag。工作流同时发布指定 tag 和带 Git SHA 的 tag。Vast.ai 创建时管理脚本优先把浮动 tag 解析为 linux/amd64 digest，避免缓存导致版本不一致。

## 6. 停止与止损

```bash
python scripts/vast_ai_manager.py stop
```

这是破坏性操作：会删除所有标签以 `video-subtitle-remover-api-` 开头的实例，包括 running、loading 和 stopped。其他服务不得共用该前缀。脚本会在删除前复核标签，结束后重新查询；操作者应核对输出的实例 ID 和“无残留”结果。

任务文件默认只保留在工作目录中，非活跃目录 TTL 默认 6 小时；实例销毁后无法依赖该磁盘恢复任务。调用方需要自行保存必要结果，不能等实例销毁后再下载。

## 7. 常见问题

### 实例 running，但 `/health` 不通

- 核对 Vast `6006/tcp` 的公网 HostPort，不要直接访问公网 6006。
- 查看日志，确认服务监听 `0.0.0.0:6006`。
- 模型初始化、代码同步或 GPU 自检失败都可能导致端口未就绪。

### 日志显示 `GPU runtime check failed`

检查 Torch、PaddlePaddle、ONNX Runtime 是否都看到 CUDA。`VSR_REQUIRE_GPU=1` 时应让启动失败，不要改成 CPU 继续作为“成功”。

### 新版本没有生效

比较 `runtime_commit_id` 与目标提交、`runtime_source` 与预期来源。若回退为 `image`，检查 GitHub 连通性、`APP_GIT_URL/REF` 和私有仓库 token。

### 异步任务重启后变成 `unknown`

这是有意的保守行为：原 `running` 任务不会自动重跑。先核查原输出和外部副作用，再决定是否使用新任务；`unknown`、404 或实例不可达都不能证明任务未执行。

### 磁盘或下载异常

检查 `/api/status` 的磁盘余量和 `vsr_disk_low` 日志。Glyph 需要磁盘映射掩膜和输出余量；上传、排队、运行及打开中的下载受清理保护，但实例磁盘本身不是持久存储。
