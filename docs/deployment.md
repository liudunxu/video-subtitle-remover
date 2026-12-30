# 在 GPU 平台和云主机上直接运行 VSR

已有一台能打开终端的 Linux 主机时，可以用同一套命令安装 CPU 或 NVIDIA 版本。服务只监听本机端口，视频默认通过 SSH 加密传输。只有需要公共 HTTPS 地址时才添加公网入口。

| 使用场景 | 最短路径 | 需要注意 |
|---|---|---|
| 个人使用、传长视频 | 云主机或 GPU Pod + [SSH 转发](#用-ssh-传大视频) | 无需公网开放 6006，仍受 API 上传上限和磁盘余量限制 |
| [AutoDL](#autodl)、[RunPod Pods](#runpod-pods) | 在平台终端运行下方命令 | 选择已带驱动的环境，确认数据盘停机和销毁规则。平台可能在底层使用容器，无需自己构建镜像 |
| AWS EC2、阿里云 ECS、腾讯云等常驻云主机 | 驱动就绪的 Linux 系统 + 持久云盘 + [systemd](#长期运行) | 给每个服务进程独立工作目录，安全组只开放需要的入口 |
| 固定域名、无入站端口 | [Cloudflare Tunnel](#用-cloudflare-提供-https-入口) 连接本机 API | 上传受代理限制，使用异步接口 |
| 已使用 Vast.ai 管理脚本 | 先用 `vsr deploy vast` [预览](#vastai) | 加 `--confirm` 后才会复用或租用 GPU 实例，使用项目镜像 |
| 按任务弹性计费 | Modal、RunPod Serverless 等独立 GPU 任务 | 需要[拆分任务和存储](#什么时候需要改架构)，当前 API 不能直接多副本共享队列 |

## 首次安装

以下命令适用于 Linux x86_64 或 Apple Silicon 上的 Bash。先准备 Git、支持 libx264 的 FFmpeg、ffprobe 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。Ubuntu 或 Debian 主机缺少系统依赖时，可由管理员执行以下命令。平台已提供依赖时跳过这一步。

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates ffmpeg libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1
ffmpeg -hide_banner -encoders | grep ' libx264 '
ffprobe -version
```

macOS 上可以运行 `brew install git ffmpeg uv`。NVIDIA 主机先运行 `nvidia-smi` 确认设备可见。选择有写权限的持久盘，在空目录执行以下命令。可先查看[安装脚本](../install.sh)再执行。

```bash
curl -fL https://raw.githubusercontent.com/liudunxu/video-subtitle-remover/main/install.sh -o install.sh
bash install.sh
cd vsr
source .venv/bin/activate
```

在已有 Git 仓库中直接执行 `bash install.sh` 和 `source .venv/bin/activate`，无需再次下载脚本或切换目录。脚本在仓库内使用专用 `.venv`，由 uv 准备 Python 3.12 并同步运行依赖，不需要 sudo。请先将其他用途的虚拟环境移出这个目录。后文的 `vsr` 均可替换为 `.venv/bin/vsr`。

独立运行脚本会新建 `./vsr`，已有同名目录时退出。稀疏检出跳过模型、各平台 FFmpeg、设计稿和视频素材。默认按需获取模型。需要自己控制下载时，用以下命令替代脚本的克隆步骤。

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/liudunxu/video-subtitle-remover.git vsr
cd vsr
git sparse-checkout set --no-cone '/*' '!/backend/models/' '!/backend/ffmpeg/' '!/design/' '!/test/'
git checkout
bash install.sh
source .venv/bin/activate
```

### 选择硬件和自检

脚本默认按平台和可见设备选择一个依赖组。Linux x86_64 上 `nvidia-smi -L` 报告 GPU 且 CUDA 设备未隐藏时选 `cuda12`，Apple Silicon 选 `macos`，其余情况选 `cpu`。当前 NVIDIA 依赖目标为 CUDA 12.6，安装后会检查 Torch、Paddle 的 GPU 计算和 ONNX Runtime CUDA 提供程序。自检未通过会退出。手动指定依赖组可运行 `bash install.sh --device cpu` 或 `bash install.sh --device cuda12`。

```bash
vsr doctor
# NVIDIA 主机要求两套框架都能使用 GPU
vsr doctor --require-gpu
# 需要离线运行默认流程时，先联网预取模型
vsr models download ocr
vsr models download sttn
vsr models list --verify
```

`doctor` 检查本机配置、FFmpeg、磁盘和模型文件，不下载权重。首次使用前看到 `missing` 属于正常情况。可用 `VSR_MODEL_DIR` 指向持久缓存目录，预取完成后用 `VSR_OFFLINE=1` 禁止自动下载。其他模式和离线导入见[模型下载与离线运行](models.md)。

## 启动服务

通过平台 Secret 向服务进程注入随机密钥 `VSR_API_KEY`。交互式终端也可用 `read -rs -p 'VSR API key: ' VSR_API_KEY` 输入再执行 `export VSR_API_KEY`。客户端需要相同的值。设置后服务默认只接受上传，详见[输入边界](api.md#鉴权与视频来源)。

```bash
export VSR_API_WORK_DIR="$(dirname "$PWD")/vsr-data"
vsr deploy local
```

本机启动等价于 `vsr serve --host 127.0.0.1 --port 6006`。浏览器打开 [工作台](http://127.0.0.1:6006/ui/)，参阅[操作指南](web.md)。上例将任务保存在仓库旁的 `vsr-data`，省略 `VSR_API_WORK_DIR` 时默认使用 `$XDG_STATE_HOME/vsr` 或 `~/.local/state/vsr`。要求 GPU 的主机可用 `VSR_REQUIRE_GPU=1 vsr deploy local`，每次启动都执行严格自检。切换 CPU 和 CUDA 依赖时需重新运行安装命令。直接执行 `python api.py` 不会触发上述自检。

另开终端验证 `curl -fsS http://127.0.0.1:6006/health`，检查 `runtime_commit_id`。健康检查不加载模型，还需在客户端用一段带字幕和声音的短片完成上传、处理、下载并检查结果。

## 用 SSH 传大视频

在客户端使用实际 SSH 用户名、地址和端口。保持转发终端打开。服务端不需要开放 6006 入站端口。

```bash
ssh -N -L 127.0.0.1:16006:127.0.0.1:6006 -o ExitOnForwardFailure=yes -p 22 ubuntu@your-host
```

在客户端另一终端设置相同的 `VSR_API_KEY`。只需 [Python 客户端](../scripts/remove_subtitles.py) 和标准库。保存命令打印的任务和工作目录标识，断线时可[继续查询和下载](api.md#python-异步调用)。

```bash
python3 scripts/remove_subtitles.py --base-url http://127.0.0.1:16006 \
  --input preview.mp4 --output cleaned.mp4
```

默认 `VSR_API_MAX_UPLOAD_MB=2048` 限制整个 multipart 请求，包含表单开销。需要更大文件时，先检查工作盘和系统临时盘的空间，再调整上传限制。临时盘不足时可把 `TMPDIR` 设到预先创建的本地高速盘目录。

### AutoDL

普通容器实例可先 `cd /root/autodl-tmp`，在[数据盘](https://www.autodl.com/docs/env/)内安装。个人用户优先用[SSH 隧道](https://www.autodl.com/docs/ssh_proxy/)，将转发命令中的 `22` 和 `ubuntu@your-host` 换成控制台 SSH 登录指令里的端口和目标地址。[开放公网端口](https://www.autodl.com/docs/port/)需要企业认证。实例释放后数据会清空，参阅[数据保留规则](https://www.autodl.com/docs/instance_data/)。

### RunPod Pods

- 选带 SSH 和 GPU 驱动的模板，先确认 `/workspace` 挂载到所选数据盘，再从该目录开始安装。普通 volume disk 停机后保留，删除 Pod 时会一起删除。参考[存储类型](https://docs.runpod.io/pods/storage/types)。
- 转发使用 Connect 中的 [SSH over exposed TCP](https://docs.runpod.io/pods/configuration/use-ssh) 对应主机和映射端口。
- 需要平台 HTTPS 代理时，在平台配置 HTTP 端口 6006，在 Pod 终端设置 `VSR_API_KEY` 后运行 `vsr deploy runpod`。它只在现有 Pod 内启动，绑定 `0.0.0.0` 并强制 GPU 自检。工作目录默认在 `/workspace/video_subtitle_remover_api`。客户端使用 `https://<POD_ID>-6006.proxy.runpod.net`。务必启用密钥。代理有[等待响应的时间限制](https://docs.runpod.io/pods/configuration/expose-ports)，长任务使用异步提交。

### Vast.ai

在 Git 安装中运行 `vsr deploy vast` 只预览策略，不访问云平台。确需付费时，先分别设置账户凭据 `VAST_API_KEY` 和独立的服务密钥 `VSR_API_KEY`，再运行 `vsr deploy vast --confirm`。命令复用[现有管理脚本](vast_ai_gpu_service_runbook_zh.md)，优先检查已有运行实例，无可复用实例时最多新租一台，默认报价上限为每小时 0.35 美元。新实例的服务密钥由容器环境注入。复用不会修改原实例配置，请核对其鉴权设置并通过可信加密入口传输视频和密钥。公网健康检查成功与 GPU 日志验证通过只表示服务已启动。

断开终端不会停止计费。创建超时或结束使用后，先执行 `python scripts/vast_ai_manager.py status` 核对实例，再按运维手册处理。

## 用 Cloudflare 提供 HTTPS 入口

在 GPU 机器上保留 `127.0.0.1:6006` 和 API 密钥。安装 [cloudflared](https://developers.cloudflare.com/tunnel/downloads/)。需要临时演示时，在服务端另开终端运行下方命令。它会创建可从公网访问的随机地址，结束进程即可关闭。只向自己创建的可信 HTTPS 地址发送密钥。

```bash
# 在新终端激活相同环境，并通过 Secret 设置相同的 VSR_API_KEY
vsr tunnel --port 6006
```

命令先验证本机 VSR 身份、匿名请求被拒绝及密钥可用，再调用 `cloudflared`。服务重启前请先关闭隧道，避免端口被其他程序复用。

[Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) 仅用于测试。长期使用时按照[官方步骤](https://developers.cloudflare.com/tunnel/get-started/)创建命名隧道，把专用域名映射到 `http://127.0.0.1:6006`，用平台 Secret 管理隧道凭据。隧道凭据与 API 密钥分开保存。客户端将 `--base-url` 换成该 HTTPS 地址即可。

**先按文件大小选入口。** Cloudflare 代理的[上传上限](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/4xx-client-error/error-413/)取决于域名套餐和配置，Free、Pro 通常为 100 MB，Business 为 200 MB。具体代理还可能设置更低限制。超限时采用 SSH 转发。客户端分块读取文件仍发出一个 multipart 请求。异步接口能缩短等待推理的时间，仍需先上传完整视频才能收到 202。

## 长期运行

优先选带驱动的系统镜像，例如 [EC2 GPU 实例](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html)。有 systemd 的 Linux 主机可将下列内容保存为 `/etc/systemd/system/vsr.service`。假定普通用户 `vsr` 可读写 `/srv/vsr` 和 `/srv/vsr-data`，仓库已安装到 `/srv/vsr`。按实际安装路径和账号修改。密钥文件 `/etc/vsr.env` 只允许管理员读取，每行一项，至少设置 `VSR_API_KEY`。NVIDIA 主机另加 `VSR_REQUIRE_GPU=1`。

```ini
[Unit]
Description=Video Subtitle Remover
After=network.target

[Service]
User=vsr
WorkingDirectory=/srv/vsr
EnvironmentFile=/etc/vsr.env
Environment=VSR_API_WORK_DIR=/srv/vsr-data
ExecStart=/srv/vsr/.venv/bin/vsr serve
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now vsr
sudo journalctl -u vsr -n 50 --no-pager
```

### 升级和回退

服务重启无需重新安装依赖。更新前停止提交，等运行中任务完成，再停止服务并在仓库外备份 `uv.lock`。在仓库内执行 `.venv/bin/vsr update`。该命令只处理安装脚本管理的干净 Git 工作区，使用当前分支的跟踪上游和 `git pull --ff-only`，按原依赖组同步并自检。若本机有部署记录或其他本地改动，请先自行保存，命令不会自动丢弃变更。

更新失败时先检查输出中的提交号。若已拉取代码，修复问题后可重跑 `bash install.sh --device cpu`（GPU 主机改为 `cuda12`，Apple Silicon 改为 `macos`）。需要回退时用 `git switch --detach <更新前提交>`，恢复备份的 `uv.lock`，再重新安装原依赖组。恢复跟踪更新时用 `git switch <原分支名>`。重启后核验版本，并用短片确认音轨和擦除效果。

## 什么时候需要改架构

- **多用户、大文件公网传输**。建议让客户端用短期授权直接[分片上传到 R2](https://developers.cloudflare.com/r2/objects/upload-objects/)。API 只接收绑定到本任务的对象标识，GPU 主机读取视频并将结果写回私有桶，客户端通过[短期签名地址](https://developers.cloudflare.com/r2/api/s3/presigned-urls/)下载。需要新增对象存储接入，当前异步接口只接受上传，不能直接提交 R2 链接。
- **按需启动、多机扩缩容**。当前每个工作目录由单个进程持锁，任务保存输入文件的绝对路径。迁移时保持挂载路径和工作目录标识，重启只恢复排队中的任务。不要让多个进程共用同一工作目录。若改为 [Modal GPU Functions](https://modal.com/docs/guide/timeouts) 等按需执行，先将任务状态和媒体存储独立出来，再让一个执行单元处理一个任务。
- **Cloudflare 边缘服务**。可用 Workers 处理鉴权和任务路由。当前 Python、FFmpeg、Paddle 和 CUDA 模型仍在 GPU 主机执行。参考 [Workers 运行限制](https://developers.cloudflare.com/workers/platform/limits/)和 [Containers 实例规格](https://developers.cloudflare.com/containers/platform/limits/)。
