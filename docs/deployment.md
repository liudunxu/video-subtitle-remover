# 在 GPU 平台和云主机上直接运行 VSR

已有一台能打开终端的 Linux 主机时，可以用同一套命令安装 CPU 或 NVIDIA 版本。服务只监听本机端口，视频默认通过 SSH 加密传输。只有需要公共 HTTPS 地址时才添加公网入口。

| 使用场景 | 最短路径 | 需要注意 |
|---|---|---|
| 个人使用、传长视频 | 云主机或 GPU Pod + [SSH 转发](#用-ssh-传大视频) | 无需公网开放 6006，仍受 API 上传上限和磁盘余量限制 |
| [AutoDL](#autodl)、[RunPod Pods](#runpod-pods) | 在平台终端运行下方命令 | 选择已带驱动的环境，确认数据盘停机和销毁规则。平台可能在底层使用容器，无需自己构建镜像 |
| AWS EC2、阿里云 ECS、腾讯云等常驻云主机 | 驱动就绪的 Linux 系统 + 持久云盘 + [systemd](#长期运行) | 给每个服务进程独立工作目录，安全组只开放需要的入口 |
| 固定域名、无入站端口 | [Cloudflare Tunnel](#用-cloudflare-提供-https-入口) 连接本机 API | 上传受代理限制，使用异步接口 |
| 已使用 Vast.ai 管理脚本 | 沿用 [Vast.ai 运维手册](vast_ai_gpu_service_runbook_zh.md) | 现有自动租机流程使用 GPU 镜像。下文只操作已有主机 |
| 按任务弹性计费 | Modal、RunPod Serverless 等独立 GPU 任务 | 需要[拆分任务和存储](#什么时候需要改架构)，当前 API 不能直接多副本共享队列 |

## 首次安装

以下命令面向 Linux x86_64、Bash 和 Python 3.12。先准备 [uv](https://docs.astral.sh/uv/getting-started/installation/)。Ubuntu 或 Debian 主机缺少系统依赖时，可由管理员执行以下命令。平台已提供依赖时跳过这一步。

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates ffmpeg libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1
ffmpeg -hide_banner -encoders | grep ' libx264 '
ffprobe -version
```

选择有写权限的持久盘，在该目录下执行。以下示例使用固定的目录名 `vsr`。Git 稀疏检出保留全部模型和客户端，跳过多平台 FFmpeg、设计稿和测试素材。使用支持部分克隆的 Git 服务时，可以少下载这些文件对应的对象。

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/liudunxu/video-subtitle-remover.git vsr
cd vsr
git sparse-checkout set --no-cone '/*' '!/backend/ffmpeg/' '!/design/' '!/test/'
git checkout
git rev-parse HEAD
```

**只选一组依赖**。NVIDIA 机器先运行 `nvidia-smi`，确认系统驱动和平台设备映射正常。当前组合使用 CUDA 12.6 版 Torch 和 Paddle。新 GPU 架构要实测两套框架，不能只看驱动显示的 CUDA 版本。

```bash
uv sync --python 3.12 --no-dev --no-install-project --extra cuda12
```

CPU 主机改用下方命令。后续直接使用该目录中的 Python 运行源码。首次使用 LaMa 或 ProPainter 会在模型目录中合并分片，请保留写权限。

```bash
uv sync --python 3.12 --no-dev --no-install-project --extra cpu
```

## 启动服务

先通过平台 Secret 向服务进程注入随机密钥 `VSR_API_KEY`。交互式终端也可用 `read -rs -p 'VSR API key: ' VSR_API_KEY` 输入再执行 `export VSR_API_KEY`。客户端需要相同的值。设置后服务默认只接受上传，详见[输入边界](api.md#鉴权与视频来源)。

在仓库根目录复制执行一次下方命令，在仓库外生成启动脚本。已有同名文件时会停止，避免覆盖本地配置。默认将工作目录放在仓库旁边的 `vsr-data` 中。

```bash
(
set -C
cat > ../serve-vsr.sh <<'VSR_START'
#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/vsr"
: "${VSR_API_KEY:?Set VSR_API_KEY before starting the API}"
[[ "$VSR_API_KEY" =~ [^[:space:]] ]] || exit 1
export VSR_API_WORK_DIR="${VSR_API_WORK_DIR:-$(dirname "$PWD")/vsr-data}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
mkdir -p "$VSR_API_WORK_DIR"
if [[ "${DEVICE:-cuda12}" == cuda12 ]]; then
  libs=( "$PWD"/.venv/lib/python3.12/site-packages/nvidia/*/lib )
  export LD_LIBRARY_PATH="$(IFS=:; printf '%s' "${libs[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  .venv/bin/python - <<'PY'
import torch
import paddle
import onnxruntime
from backend.config import config
if not config.hardwareAcceleration.value:
    raise SystemExit("Hardware acceleration disabled in config/config.json")
if not torch.cuda.is_available() or not paddle.device.cuda.device_count():
    raise SystemExit("Torch and Paddle must both see a GPU")
if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
    raise SystemExit("ONNX Runtime CUDA provider missing")
torch.ones(1, device="cuda").sum().item()
paddle.set_device("gpu:0")
paddle.ones([1]).sum().item()
print("GPU checks passed")
PY
elif [[ "$DEVICE" != cpu ]]; then
  echo "DEVICE must be cuda12 or cpu" >&2
  exit 1
fi
exec .venv/bin/python -u api.py --host "${HOST:-127.0.0.1}" --port "${PORT:-6006}"
VSR_START
)
```

此后从 `vsr` 目录启动只需一条命令，按安装的依赖组选择其中一条。

```bash
# NVIDIA
bash ../serve-vsr.sh

# CPU
DEVICE=cpu bash ../serve-vsr.sh
```

容器入口中的 `VSR_REQUIRE_GPU` 自检不会随 `python api.py` 自动执行。上例在 GPU 检查失败时退出。CPU 模式需要安装 CPU 依赖组，切换 `DEVICE` 不会替换已经安装的依赖。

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
- 需要平台 HTTPS 代理时，在平台配置 HTTP 端口 6006，用 `HOST=0.0.0.0 bash ../serve-vsr.sh` 启动。客户端使用 `https://<POD_ID>-6006.proxy.runpod.net`。务必启用密钥。代理有[等待响应的时间限制](https://docs.runpod.io/pods/configuration/expose-ports)，长任务使用异步提交。

## 用 Cloudflare 提供 HTTPS 入口

在 GPU 机器上保留 `127.0.0.1:6006` 和 API 密钥。安装 [cloudflared](https://developers.cloudflare.com/tunnel/downloads/)。需要临时演示时，在服务端另开终端运行下方命令。它会创建可从公网访问的随机地址，结束进程即可关闭。只向自己创建的可信 HTTPS 地址发送密钥。

```bash
cloudflared tunnel --url http://127.0.0.1:6006
```

[Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) 仅用于测试。长期使用时按照[官方步骤](https://developers.cloudflare.com/tunnel/get-started/)创建命名隧道，把专用域名映射到 `http://127.0.0.1:6006`，用平台 Secret 管理隧道凭据。隧道凭据与 API 密钥分开保存。客户端将 `--base-url` 换成该 HTTPS 地址即可。

**先按文件大小选入口。** Cloudflare 代理的[上传上限](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/4xx-client-error/error-413/)取决于域名套餐和配置，Free、Pro 通常为 100 MB，Business 为 200 MB。具体代理还可能设置更低限制。超限时采用 SSH 转发。客户端分块读取文件仍发出一个 multipart 请求。异步接口能缩短等待推理的时间，仍需先上传完整视频才能收到 202。

## 长期运行

优先选带驱动的系统镜像，例如 [EC2 GPU 实例](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html)。有 systemd 的 Linux 主机可将下列内容保存为 `/etc/systemd/system/vsr.service`。假定普通用户 `vsr` 可读写 `/srv/vsr` 和 `/srv/vsr-data`，已按上文准备 `/srv/serve-vsr.sh`。按实际安装路径和账号修改。密钥文件 `/etc/vsr.env` 只允许管理员读取，每行一项，至少设置 `VSR_API_KEY`。CPU 主机另加 `DEVICE=cpu`。

```ini
[Unit]
Description=Video Subtitle Remover
After=network.target

[Service]
User=vsr
WorkingDirectory=/srv/vsr
EnvironmentFile=/etc/vsr.env
ExecStart=/bin/bash /srv/serve-vsr.sh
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

服务重启不需要重新安装依赖。更新前先停止提交并等现有任务完成，记录当前提交和本机生成的 `uv.lock`。拉取新版本后按原依赖组重新同步，再重启并核验版本和短片。多台机器需要一致环境时分发同一份经过验证的锁文件，使用 `uv sync --locked` 并保留上述安装参数。

## 什么时候需要改架构

- **多用户、大文件公网传输**。建议让客户端用短期授权直接[分片上传到 R2](https://developers.cloudflare.com/r2/objects/upload-objects/)。API 只接收绑定到本任务的对象标识，GPU 主机读取视频并将结果写回私有桶，客户端通过[短期签名地址](https://developers.cloudflare.com/r2/api/s3/presigned-urls/)下载。需要新增对象存储接入，当前异步接口只接受上传，不能直接提交 R2 链接。
- **按需启动、多机扩缩容**。当前每个工作目录由单个进程持锁，任务保存输入文件的绝对路径。迁移时保持挂载路径和工作目录标识，重启只恢复排队中的任务。不要让多个进程共用同一工作目录。若改为 [Modal GPU Functions](https://modal.com/docs/guide/timeouts) 等按需执行，先将任务状态和媒体存储独立出来，再让一个执行单元处理一个任务。
- **Cloudflare 边缘服务**。可用 Workers 处理鉴权和任务路由。当前 Python、FFmpeg、Paddle 和 CUDA 模型仍在 GPU 主机执行。参考 [Workers 运行限制](https://developers.cloudflare.com/workers/platform/limits/)和 [Containers 实例规格](https://developers.cloudflare.com/containers/platform/limits/)。
