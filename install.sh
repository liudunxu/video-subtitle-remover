#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null; then
    echo '请先安装 uv 并加入 PATH，见 https://docs.astral.sh/uv/getting-started/installation/' >&2
    exit 1
fi
if ! command -v git >/dev/null; then
    echo '请先安装 Git，见 https://git-scm.com/downloads' >&2
    exit 1
fi
if [[ -n "${BASH_SOURCE[0]:-}" && -f "$(dirname "${BASH_SOURCE[0]}")/backend/setup_runtime.py" ]]; then
    cd "$(dirname "${BASH_SOURCE[0]}")"
else
    if [[ -e vsr || -L vsr ]]; then
        echo '当前目录已有 vsr。请进入原仓库执行 bash install.sh 或换一个目录。' >&2
        exit 1
    fi
    git clone --depth 1 --filter=blob:none --no-checkout https://github.com/liudunxu/video-subtitle-remover.git vsr
    cd vsr
    git sparse-checkout set --no-cone '/*' '!/backend/models/' '!/backend/ffmpeg/' '!/design/' '!/test/'
    git checkout
fi

unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
exec uv run --no-project --python 3.12 -m backend.cli install "$@"
