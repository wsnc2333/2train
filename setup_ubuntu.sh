#!/usr/bin/env bash
# 用法：bash setup_ubuntu.sh --download
set -Eeuo pipefail
trap 'printf "\n配置失败（第 %s 行），请查看上方错误；修复后可重新运行。\n" "$LINENO" >&2' ERR
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
DOWNLOAD=0
CPU_ONLY=0
for argument in "$@"; do
    case "$argument" in
        --download) DOWNLOAD=1 ;;
        --cpu) CPU_ONLY=1 ;;
        -h|--help)
            printf '%s\n' '用法：bash setup_ubuntu.sh [--download] [--cpu]' \
                '默认配置 NVIDIA GPU；--cpu 显式选择 CPU。' \
                '--download 下载并检查 Food-11，不开始正式训练。' \
                '可用 PYTHON_BIN=/usr/bin/python3.11 指定 Python 3.10–3.13。'
            exit 0 ;;
        *) printf '未知参数：%s\n' "$argument" >&2; exit 2 ;;
    esac
done
fail() { printf '错误：%s\n' "$*" >&2; exit 1; }
[[ "$(uname -s)" == Linux ]] || fail '此脚本只能在 Ubuntu 服务器运行。'
[[ -f /etc/os-release ]] || fail '无法识别系统。'
source /etc/os-release
[[ "${ID:-}" == ubuntu ]] || fail '当前只支持 Ubuntu。'
[[ "$(uname -m)" == x86_64 ]] || fail '此安装方案只支持 x86_64。'
printf '系统：%s，架构：%s\n' "$PRETTY_NAME" "$(uname -m)"
df -h "$PROJECT_DIR"

apt_install() {
    # 仅补齐 Python / venv 等组件，不升级操作系统或显卡驱动。
    local elevation=()
    if [[ "$EUID" -ne 0 ]]; then
        command -v sudo >/dev/null || fail "缺少 sudo，请管理员安装：$*"
        elevation=(sudo)
    fi
    "${elevation[@]}" apt-get update
    "${elevation[@]}" apt-get install -y "$@"
}
BACKEND=cpu
if [[ "$CPU_ONLY" -eq 0 ]]; then
    command -v nvidia-smi >/dev/null || fail '没有 nvidia-smi，请检查 GPU 分配；仅用 CPU 时加 --cpu。'
    GPU_INFO="$(nvidia-smi)" || fail 'NVIDIA 驱动不可用，请联系服务器管理员。'
    printf '%s\n' "$GPU_INFO"
    # 这是驱动支持的 CUDA 上限，不是已安装的 CUDA Toolkit。
    CUDA_MAX="$(printf '%s\n' "$GPU_INFO" | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
    [[ -n "$CUDA_MAX" ]] || fail '无法读取驱动支持的 CUDA 版本。'
    if dpkg --compare-versions "$CUDA_MAX" ge 12.8; then
        BACKEND=cu128
    elif dpkg --compare-versions "$CUDA_MAX" ge 11.8; then
        BACKEND=cu118
    else
        fail '此自动方案要求驱动显示 CUDA >= 11.8，请管理员检查驱动；仅用 CPU 时加 --cpu。'
    fi
fi
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
if ! command -v "$PYTHON_BIN" >/dev/null; then
    [[ "$PYTHON_BIN" == /usr/bin/python3 ]] || fail "找不到指定的 Python：$PYTHON_BIN"
    apt_install python3 python3-venv ca-certificates
fi
"$PYTHON_BIN" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13), "需要 Python 3.10–3.13，请通过 PYTHON_BIN 指定"'
if [[ ! -e .venv ]]; then
    if ! "$PYTHON_BIN" -c 'import venv, ensurepip' >/dev/null 2>&1; then
        PY_MINOR="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
        apt_install "python${PY_MINOR}-venv" ca-certificates
    fi
    "$PYTHON_BIN" -m venv .venv
fi
[[ -x .venv/bin/python ]] || fail '.venv 不是有效的 Linux 虚拟环境，请检查该目录；不要从 Windows 复制虚拟环境。'
PYTHON="$PROJECT_DIR/.venv/bin/python"
"$PYTHON" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13), "已有 .venv 的 Python 版本不受支持"'
"$PYTHON" -m pip install --upgrade pip
printf '\n安装 PyTorch 2.7.1 / torchvision 0.22.1，后端：%s\n' "$BACKEND"
# 固定本地版本后缀，避免已有 CPU 版被误当成 CUDA 版。
"$PYTHON" -m pip install "torch==2.7.1+$BACKEND" "torchvision==0.22.1+$BACKEND" \
    --index-url "https://download.pytorch.org/whl/$BACKEND"
"$PYTHON" -m pip install -r requirements-ubuntu.txt
"$PYTHON" -m pip check
"$PYTHON" - "$BACKEND" <<'PY'
import sys
import tempfile
from pathlib import Path
import torch
import torchvision
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from torch.utils.tensorboard import SummaryWriter
from torchvision.io import decode_image
from script.model import FoodResNet18
from script.train_transform import train_transform

backend = sys.argv[1]
if backend != "cpu" and not torch.cuda.is_available():
    raise SystemExit("GPU 检测失败：检查 GPU 分配、驱动和 CUDA_VISIBLE_DEVICES；不会静默改用 CPU。")
device = torch.device("cpu" if backend == "cpu" else "cuda")
print(f"Python: {sys.version.split()[0]}, torch: {torch.__version__}, torchvision: {torchvision.__version__}")
print(f"设备: {device}, PyTorch CUDA runtime: {torch.version.cuda}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
with tempfile.TemporaryDirectory() as temporary:
    picture = Path(temporary) / "sample.jpg"
    Image.new("RGB", (256, 256), (120, 80, 40)).save(picture)
    sample = train_transform(decode_image(str(picture), mode="RGB"))
    images = torch.stack([sample, sample]).to(device)
    model = FoodResNet18().to(device).train()
    output = model(images)
    assert output.shape == (2, 11), output.shape
    loss = torch.nn.functional.cross_entropy(output, torch.tensor([0, 1], device=device))
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert torch.isfinite(loss).item(), "损失异常"
    with SummaryWriter(str(Path(temporary) / "events")) as writer:
        writer.add_scalar("check/loss", loss.item(), 0)
print("PASS：JPEG 解码、数据增强、模型前向/反向、TensorBoard 写入。")
PY
mkdir -p tmp
"$PYTHON" -m pip freeze > tmp/ubuntu-environment.txt
if [[ "$DOWNLOAD" -eq 1 ]]; then
    "$PYTHON" download_food11.py
fi
printf '\n环境配置完成。后续在项目根目录运行：\n'
printf '%s\n' 'source .venv/bin/activate' 'python script/train.py --smoke-test' 'python script/train.py'
