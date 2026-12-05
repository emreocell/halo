#!/usr/bin/env bash
# Ubuntu Hopper VM bootstrap. Run again after any required reboot or group refresh.
set -euo pipefail

if [[ $# != 1 || $1 != /* || $1 == / ]]; then
    printf 'Usage: bash docs_over_priors/brev/setup.sh /absolute/dedicated/work-dir\n' >&2
    exit 2
fi
work_dir=$1
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)

# shellcheck disable=SC1091
source /etc/os-release
if [[ $ID != ubuntu || $(uname -m) != x86_64 ]]; then
    printf 'Use an x86_64 Ubuntu Brev VM with a Hopper GPU.\n' >&2
    exit 2
fi

sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg python3 python3-yaml

# WhiteHalo 1.3.0 requires the R580 driver family or newer for its CUDA 13 image.
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | sort -u || true)
driver_major=${driver%%.*}
if ! [[ $driver_major =~ ^[0-9]+$ ]] || (( driver_major < 580 )); then
    sudo apt-get install -y "linux-headers-$(uname -r)" nvidia-driver-580-server-open
    printf 'The driver was installed. Reboot the VM and repeat setup.\n' >&2
    exit 1
fi

compute_caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
if ! grep -qx '9\.0' <<< "$compute_caps"; then
    printf 'The pinned Halo Hopper image requires a compute capability 9.0 GPU.\n' >&2
    exit 1
fi
if ! command -v docker >/dev/null; then
    sudo apt-get install -y --no-install-recommends docker.io
fi
sudo systemctl enable --now docker
if ! command -v nvidia-ctk >/dev/null; then
    toolkit_url=https://nvidia.github.io/libnvidia-container
    toolkit_key=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL "$toolkit_url/gpgkey" | sudo gpg --batch --yes --dearmor -o "$toolkit_key"
    curl -fsSL "$toolkit_url/stable/deb/nvidia-container-toolkit.list" |
        sed "s#deb https://#deb [signed-by=$toolkit_key] https://#g" |
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends nvidia-container-toolkit
fi
if ! sudo docker info --format '{{json .Runtimes}}' | grep -q '"nvidia"'; then
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
fi
if ! docker info --format '{{.ServerVersion}}' >/dev/null 2>&1; then
    printf 'Docker is ready. Add your VM user with `sudo usermod -aG docker "$USER"`, reconnect, and repeat setup.\n' >&2
    exit 1
fi

mkdir -p -- "$work_dir"
work_dir=$(realpath -- "$work_dir")
if [[ $work_dir == / ]]; then
    printf 'Choose a dedicated work directory.\n' >&2
    exit 2
fi
mkdir -p -- "$work_dir"/{data,inputs,checkpoints,configs,outputs,models,hf/datasets,tmp,logs,merged,vllm_cache}
docker_root=$(docker info --format '{{.DockerRootDir}}')
sudo df -h -- "$docker_root" "$work_dir"

require_scratch_space() {
    local free_bytes
    free_bytes=$(df -B1 --output=avail -- "$work_dir" | tail -n 1)
    if (( free_bytes < 50 * 1024 ** 3 )); then
        printf 'Training needs at least 50 GiB free on the scratch filesystem after image pulls.\n' >&2
        exit 1
    fi
}

require_scratch_space
cd -- "$repo_root"
image_pins=$(python3 -m docs_over_priors.brev.images)
while IFS= read -r image; do
    docker pull "$image"
    docker image inspect --format '{{json .RepoDigests}}' "$image"
    docker run --rm --gpus all --entrypoint nvidia-smi "$image" -L
done <<< "$image_pins"
require_scratch_space
printf 'Brev paths ready under %s\n' "$work_dir"
