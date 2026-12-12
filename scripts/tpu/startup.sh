#!/bin/bash
# Cloud TPU VM startup script (vm.py fills the @...@ fields).
# Installs fastvideo-tpu with TorchTPU, then serves the jobs API on
# 127.0.0.1:8000 under torchrun (one process per chip). The token is read
# from the VM metadata key `fvtpu-token` (set it with
# `gcloud compute tpus tpu-vm update --metadata fvtpu-token=...`), never
# written into this script.
set -euo pipefail
# Wall-clock backstop: power off at the deadline (delete the node too: vm.py reap).
shutdown -h +@HOURS@ "fvtpu deadline" || true

apt-get update -qq && apt-get install -y -qq ffmpeg git python3-venv google-perftools >/dev/null
install -d -o root /opt/fvtpu
cd /opt/fvtpu
[ -d src ] || git clone --depth 1 --branch @REF@ @REPO@ src
python3 -m venv venv
./venv/bin/pip install -q --upgrade pip
./venv/bin/pip install -q -e "src[tpu]" --extra-index-url https://download.pytorch.org/whl/cpu

MD=http://metadata.google.internal/computeMetadata/v1/instance/attributes
TOKEN=$(curl -sf -H 'Metadata-Flavor: Google' "$MD/fvtpu-token" || true)
if [ ${#TOKEN} -lt 24 ]; then echo "no fvtpu-token metadata (>= 24 chars): not serving"; exit 0; fi
CHIPS=$(ls /dev/vfio 2>/dev/null | grep -c '^[0-9]' || echo 1)
export FVTPU_TOKEN=$TOKEN HF_HOME=/opt/fvtpu/hf FVTPU_OUT=/opt/fvtpu/out
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
WARM=@WARM@
nohup ./venv/bin/torchrun --nproc-per-node "$CHIPS" -m fvtpu.cli serve --host 127.0.0.1 --port 8000 ${WARM:+--warm "$WARM"} \
  > /opt/fvtpu/serve.log 2>&1 &
