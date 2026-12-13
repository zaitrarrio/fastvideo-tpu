#!/bin/bash
# A TPU test round (vm.py create --script round.sh fills the @...@ fields).
# Installs fastvideo-tpu at @REF@ on a uv-managed Python 3.13 (the TPU image's
# 3.10 cannot take diffusers 0.43.0), runs scripts/tpu/checks.py, then each
# model in @MODELS@ on real weights, and uploads every log, timing and clip to
# @RUN@ as it goes. Ends by deleting its own node; the deadline powers it off
# whatever happens.
set -uo pipefail
shutdown -h +@HOURS@ "fvtpu deadline" || true
RUN=@RUN@
W=/opt/fvtpu; mkdir -p $W/out; cd $W
LOG=$W/round.log
up() { gcloud storage cp -q "$@" >/dev/null 2>&1 || true; }
step() {  # step NAME CMD...: run, time, log, upload the log
  local name=$1; shift
  echo "===== $name: $* " >>$LOG
  local t0=$(date +%s)
  "$@" >>$LOG 2>&1; local rc=$?
  echo "[$name exit $rc, $(( $(date +%s) - t0 )) s]" >>$LOG
  echo "$name $rc $(( $(date +%s) - t0 ))" >>$W/steps.txt
  up $LOG $W/steps.txt $RUN/
  return $rc
}
finish() {  # record why, upload, delete this node (its service account may); the deadline is the backstop
  echo "$1 $(date -u +%FT%TZ)" >$W/done.txt; up $W/done.txt $LOG $RUN/
  local MD=http://metadata.google.internal/computeMetadata/v1 NAME ZONE
  NAME=$(curl -sf -H 'Metadata-Flavor: Google' $MD/instance/attributes/fvtpu-node || true)
  ZONE=$(curl -sf -H 'Metadata-Flavor: Google' $MD/instance/attributes/fvtpu-zone || true)
  [ -n "$NAME" ] && gcloud compute tpus tpu-vm delete "$NAME" --zone "$ZONE" --quiet --async >>$LOG 2>&1; up $LOG $RUN/
  exit 0
}
echo "alive $(date -u +%FT%TZ) $(hostname)" >$W/alive.txt; up $W/alive.txt $RUN/
( while sleep 60; do up $LOG $RUN/; done ) &  # the log mid-step, every minute

step system bash -c 'uname -a; nproc; free -g | head -2; df -h / | tail -1; ls /dev/vfio /dev/accel* 2>/dev/null'
step apt bash -c 'apt-get update -qq && apt-get install -y -qq ffmpeg git google-perftools >/dev/null'
step clone git clone --depth 1 --branch @REF@ @REPO@ src || finish "clone failed"
step uv bash -c 'python3 -m pip install -q uv && python3 -m uv python install 3.13 && python3 -m uv venv -p 3.13 venv' || finish "python setup failed"
step install bash -c "python3 -m uv pip install --python $W/venv/bin/python -e 'src[tpu,test]' --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu && python3 -m uv pip list --python $W/venv/bin/python | grep -iE '^(torch|torch.tpu|jax|jaxlib|libtpu|diffusers|transformers) '" || finish "install failed"
PY=$W/venv/bin/python
# A Hugging Face token for gated repos, if the node was given one (vm.py --hf-token-file); never logged.
HF_TOKEN=$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/fvtpu-hf-token || true)
[ -n "$HF_TOKEN" ] && export HF_TOKEN && echo "hf token: from metadata" >>$LOG || unset HF_TOKEN
# The boot disk is ~97 GB; MiniMax-H3's T2VA weights alone are ~144 GB. On a
# host with RAM to spare (a v6e-8 has 1.4 TB) the weight caches go to a tmpfs.
MEM_GB=$(free -g | awk '/^Mem:/ {print $2}'); CACHE=$W
if [ "$MEM_GB" -ge 600 ]; then mkdir -p $W/ram && mount -t tmpfs -o size=$((MEM_GB / 3))g tmpfs $W/ram && CACHE=$W/ram && echo "weight caches on a $((MEM_GB / 3)) GB tmpfs" >>$LOG; fi
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 HF_HOME=$CACHE/hf HF_HUB_ENABLE_HF_TRANSFER=0 FVTPU_CONVERT_CACHE=$CACHE/convert PYTHONUNBUFFERED=1
# Hub trees mirrored into GCS (vm.py --mirror; gated repos without a token): copied
# next to the caches; FVTPU_WEIGHTS serves a repo from there when its folder exists.
MIRRORS=$(curl -sf -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/fvtpu-mirrors || true)
if [ -n "$MIRRORS" ]; then
  mkdir -p $CACHE/local; export FVTPU_WEIGHTS=$CACHE/local
  for m in $MIRRORS; do step "mirror-${m##*/}" gcloud storage cp -r -q "$m" $CACHE/local/; done
fi
step pytest env -u FVTPU_WEIGHTS $PY -m pytest -q src/tests -p no:warnings
step checks bash -c "$PY src/scripts/tpu/checks.py | tee $W/checks.jsonl"
up $W/checks.jsonl $RUN/
grep -q '"check": "device", "ok": true' $W/checks.jsonl || finish "no TPU device: generations skipped"
grep -q '"check": "splash", "ok": true' $W/checks.jsonl || echo "splash check failed (generations use SDPA unless FVTPU_SPLASH=1)" >>$LOG

CHIPS=$(ls /dev/vfio 2>/dev/null | grep -c '^[0-9]'); [ "${CHIPS:-0}" -ge 1 ] || CHIPS=1
# torch_tpu's process group reads the slice's addresses and topology from
# variables it prints (VAR="..." lines, no `export`); exported before torchrun spawns.
[ "$CHIPS" -gt 1 ] && { set -a; eval "$($PY -m torch.tpu.distributed)"; set +a; echo "launch env: TORCH_TPU_TOPOLOGY=${TORCH_TPU_TOPOLOGY:-unset} WORLD_SIZE=${WORLD_SIZE:-unset}" >>$LOG; }
GEN="$PY -m fvtpu.cli generate"; [ "$CHIPS" -gt 1 ] && GEN="$W/venv/bin/torchrun --nproc-per-node $CHIPS -m fvtpu.cli generate"  # one process per chip
echo "chips: $CHIPS ($GEN)" >>$LOG
revisions() {  # the Hub commits used so far, kept across cache prunes
  for d in $HF_HOME/hub/models--*/snapshots/*/; do [ -d "$d" ] || continue; r=${d%/}; n=${r%/snapshots/*}; echo "${n##*/models--} ${r##*/}"; done | sed 's/--/\//' >> $W/revisions.txt
  sort -u -o $W/revisions.txt $W/revisions.txt; up $W/revisions.txt $RUN/
}
prune() {  # drop the weight caches when under 60 GB is free where they live
  [ "$(df --output=avail -BG $CACHE | tail -1 | tr -dc 0-9)" -lt 60 ] && { echo "pruning caches: $(df -h $CACHE | tail -1)" >>$LOG; rm -rf $HF_HOME/hub $FVTPU_CONVERT_CACHE; }
}
PROMPT="A red fox trots through fresh snow in a birch forest at dawn, soft golden light, the camera tracking beside it."
for spec in @MODELS@; do  # MODEL[:FRAMES[:WxH[:VAR=V,VAR=V]]]
  IFS=: read -r m f wh envs <<<"$spec"
  tag=$m; envargs=()
  [ -n "$envs" ] && { IFS=, read -ra envargs <<<"$envs"; tag="$m-$(echo "$envs" | tr ',=' '--' | tr 'A-Z' 'a-z')"; }
  args=(--model "$m" --prompt "$PROMPT" --seed 7 --repeat 2 --out $W/out --name "$tag")
  [ -n "$f" ] && args+=(--frames "$f")
  [ -n "$wh" ] && args+=(--width "${wh%x*}" --height "${wh#*x}")
  # FV_TASK / FV_FIRST / FV_LAST / FV_REF / FV_AUDIO become CLI inputs (files
  # from src/scripts/tpu/assets); every other VAR=V is the job's environment.
  envs2=()
  for kv in "${envargs[@]}"; do
    k=${kv%%=*}; v=${kv#*=}; a=$W/src/scripts/tpu/assets/$v
    case $k in
      FV_TASK) args+=(--task "$v") ;;
      FV_FIRST) args+=(--first-image "$a") ;;
      FV_LAST) args+=(--last-image "$a") ;;
      FV_REF) args+=(--reference "$a") ;;
      FV_AUDIO) args+=(--audio "$a") ;;
      *) envs2+=("$kv") ;;
    esac
  done
  envargs=("${envs2[@]}")
  g=$GEN; [[ " ${envargs[*]} " == *" FVTPU_PARALLEL=none "* ]] && g="env -u WORLD_SIZE -u NODE_RANK $PY -m fvtpu.cli generate"  # one process, one chip (a v5p chip holds any model)
  # A rank that fails while the others wait in a collective hangs the job: cap it.
  step "gen-$tag" timeout -k 60 ${GEN_TIMEOUT_S:-1800} env "${envargs[@]}" bash -c "$g ${args[*]@Q} > $W/out/$tag.json"
  up $W/out/$tag.json $RUN/out/
  find $W/out -name '*.mp4' -newer $W/alive.txt -path "*/$tag-[0-9]*/*" -exec gcloud storage cp -q {} $RUN/out/$tag/ \; 2>/dev/null
  revisions; prune
done
finish "round complete"
