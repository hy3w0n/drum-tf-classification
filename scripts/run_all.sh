#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
DATA="${1:?usage: bash scripts/run_all.sh DATASET_DIR [main] [controls] [scratch]}"
DATA="${DATA%/}"
shift
STAGES="${*:-main controls scratch}"
SPLIT="$DATA/meta/split.json"
SEEDS="${SEEDS:-0 1 2 3 4}"
DEVICE="${DEVICE:-auto}"
WORKERS="${WORKERS:-4}"
mkdir -p results/logs

run () {
  local label="$1" model="$2" tf="$3" seed="$4" extra="${5:-}"
  local tag="${model}_${tf}${extra:+_scratch}"
  local dir="results/${label}/${tag}_seed${seed}"
  [ -f "$dir/run.json" ] && return 0
  echo "$(date +%T) ${label} ${tag} seed ${seed}"
  python3 -u run.py --model "$model" --label-mode "$label" --transform "$tf" --seed "$seed" $extra \
    --base-dir "$DATA" --split-file "$SPLIT" --save-dir "$dir" \
    --device "$DEVICE" --workers "$WORKERS" \
    >> "results/logs/${label}_${tag}_seed${seed}.log" 2>&1 || echo "  failed"
}

for stage in $STAGES; do
  for label in single multi; do
    case "$stage" in
      main)
        for model in swinb vit resnet unet; do
          for tf in stft cwt cqt; do
            for seed in $SEEDS; do run "$label" "$model" "$tf" "$seed"; done
          done
        done ;;
      controls)
        for tf in mel cwtlog stft_hipool cqt_short stft512 stft_band stft_reflect; do
          for seed in $SEEDS; do run "$label" vit "$tf" "$seed"; done
        done ;;
      scratch)
        for seed in $SEEDS; do run "$label" resnet stft "$seed" --no-pretrained; done ;;
      *)
        echo "unknown stage: $stage"; exit 1 ;;
    esac
  done
done
