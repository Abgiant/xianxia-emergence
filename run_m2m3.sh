#!/usr/bin/env bash
# D-034..D-039：声纹/廉价发声/无收益封顶/可继承古法
# M2 三跑（K=8）→ 迁移 → M3
set -u
cd "$(dirname "$0")"
mkdir -p logs runs
for s in 1 2 3; do
  python3 -m sim run --config configs/m2_cradle.yaml --seed $s --ticks 20000 \
      --out runs/m2d_s$s > logs/m2d_s$s.log 2>&1 &
done
wait
python3 -m tools.migrate runs/m2d_s1/final_20000.json.gz --config configs/m3_dahuang.yaml \
    --out runs/m3d_boot.json.gz --copies 5 --seed 7 > logs/m3d_boot.log 2>&1
python3 -m sim run --config configs/m3_dahuang.yaml --seed 7 --ticks 6000 \
    --resume runs/m3d_boot.json.gz --out runs/m3d > logs/m3d.log 2>&1
echo ALL_DONE
