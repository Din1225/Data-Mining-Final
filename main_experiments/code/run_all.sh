#!/usr/bin/env bash
# 程式用途：從頭重現第 2 部分（主實驗、ensemble、超參數、消融）的所有數字、表格、圖與預測檔。
# 前置條件：已在 dm-final（或同版本套件的）環境執行過夥伴的 `python scripts/reproduce.py core`，
#           也就是 data/processed/messages.tsv.gz 與 results/ 都已存在（驗證步驟要比對夥伴的結果）。
# 主要流程：
#   1. layer1：5 種文字模型各跑巢狀 CV（外層 5 折 + final 分區），已完成的分區會跳過，可中斷續跑
#      （gbm 最久：6 個分區同時跑、每個 2 執行緒，約 1.5 小時；其他模型合計約 20 分鐘）
#   2. layer2 --check：確認 lr_check 的每折指標和夥伴 results/fold_metrics.tsv 完全相同
#   3. layer2：CV 上的主實驗、ensemble、消融 → results/main_exp/cv/
#   4. layer2 --final：用整個 train fit，dev / test 各算一次 → results/main_exp/final/
#      （同時確認 lr_check 的 dev / test 結果和夥伴完全相同）
#   5. timing：單執行緒量訓練與預測成本 → results/main_exp/timing.json
#   6. tables / predictions：輸出 main_experiments/ 的表格、圖與預測檔
# 用法：bash main_experiments/code/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."  # 這個檔案在 main_experiments/code/，回到 repo 根目錄再執行
PY=${PYTHON:-python}

for model in lr_check nb svm lr; do
  "$PY" main_experiments/code/layer1.py --model "$model" --jobs 6 --threads 4
done
"$PY" main_experiments/code/layer1.py --model gbm --jobs 6 --threads 2
"$PY" main_experiments/code/layer2.py --models lr_check --check
"$PY" main_experiments/code/layer2.py --models lr_check lr nb svm gbm --tag cv
"$PY" main_experiments/code/layer2.py --models lr_check lr nb svm gbm --final
"$PY" main_experiments/code/timing.py
"$PY" main_experiments/code/tables.py
"$PY" main_experiments/code/predictions.py
echo "MAIN_EXPERIMENTS_DONE"
