#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1
#SBATCH --output=lora-search-%j.out

set -euo pipefail

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME="${HOME}/Assignments/nlp-group-project"
cd "${PROJECT_HOME}"
source .venv/bin/activate

MODEL_NAME="qwen-1.5b-instruct"
FOLD=0

# Hyperparameters: provided via sbatch arguments
LORA_R=${1:-8}
LORA_ALPHA=${2:-16}
LEARNING_RATE=${3:-2e-4}

INPUT_PATH="part3/data/cross_validation_sets.pkl"
EXPERIMENT="r${LORA_R}_a${LORA_ALPHA}_lr${LEARNING_RATE}"
OUTPUT_DIR="part3/lora-search/${EXPERIMENT}"

mkdir -p "${OUTPUT_DIR}"

echo "Starting LoRA hyperparameter experiment"
echo "Model: ${MODEL_NAME}"
echo "Fold: ${FOLD}"
echo "Rank: ${LORA_R}"
echo "Alpha: ${LORA_ALPHA}"
echo "Learning rate: ${LEARNING_RATE}"
echo "Output directory: ${OUTPUT_DIR}"

# Fine-tuning
python part3/utils/fine_tuning_search.py \
  --model_name "${MODEL_NAME}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --learning_rate "${LEARNING_RATE}"

date '+[%H:%M:%S-%d/%m/%y]'
