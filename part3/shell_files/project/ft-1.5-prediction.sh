#!/bin/bash
#SBATCH --job-name=qwen15b-ft-predict
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1

set -euo pipefail

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME="${HOME}/Assignments/nlp-group-project"
VENV_PATH="${HOME}/Assignments/nlp-project1/.venv"
cd "${PROJECT_HOME}"
source "${VENV_PATH}/bin/activate"

MODEL_NAME="qwen-1.5b-instruct-ft-lora"
FOLD=0
INPUT_PATH="part3/data/cross_validation_sets.pkl"
ADAPTER_PATH="part3/lora-models"
OUTPUT_PATH="part3/predictions/my-qwen-1.5b-lora"


test -f "${INPUT_PATH}" || { echo "Missing dataset: ${INPUT_PATH}" >&2; exit 1; }
test -f "${ADAPTER_PATH}/qwen-1.5b-instruct-fold-${FOLD}/lora-adapter/adapter_config.json" || {
  echo "Missing Fold ${FOLD} LoRA adapter under ${ADAPTER_PATH}" >&2
  exit 1
}

mkdir -p "${OUTPUT_PATH}"
echo "Generating predictions: ${MODEL_NAME}, fold ${FOLD}"
python part3/utils/generate.py \
  --instruction_type "0-shot" \
  --model_name "${MODEL_NAME}" \
  --fold "${FOLD}" \
  --input_path "${INPUT_PATH}" \
  --output_path "${OUTPUT_PATH}" \
  --adapter_path "${ADAPTER_PATH}" \
  --batch_size 8 \
  --max_new_tokens 16

date '+[%H:%M:%S-%d/%m/%y]'