#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_DIR"
source "${SCRIPT_DIR}/tasks.conf"

TASK_NAME="${1:-BRCA_ER}"
PRIMARY_FEATURE="${2:-conch_v15}"
SECONDARY_FEATURE="${3:-conch_v1}"
CONCEPT_LLM="${4:-gpt54}"
PROMPT_VERSION="${PROMPT_VERSION:-_v2}"

load_task "$TASK_NAME"
build_feature_paths "$PRIMARY_FEATURE" "$SECONDARY_FEATURE"
build_concepts_path "$CONCEPT_LLM"

MODEL_TYPE="pathsculpt_titan"
LR="${CUSTOM_LR:-2e-4}"
MAX_EPOCHS="${CUSTOM_EPOCHS:-10}"
DS_NUM="${DS_NUM:-256}"
IS_TEMP="${IS_TEMP:-1.0}"
TEXT_CTX="${TEXT_CTX:-2}"
W_PROMPT="${W_PROMPT:-1.0}"
TOME="${TOME:-0}"
TOME_RATIO="${TOME_RATIO:-0.2}"

PROMPT_TAG="${PROMPT_VERSION:+${PROMPT_VERSION#_}_}"
if [[ "$TOME" == "1" ]]; then
    TEST_NAME="${MODEL_TYPE}_${CONCEPT_LLM}_${PROMPT_TAG}lr${LR}_ds${DS_NUM}_temp${IS_TEMP}_ctx${TEXT_CTX}_wp${W_PROMPT}_tome${TOME_RATIO}"
else
    TEST_NAME="${MODEL_TYPE}_${CONCEPT_LLM}_${PROMPT_TAG}lr${LR}_ds${DS_NUM}_temp${IS_TEMP}_ctx${TEXT_CTX}_wp${W_PROMPT}_notome"
fi

print_config
echo "Model Configuration"
echo "========================================"
echo "  Model:            $MODEL_TYPE"
echo "  Primary Feature:  $PRIMARY_FEATURE"
echo "  Secondary Feature:$SECONDARY_FEATURE"
echo "  Learning Rate:    $LR"
echo "  Max Epochs:       $MAX_EPOCHS"
echo "  DS Num:           $DS_NUM"
echo "  Temperature:      $IS_TEMP"
echo "  Text CTX:         $TEXT_CTX"
echo "  W_PROMPT:         $W_PROMPT"
echo "  ToMe:             $TOME  (ratio: $TOME_RATIO)"
echo "  Concepts Path:    $CONCEPTS_PATH"
echo "  Test Name:        $TEST_NAME"
echo "========================================"

EXTRA_ARGS=()
if [[ "$TOME" == "1" ]]; then
    EXTRA_ARGS+=(--tome --tome_ratio "$TOME_RATIO")
fi
if [[ -n "${ENCODER_NAME:-}" ]]; then
    EXTRA_ARGS+=(--encoder_name "$ENCODER_NAME")
fi
if [[ -n "${CONCH_CHECKPOINT:-}" ]]; then
    EXTRA_ARGS+=(--conch_checkpoint "$CONCH_CHECKPOINT")
fi
if [[ -n "${EXTERNAL_SPLIT_DIR:-}" ]]; then
    EXTRA_ARGS+=(--external_split_dir "$EXTERNAL_SPLIT_DIR")
fi
if [[ -n "${OVERWRITE:-}" ]]; then
    EXTRA_ARGS+=(--overwrite)
fi

python train.py \
    --early_stopping \
    --drop_out \
    --lr "$LR" \
    --k "${K_FOLDS:-10}" \
    --label_frac 1 \
    --label_num 0 \
    --weighted_sample \
    --bag_loss ce \
    --task "$TASK" \
    --log_data \
    --data_root_dir "$DATA_ROOT_DIR" \
    --data_root_dir2 "$DATA_ROOT_DIR2" \
    --external_data_root_dir "$EXTERNAL_DATA_ROOT_DIR" \
    --external_data_root_dir2 "$EXTERNAL_DATA_ROOT_DIR2" \
    --exp_code "$EXP_CODE" \
    --model_type "$MODEL_TYPE" \
    --test_name "$TEST_NAME" \
    --split_suffix_all "$SPLIT_SUFFIX" \
    --max_epochs "$MAX_EPOCHS" \
    --ds_num "$DS_NUM" \
    --is_temp "$IS_TEMP" \
    --w_prompt "$W_PROMPT" \
    --len_learnable_prompt "$TEXT_CTX" \
    --concepts_path "$CONCEPTS_PATH" \
    --feat_dim "$FEAT_DIM" \
    "${EXTRA_ARGS[@]}"
