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
CANDIDATE_NUM="${CANDIDATE_NUM:-2048}"     # evenly spaced candidates scored by KIS (0 = all patches)
DS_NUM="${DS_NUM:-256}"                    # patches selected by KIS
IS_TEMP="${IS_TEMP:-1.0}"                  # sampling temperature
SIM_W="${SIM_W:-0.5 0.5}"                  # TRS level weights (cell tissue)
LDA_W="${LDA_W:-0.5 0.5}"                  # TDS level weights (cell tissue)
WAVG_W_LDA="${WAVG_W_LDA:-0.2}"            # weight of TDS, i.e. 1 - alpha
TEXT_CTX="${TEXT_CTX:-4}"                  # learnable prompt tokens
W_PROMPT="${W_PROMPT:-1.0}"                # AdaSP loss weight
TOME="${TOME:-1}"                          # knowledge-guided token merging
TOME_RATIO="${TOME_RATIO:-0.2}"            # merge ratio r_m

PROMPT_TAG="${PROMPT_VERSION:+${PROMPT_VERSION#_}_}"
wtag() { local -a w=($1); local IFS=-; echo "${w[*]}"; }
WEIGHT_TAG="sim$(wtag "$SIM_W")_lda$(wtag "$LDA_W")_a${WAVG_W_LDA}"
if [[ "$TOME" == "1" ]]; then TOME_TAG="tome${TOME_RATIO}"; else TOME_TAG="notome"; fi
TEST_NAME="${MODEL_TYPE}_${CONCEPT_LLM}_${PROMPT_TAG}${WEIGHT_TAG}_lr${LR}_cand${CANDIDATE_NUM}_ds${DS_NUM}_temp${IS_TEMP}_ctx${TEXT_CTX}_wp${W_PROMPT}_${TOME_TAG}"

print_config
echo "Model Configuration"
echo "========================================"
echo "  Model:            $MODEL_TYPE"
echo "  Primary Feature:  $PRIMARY_FEATURE"
echo "  Secondary Feature:$SECONDARY_FEATURE"
echo "  Learning Rate:    $LR"
echo "  Max Epochs:       $MAX_EPOCHS"
echo "  Candidates:       $CANDIDATE_NUM"
echo "  DS Num:           $DS_NUM"
echo "  Temperature:      $IS_TEMP"
echo "  TRS weights:      $SIM_W"
echo "  TDS weights:      $LDA_W  (wavg_w_lda: $WAVG_W_LDA)"
echo "  Text CTX:         $TEXT_CTX"
echo "  W_PROMPT:         $W_PROMPT"
echo "  ToMe:             $TOME  (ratio: $TOME_RATIO)"
echo "  Concepts Path:    $CONCEPTS_PATH"
echo "  Test Name:        $TEST_NAME"
echo "========================================"

EXTRA_ARGS=()
if [[ "$TOME" == "1" ]]; then
    EXTRA_ARGS+=(--tome --tome_ratio "$TOME_RATIO")
else
    EXTRA_ARGS+=(--no-tome)
fi
if [[ -n "${ENCODER_REVISION:-}" ]]; then
    EXTRA_ARGS+=(--encoder_revision "$ENCODER_REVISION")
fi
if [[ -n "${K_START:-}" ]]; then
    EXTRA_ARGS+=(--k_start "$K_START")
fi
if [[ -n "${K_END:-}" ]]; then
    EXTRA_ARGS+=(--k_end "$K_END")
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
    --candidate_num "$CANDIDATE_NUM" \
    --ds_num "$DS_NUM" \
    --sim_weights $SIM_W \
    --lda_weights $LDA_W \
    --wavg_w_lda "$WAVG_W_LDA" \
    --is_temp "$IS_TEMP" \
    --w_prompt "$W_PROMPT" \
    --len_learnable_prompt "$TEXT_CTX" \
    --concepts_path "$CONCEPTS_PATH" \
    --feat_dim "$FEAT_DIM" \
    "${EXTRA_ARGS[@]}"
