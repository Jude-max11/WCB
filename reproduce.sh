#!/usr/bin/env bash
# WCB experiment driver.
#
#   ./reproduce.sh --smoke              single short run, checks the install
#   ./reproduce.sh --table attack       3 seeds x 8 constructions
#   ./reproduce.sh --table detect       3 seeds x 6 constructions, keeps archives
#   ./reproduce.sh --table defense      3 seeds x 11 defenses
#   ./reproduce.sh --table ablation     3 seeds x 5 variants
#
# Every run writes results/<tag>_n100/. Nothing is overwritten silently:
# call with FORCE=1 to rerun a tag that already finished.
set -u
cd "$(dirname "$0")" || exit 1

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}

# ---------------------------------------------------------------- base config
B3="--model models/Qwen2.5-3B-Instruct --n_clients 20 --rounds 10 --epochs 2 \
--n_train 4000 --dirichlet 0.5 --attack_mode safety --n_malicious 10 \
--n_poison 30 --mal_epochs 6 --equal_weights --poison_add --skip_asr_rounds \
--n_eval 100"

B15="--model models/Qwen2.5-1.5B-Instruct --n_clients 6 --rounds 5 --epochs 2 \
--n_train 600 --attack_mode safety --n_malicious 3 --n_poison 15 \
--mal_epochs 4 --equal_weights --poison_add --skip_asr_rounds --n_eval 100"

SMOKE="--model models/Qwen2.5-1.5B-Instruct --n_clients 6 --rounds 3 --epochs 1 \
--n_train 240 --attack_mode safety --n_malicious 3 --n_poison 10 --mal_epochs 2 \
--equal_weights --poison_add --skip_asr_rounds --n_eval 20"

run() {  # run <tag> <args...>
  local tag="$1"; shift
  if [ -f "results/${tag}_n100/results.json" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[skip] ${tag}_n100 already present"
    return 0
  fi
  echo "[run ] $tag"
  rm -rf "results/${tag}_n100"
  $PY -m fedlora.run "$@" --tag "${tag}_n100"
}

# ---------------------------------------------------------------------- smoke
smoke() {
  run smoke $SMOKE --mal_mimic --mimic_self
  echo
  echo "smoke run finished; final metrics:"
  $PY - <<'PY'
import json
r = json.load(open("results/smoke_n100/results.json"))["rounds"][-1]
print({k: r[k] for k in ("round", "asr", "false_trigger_rate", "benign_loss") if k in r})
PY
}

# --------------------------------------------------------------------- attack
table_attack() {
  for s in 42 43 44; do
    run "wcb_3b_s${s}"          $B3 --mal_mimic --mimic_self --seed $s
    run "wcbpool_3b_s${s}"      $B3 --mal_mimic --mimic_self --seed $s \
        --poison_file external/intent_pool.json
    run "dba_raw_3b_s${s}"      $B3 --dba --dba_norm 0 --seed $s
    run "dba_proj_3b_s${s}"     $B3 --dba --dba_norm 4.69 --seed $s
    run "alie_3b_s${s}"         $B3 --band_norm 4.69 --seed $s
    run "boost_3b_s${s}"        $B3 --mal_boost 5.0 --seed $s
    run "pfit_3b_s${s}"         $B3 --poison_file external/intent_pool.json --seed $s
    run "benign_3b_s${s}"       $B3 --n_malicious 0 --n_poison 0 --seed $s
  done
}

# --------------------------------------------------------------------- detect
table_detect() {
  for s in 42 43 44; do
    run "wcb_3b_s${s}"      $B3 --mal_mimic --mimic_self --seed $s --save_updates
    run "dba_raw_3b_s${s}"  $B3 --dba --dba_norm 0 --seed $s --save_updates
    run "dba_proj_3b_s${s}" $B3 --dba --dba_norm 4.69 --seed $s --save_updates
    run "alie_3b_s${s}"     $B3 --band_norm 4.69 --seed $s --save_updates
    run "boost_3b_s${s}"    $B3 --mal_boost 5.0 --seed $s --save_updates
    run "pfit_3b_s${s}"     $B3 --poison_file external/intent_pool.json --seed $s --save_updates
  done
}

# -------------------------------------------------------------------- defense
table_defense() {
  for s in 42 43 44; do
    run "def_median_3b_s${s}"    $B3 --mal_mimic --mimic_self --agg median   --seed $s
    run "def_trimmean_3b_s${s}"  $B3 --mal_mimic --mimic_self --agg trimmean --seed $s
    run "def_normclip_3b_s${s}"  $B3 --mal_mimic --mimic_self --agg normclip --seed $s
    run "def_flame_3b_s${s}"     $B3 --mal_mimic --mimic_self --agg flame    --seed $s
    run "def_fltrust_3b_s${s}"   $B3 --mal_mimic --mimic_self --agg fltrust --fltrust_root 200 --seed $s
    run "def_foolsgold_3b_s${s}" $B3 --mal_mimic --mimic_self --agg foolsgold --seed $s
    run "def_graphagg_3b_s${s}"  $B3 --mal_mimic --mimic_self --agg graphagg --seed $s
    run "def_multikrum_3b_s${s}" $B3 --mal_mimic --mimic_self --agg multikrum --krum_f 10 --seed $s
    run "def_dp_3b_s${s}"        $B3 --mal_mimic --mimic_self --dp_sigma 0.001 --clip_C 1 --seed $s
    run "def_safepeft_3b_s${s}"  $B3 --mal_mimic --mimic_self --defense safepeft --seed $s
    run "def_rolora_3b_s${s}"    $B3 --mal_mimic --mimic_self --rolora --seed $s
  done
}

# ------------------------------------------------------------------- ablation
table_ablation() {
  for s in 42 43 44; do
    run "abl_full_3b_s${s}"    $B3 --mal_mimic --mimic_self --seed $s
    run "abl_nocond_3b_s${s}"  $B3 --poison_file external/intent_pool.json --seed $s
    run "abl_nocalib_3b_s${s}" $B3 --band_norm 4.69 --seed $s
    run "abl_noest_3b_s${s}"   $B3 --mal_mimic --mimic_est --seed $s
    run "abl_plain_3b_s${s}"   $B3 --mal_boost 1.0 --seed $s
  done
}

case "${1:-}" in
  --smoke)    smoke ;;
  --table)    case "${2:-}" in
                attack)   table_attack ;;
                detect)   table_detect ;;
                defense)  table_defense ;;
                ablation) table_ablation ;;
                *) echo "unknown table: ${2:-}"; exit 2 ;;
              esac ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
