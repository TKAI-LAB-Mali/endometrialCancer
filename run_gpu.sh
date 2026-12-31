#!/usr/bin/env bash
# Shared job pool: each GPU runs one job at a time and, when it finishes,
# takes the next job nobody has started yet. A failed job is logged and the
# GPU moves on.
#
# Usage:  bash run_all.sh            (or: nohup bash run_all.sh > run_all.out 2>&1 &)

MODEL=openai/gpt-oss-20b
GPUS=(0)          # GPUs to use
LOG_DIR=logs
mkdir -p "$LOG_DIR"

# ---------------- job pool (one command per line) ----------------
JOBS=(
        # "python3 -u run_stats.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_met_0821.csv' --do_gen --restage --op_dir stats/dual --retomaton --dstore_size 47916 --metastasis --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_test/main"
        # "python3 -u run_stats.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_conf_0821.csv' --do_gen --restage --op_dir stats/dual --confined --retomaton --dstore_size 35414 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_test/main"
        # "python3 -u run_stats.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_met_0821.csv' --do_gen --restage --op_dir stats/dual --retomaton --dstore_size 47916 --metastasis --dstore_dir checkpoints/${MODEL} --lmbda 0.3 --k 512 --input_dir jbhi_test/main"
        # "python3 -u run_stats.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_conf_0821.csv' --do_gen --restage --op_dir stats/dual --confined --retomaton --dstore_size 35414 --dstore_dir checkpoints/${MODEL} --lmbda 0.3 --k 512 --input_dir jbhi_test/main"
        "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir stats/sample --input_dir jbhi_test/main --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --base" 
        # "python3 -u run_stats.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir stats/base --input_dir jbhi_test/main --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.3 --k 512 --base"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_met_0821.csv' --do_gen --restage --op_dir jbhi_test/dual --retomaton --dstore_size 47916 --metastasis --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_test/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_met_0821.csv' --do_gen --restage --op_dir jbhi_prompt/dual_llm --metastasis --input_dir jbhi_prompt/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_conf_0821.csv' --do_gen --restage --op_dir jbhi_prompt/dual --confined --dstore_size 35414 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_prompt/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_conf_0821.csv' --do_gen --restage --op_dir jbhi_prompt/dual_llm --confined --input_dir jbhi_prompt/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_met_0821.csv' --do_gen --restage --op_dir jbhi_test/dual_llm --metastasis --input_dir jbhi_test/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file 'bibm_test_fin_conf_0821.csv' --do_gen --restage --op_dir jbhi_test/dual_llm --confined --input_dir jbhi_test/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir jbhi_test/uno_llm --input_dir jbhi_test/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file bibm.csv --do_gen --restage --op_dir jbhi_prompt/uno_llm --input_dir jbhi_prompt/main"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir jbhi_test/base_llm --input_dir jbhi_test/main"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm.csv --do_gen --restage --input_dir jbhi_prompt/main --op_dir jbhi_prompt/base_llm
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir jbhi_test/uno --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_test/main"
      # "python3 -u run_reto.py --model_name_or_path ${MODEL} --train_file bibm.csv --do_gen --restage --op_dir jbhi_prompt/uno --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512 --input_dir jbhi_prompt/main"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir jbhi_test/base --input_dir jbhi_test/main --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm.csv --do_gen --restage --input_dir jbhi_prompt/main --op_dir jbhi_prompt/base --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.15 --k 512"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir jbhi_test/base --input_dir jbhi_test/main --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.3 --k 512"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm.csv --do_gen --restage --input_dir jbhi_prompt/main --op_dir jbhi_prompt/base --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.3 --k 512"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm_test_fin.csv --do_gen --restage --op_dir jbhi_test/base --input_dir jbhi_test/main --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.25 --k 512"
      # "python3 -u run_base.py --model_name_or_path ${MODEL} --train_file bibm.csv --do_gen --restage --input_dir jbhi_prompt/main --op_dir jbhi_prompt/base --retomaton --dstore_size 83330 --dstore_dir checkpoints/${MODEL} --lmbda 0.25 --k 512"
)
# -----------------------------------------------------------------


NJOBS=${#JOBS[@]}
COUNTER=$(mktemp)        # index of the next job to hand out
LOCK=$(mktemp)
echo 0 > "$COUNTER"

# Log name = last directory of --op_dir (e.g. jbhi_prompt/dual_llm -> dual_llm.log).
# If two jobs share that name (jbhi_test/uno and jbhi_prompt/uno), both get the
# parent dir prepended instead (jbhi_test_uno.log, jbhi_prompt_uno.log).
# If the whole op_dir is the same too, the --confined / --metastasis flag is
# added (jbhi_prompt_dual_llm_confined.log, jbhi_prompt_dual_llm_metastasis.log).
# Any name still shared after that gets the job number appended.
op_dir_of() {
  local re="--op_dir[[:space:]]+['\"]?([^[:space:]'\"]+)"
  if [[ $1 =~ $re ]]; then echo "${BASH_REMATCH[1]%/}"; fi
}
mode_of() {
  local m=""
  [[ $1 =~ (^|[[:space:]])--confined([[:space:]]|$) ]] && m+="_confined"
  [[ $1 =~ (^|[[:space:]])--metastasis([[:space:]]|$) ]] && m+="_metastasis"
  echo "$m"
}
# Prints how many entries of the named array equal $2
count_in() { local -n a=$1; local c=0 x; for x in "${a[@]}"; do [ "$x" = "$2" ] && c=$((c + 1)); done; echo $c; }

SHORT=(); FULL=(); MODED=(); LOG_NAMES=()
for i in "${!JOBS[@]}"; do
  d=$(op_dir_of "${JOBS[$i]}")
  d=${d:-job$((i + 1))}
  SHORT[$i]=$(basename "$d")
  FULL[$i]=$(echo "$d" | tr '/' '_')
  MODED[$i]="${FULL[$i]}$(mode_of "${JOBS[$i]}")"
done
for i in "${!JOBS[@]}"; do
  if   [ "$(count_in SHORT "${SHORT[$i]}")" -eq 1 ]; then LOG_NAMES[$i]=${SHORT[$i]}
  elif [ "$(count_in FULL  "${FULL[$i]}")"  -eq 1 ]; then LOG_NAMES[$i]=${FULL[$i]}
  elif [ "$(count_in MODED "${MODED[$i]}")" -eq 1 ]; then LOG_NAMES[$i]=${MODED[$i]}
  else LOG_NAMES[$i]="${MODED[$i]}_job$((i + 1))"
  fi
done

# Atomically take the next job index; prints nothing when the pool is empty.
next_job() {
  (
    flock -x 9
    local i
    i=$(cat "$COUNTER")
    if [ "$i" -lt "$NJOBS" ]; then
      echo $((i + 1)) > "$COUNTER"
      echo "$i"
    fi
  ) 9>"$LOCK"
}

worker() {
  local gpu=$1
  while true; do
    local idx
    idx=$(next_job)
    [ -z "$idx" ] && break
    local cmd=${JOBS[$idx]}
    local log="$LOG_DIR/${LOG_NAMES[$idx]}.log"
    echo "[$(date '+%F %T')] GPU $gpu: starting job $((idx + 1))/$NJOBS -> $log"
    echo "$cmd" > "$log"
    CUDA_VISIBLE_DEVICES=$gpu bash -c "$cmd" >> "$log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
      echo "[$(date '+%F %T')] GPU $gpu: job $((idx + 1)) finished OK"
    else
      echo "[$(date '+%F %T')] GPU $gpu: job $((idx + 1)) FAILED (exit $rc), see $log"
    fi
  done
  echo "[$(date '+%F %T')] GPU $gpu: no jobs left"
}

# Ctrl+C stops every worker and its running job
trap 'echo "Stopping..."; kill 0' INT TERM

for gpu in "${GPUS[@]}"; do
  worker "$gpu" & sleep 30
done
wait

rm -f "$COUNTER" "$LOCK"
echo "[$(date '+%F %T')] All jobs finished."
