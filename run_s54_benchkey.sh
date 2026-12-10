#!/usr/bin/env bash
#original key. already have the 59.88% score without the notes
#use the same settings for both runs and stop if either fails
set -e
cd "$(dirname "$0")"
OUT=results/closed_ended/knowledge_context
#use the same settings for both runs
COMMON=(
  --model gemini-3.5-flash
  --k 0
  --prompt coax
  --thinking-budget 0
  --data data/closed_ended.parquet
  --start 0
  --paper-section 5.4
)

#gives gemini the dental notes before each question
echo "=========== BENCHKEY 1/2: primer only ==========="
python eval_closed_gemini.py "${COMMON[@]}" \
  --context reference/opg_primer.txt \
  --out $OUT/gemini-3.5-flash__coax-direct-ctx-opgprimer__whole__n491.csv \
  --exp s54-primer-benchkey \
  --description "OPG text primer, ORIGINAL benchmark key (B-skewed) for reference"

#same as above plus 12 labeled x-rays
echo "=========== BENCHKEY 2/2: primer + exemplars_v2 ==========="
python eval_closed_gemini.py "${COMMON[@]}" \
  --context reference/opg_primer.txt \
  --visual-exemplars reference/exemplars_v2.json \
  --out $OUT/gemini-3.5-flash__coax-direct-primerv1+visualex-v2__whole__n491.csv \
  --exp s54-primer-visualex-v2-benchkey \
  --description "STACKED primer + 12 visual exemplars, ORIGINAL benchmark key (B-skewed) for reference"

#both runs on the original key are done
echo "=========== BENCHKEY BOTH DONE ==========="
