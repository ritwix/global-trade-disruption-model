#!/bin/bash

function solve(){
disr_delta_list="0.9"
# isr_delta_list="0.15 0.45 0.75"
threshold_list="0.01"
alpha_list="0.15 0.30 0.45 0.60 0.75 0.90 1.05"

for threshold in ${threshold_list}
do
for disr_delta in ${disr_delta_list}
do
for alpha in ${alpha_list}
do
logfile="../logs/lp_io_disruption_with_capacities_t${threshold}musd_with_logs_d${disr_delta}_alphaglobal${alpha}.log"

cmd=$(cat <<EOF
python ../scripts/lp_io_base.py --threshold=${threshold} --slack=1 --disr_delta=${disr_delta} --alpha=${alpha} --alpha_desc="bra_osd-chn"
EOF
)

sbatch -o $logfile \
    --export=command="$cmd" \
    -n 1 \
    --mem 200GB \
    --time=48:00:00 \
    -p bii \
    -A nssac_students \
    -J "io_disruption_lp" \
    --mail-user=gfr6rd@virginia.edu \
    run_proc.sbatch


done
done
done
}

if [[ $# == 0 ]]; then
    grep "^function" $BASH_SOURCE | sed -e 's/function/  /' -e 's/[(){]//g' -e '/IGNORE/d'
else
    eval $1 $2 $3
fi
