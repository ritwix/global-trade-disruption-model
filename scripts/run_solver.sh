function solve_disr() {
cf_thresh="1e-05"
delta_list="0.3"
l1="1.0"
l2="1.0"
l3="1e-6"
waste_ub_list="100"
alpha_list="0.05"
alpha_desc="global"
beta="0"
beta_firms=""
disr_path="../results/gtap12_2023/mideast/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alpha_beta_t20260404_152426_set0.3_0.0_0.0_l11.0_l21.0_l31e-06_w100.0.pkl"
for delta in ${delta_list}
do
for alpha in ${alpha_list}
do
for waste_ub in ${waste_ub_list}
do
logfile="/project/biocomplexity/ritwick/supply_chain/logs/gtap12_2023/mideast/trial_lp_disr_eq_t0.01musd_coeff${cf_thresh}_delta${delta}_alpha${alpha}_beta${beta}.log"

cmd=$(cat <<EOF
python ../scripts/lp_io_disr_eq.py --threshold=0.01 --slack=1 --delta=${delta} --alpha=${alpha} --alpha_desc=${alpha_desc}  --beta=${beta} --beta_firms=${beta_firms}  --l1=${l1} --l2=${l2} --l3=${l3} --cf_thresh=${cf_thresh} --waste_ub=${waste_ub} --disr_path=${disr_path}
EOF
)

sbatch -o $logfile \
    --export=command="$cmd" \
    -n 1 \
    --mem 200GB \
    --time=48:00:00 \
    -p bii \
    -A nssac_students \
    -J "${delta}_${alpha}" \
    run_proc.sbatch
done
done
done
}

function solve_cap() {
delta_list="0.70"
l1="1.0"
l2="1.0"
hh_sector="1"
eta_list="0.1"
init_cap="-1"
alpha_list="0.1"
cf_thresh="1e-05"
for delta in ${delta_list}
do
for eta in ${eta_list}
do
for alpha in ${alpha_list}
do
logfile="/project/biocomplexity/ritwick/supply_chain/logs/gtap12_2023/lp_cap_coeff_t0.01musd_delta${delta}_alpha${alpha}_beta0_eta${eta}_bra_osd.log"

cmd=$(cat <<EOF
python ../scripts/lp_io_prod_cntr.py --threshold=0.01 --slack=1 --disr_delta=${delta} --alpha=${alpha} --alpha_desc="" --beta=0 --beta_firms="" --eta=${eta} --eta_firms="bra_osd" --l1=${l1} --l2=${l2} --hh_sector=${hh_sector} --init_cap=${init_cap}  --cf_thresh=${cf_thresh} --eta_prec=100 --skip_cap=1
EOF
)

sbatch -o $logfile \
    --export=command="$cmd" \
    -n 1 \
    --mem 200GB \
    --time=48:00:00 \
    -p bii \
    -A nssac_students \
    -J "${delta}_${eta}_${alpha}" \
    run_proc.sbatch

done
done
done
}

function solve_prod_cnstr() {
delta_list="0.70"
eta_list="0.3"
init_cap="4096.0"
for delta in ${delta_list}
do
for eta in ${eta_list}
do
logfile="/project/biocomplexity/ritwick/supply_chain/logs/gtap12_2023/lp_base_coeff_t0.01musd_delta${delta}_alpha0_beta0_eta_bra_osd_${eta}.log"

cmd=$(cat << EOF
python ../scripts/lp_io_2phase_prod_cntr.py --threshold=0.01 --slack=1 --disr_delta=${delta} --alpha=0 --alpha_desc="" --beta=0 --beta_firms="" --eta=${eta} --eta_firms="bra_osd" --init_cap=${init_cap}
EOF
)
sbatch -o $logfile \
    --export=command="$cmd" \
    -n 1 \
    --mem 200GB \
    --time=48:00:00 \
    -p bii \
    -A nssac_students \
    -J "${delta}_${eta}" \
    run_proc.sbatch

done
done

}


function continue_sol() {
delta="0.675"
for sol_path in ../results/double_cap_t0.01musd_coeff1e-05_d0.675_alpha_0.0_beta_0.0_etabra_osd_0.?_time*.pkl
do

logfile="../logs/cont_sol_t0.01musd_delta${delta}_alpha0_beta0_eta_bra_osd.log"

cmd=$(cat << EOF
python ../scripts/continue_prod_cntr.py --threshold=0.01 --slack=1 --disr_delta=${delta} --alpha=0 --alpha_desc="" --beta=0 --beta_firms="" --eta=0 --eta_firms="bra_osd" --sol_path=${sol_path}
EOF
)
sbatch -o $logfile \
    --export=command="$cmd" \
    -n 1 \
    --mem 200GB \
    --time=48:00:00 \
    -p bii \
    -A nssac_students \
    -J "continue" \
    run_proc.sbatch

done

}

if [[ $# == 0 ]]; then
    grep "^function" $BASH_SOURCE | sed -e 's/function/  /' -e 's/[(){]//g' -e '/IGNORE/d'
else
    eval $1 $2 $3
fi
