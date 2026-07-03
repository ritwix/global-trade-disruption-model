#!/bin/bash
module load miniforge
module load gurobi
conda activate gurobienv
export PYTHONPATH=$EBROOTGUROBI/lib/python3.8_utf32
echo "###################################"
echo "$command"
echo "###################################"
eval "$command"
