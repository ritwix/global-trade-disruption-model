#!/bin/bash
module load miniforge
module load gurobi/10.0.1
conda activate gurobienv
export PYTHONPATH=$EBROOTGUROBI/lib/python3.8_utf32
echo "###################################"
echo "$command"
echo "###################################"
eval "$command"
