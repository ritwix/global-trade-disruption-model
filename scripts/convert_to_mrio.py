from pickle import load, dump
import pandas as pd
from glob import glob

threshold=0.01
mrio_table = pd.read_csv("/home/gfr6rd/SCD/GlobalSupplyChain/GTAP_MRIOT_mapping/processed_gtap11/MRIOT.csv")

flow_mat = pd.read_parquet(f"../data/rev_mrio_firm_flows_t{threshold}musd.parquet").drop('supplying_sector', axis=1)
firms = list(flow_mat.columns)

filelist = glob("../results/*eta*.pkl")
for res_file in filelist:
    with open(res_file, "rb") as fin:
        res = load(fin)
    
    res["z_star"]
