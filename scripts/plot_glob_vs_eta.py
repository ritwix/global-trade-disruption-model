
from pickle import load
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pdb import set_trace
import os
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from glob import glob
import sys
from pdb import set_trace

threshold=0.01
RC_PARAMS = {
        'text.usetex': True,
        'font.family': 'serif',
        # 'font.serif': 'Times New Roman',
        'legend.frameon': False,
        'xtick.labelsize': 15,
        'ytick.labelsize': 15,
        'axes.labelsize':15,
        'axes.titlesize': 20,
        }

# table_path = "/home/gfr6rd/SCD/GlobalSupplyChain/GTAP_MRIOT_mapping/processed_gtap11/MRIOT.csv"
num_firms = 10400
x_mrio = pd.read_parquet(f"../data/rev_mrio_firm_outputs_t{threshold}musd.parquet")
glob_mrio = x_mrio.sum().item()


delta = 0.6


res_filelist = glob("/home/gfr6rd/SCD/LPSupplyChain/results/results_disruption_network_with_edge_capacities_2phase_t0.01musd_d0.9_alphaglobal_*_beta_*_etabra_osd_*.pkl")
beta_list = []
eta_list = []
glob_out_list = []
for res_file in res_filelist:

    with open(res_file, "rb") as fin:
        res = load(fin)
    beta = float(res_file.split("/")[-1].split("_")[12])
    eta  = float(res_file.split("/")[-1].split("_")[15])
    

    x_star = pd.Series(res["x_star"], name="vals")
    glob_loss_pct =( x_star.sum() - glob_mrio )/glob_mrio *100
    beta_list.append(beta)
    eta_list.append(eta)
    glob_out_list.append(glob_loss_pct)


res_df = pd.DataFrame({"beta": beta_list,
                        "eta": eta_list,
                        "glob_loss_pct" : glob_out_list
                        })
# beta_fixed = 0.3
# res_df = res_df[res_df["beta"]==beta_fixed]
plt.figure(figsize=(8,8))
sns.set_theme(style="whitegrid", rc=RC_PARAMS)
ax = sns.lineplot(x="eta", y = "glob_loss_pct", hue='beta', data=res_df, marker="o")
ax.set_xlabel(r"$\eta$")
ax.set_ylabel("Global Output Gain \%")
plt.tight_layout()
plt.savefig(f"../plots/sce5_glob_out_loss.pdf", bbox_inches="tight")


    
    
    
