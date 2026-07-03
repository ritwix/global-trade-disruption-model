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
        # 'font.family': 'serif',
        # 'font.serif': 'Times New Roman',
        'legend.frameon': False,
        'xtick.labelsize': 35,
        'ytick.labelsize': 35,
        'axes.labelsize':35,
        'axes.titlesize': 25,
        'legend.fontsize': 15,
        'legend.title_fontsize': 15,
        }

eta_v_beta = pd.read_csv(f"../data/eta_v_beta.csv")
eta_v_beta = eta_v_beta[eta_v_beta['delta'] == 0.675]
eta_v_beta = eta_v_beta.rename(columns={'delta': r'$\delta$'})
plt.figure(figsize=(8,8))
sns.set_theme(style = 'whitegrid', rc=RC_PARAMS)
# custom_palette = sns.dark_palette("blue", as_cmap=True)
ax =  sns.lineplot(x='eta', y='beta',  
    data=eta_v_beta, marker='o' )
ax.set_xlabel(r"Production parameter $\eta$")
ax.set_ylabel(r"Capacity parameter $\alpha=\beta$")
# ax.set_title("Min. capacity increase for production increase at BRA_OSD")
plt.tight_layout()
plt.savefig(f"../plots/eta_v_beta.pdf", bbox_inches="tight")
