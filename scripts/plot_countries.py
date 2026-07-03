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
        'axes.titlesize': 15
        }

# table_path = "/home/gfr6rd/SCD/GlobalSupplyChain/GTAP_MRIOT_mapping/processed_gtap11/MRIOT.csv"
num_firms = 10400
x_mrio = pd.read_parquet(f"../data/rev_mrio_firm_outputs_t{threshold}musd.parquet")




res_filelist = glob("/home/gfr6rd/SCD/LPSupplyChain/results/io_equal_t0.01musd_d0.9_alphaglobal_*_beta_*_etabra_osd_*.pkl")

for res_file in res_filelist:
    with open(res_file, "rb") as fin:
        res = load(fin)
    beta = float(res_file.split("/")[-1].split("_")[7])
    eta  = float(res_file.split("/")[-1].split("_")[10])
    

    x_star = pd.Series(res["x_star"], name="vals").to_frame()
    x_star["country"] = x_star.index.str.split("_").str[0].str.upper()
    x_star_ctry = x_star.groupby(by="country")["vals"].sum()
    x_mrio["country"] = x_mrio.index.str.split("_").str[0].str.upper()

    x_mrio_ctry = x_mrio.groupby(by="country")[0].sum()


    x_diff_ctry = ( x_star_ctry - x_mrio_ctry)
    x_diff_ctry = x_diff_ctry.to_frame(name="change")
    k = 15
    k_bot = 5
    x_diff_ctry_sorted = x_diff_ctry.sort_values(by="change",ascending=False)
    x_top_k = x_diff_ctry_sorted.head(k)
    x_bot_k = x_diff_ctry_sorted.tail(k_bot)
    combined_k =  pd.concat([x_top_k, x_bot_k])
    # top_k_ctry = x_top_k["country"]
    # x_loss_mape = (x_loss_ctry*100)/x_mrio_ctry
    pct_change = (combined_k["change"]/x_mrio_ctry).dropna() * 100 

    labels = [f"{pct_change[country]:.1f}\%" for country in combined_k.index] 
    

    sns.set_theme(style="whitegrid", rc=RC_PARAMS)
    plt.figure(figsize=(8, 12))
    # fig, axs = plt.subplots(2,1,figsize=(8,12))
    
    ax = sns.barplot(y="country", x='change', data=combined_k.reset_index())
    ax.set_ylabel("Country")
    ax.set_xlabel("Output Gain in mUSD (\% gain)")
    # ax.set_ylabel("Output Loss \%")
    # ax.set_xscale("log")
    ax.bar_label(ax.containers[0], labels=labels, padding=3, fontsize=10)

    # sns.barplot(y="country", x=0, data=x_top_k_mape.reset_index(), ax = axs[1])
    # axs[1].set_ylabel("Country")
    # axs[1].set_xlabel("Output Loss \%"
    plt.title(fr"Top {k} \& Bottom {k_bot} countries by Output Gain: S5$(\alpha=\beta={beta}, \eta={eta})$")
    plt.tight_layout()
    plt.savefig(f"../plots/{res_file.split('/')[-1]}_top_{k}_bot_{k_bot}_ctry_output_gain_barplot.pdf", bbox_inches="tight")
    


sys.exit(0)



#  Plot of world map


# Paths (adapt as needed)
shp_path = "/home/gfr6rd/SCD//GlobalSupplyChain/economic-impact-model/TM_WORLD_BORDERS/TM_WORLD_BORDERS-0.3.shp"
bridge_path = "/home/gfr6rd/SCD/GlobalSupplyChain/economic-impact-model/BridgeMat-GTAP11.csv"

# --- Data loading ---

# World shapefile
world_shp = gpd.read_file(shp_path)

# Bridge matrix
bridge_mat = pd.read_csv(bridge_path, header=0, names=["id", "Name", "Code"])

# X_Sum = np.eye(RR)
# idx = np.repeat(np.arange(RR), NN)   # length = RR * NN
# X_Sum = X_Sum[idx, :]                # shape: (RR*NN, RR)

x_loss_ctry_df = x_loss_mape.to_frame(name="Output_Loss").reset_index()
x_loss_ctry_df = x_loss_ctry_df.rename(columns={'country': 'Code'})
mydata = bridge_mat.merge(x_loss_ctry_df, on="Code", how="left")
merge_shp_coef = world_shp.merge(mydata, left_on="ISO3", right_on="id", how="left")

final_plot = merge_shp_coef

# --- Plotting ---

# Output pdf
out_path = os.path.join("../plots/global_output_osd_d0.6_a1.10.png")
fig, ax = plt.subplots(figsize=(15,7))

# Color map: white -> green4 -> black
cmap = LinearSegmentedColormap.from_list(
    "out_loss_cmap",
    ["white", "orange", "red"]
)

vmin, vmax = 0.0, 10

# Plot polygons
final_plot.plot(
    column="Output_Loss",
    ax=ax,
    cmap=cmap,
    linewidth=0.5,
    edgecolor="black",
    vmin=vmin,
    vmax=vmax
)

# Colorbar (horizontal, bottom)
norm = plt.Normalize(vmin=vmin, vmax=vmax)
sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])

cbar = fig.colorbar(
    sm,
    ax=ax,
    orientation="horizontal",
    fraction=0.055,  # makes bar thin
    pad=0.02,        # reduces gap
)

# Change colorbar font sizes
cbar.ax.tick_params(labelsize=18)                # tick labels
cbar.set_label("Output Loss (%)", fontsize=18)  # title

# Set map extent
ax.set_xlim(-180, 180)
ax.set_ylim(-60, 90)
ax.set_xticks([])
ax.set_yticks([])

# Match theme: remove axis text if desired
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticklabels([])
ax.set_yticklabels([])
#ax.set_title(f"")

# Remove spines and axis labels if you want it as clean as in ggplot
ax.set_frame_on(False)

plt.tight_layout()
fig.savefig(out_path, dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)




