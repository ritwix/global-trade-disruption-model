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

threshold=0.01

# table_path = "/home/gfr6rd/SCD/GlobalSupplyChain/GTAP_MRIOT_mapping/processed_gtap11/MRIOT.csv"
num_firms = 10400
x_mrio = pd.read_parquet(f"../data/rev_mrio_firm_outputs_t{threshold}musd.parquet")


delta = 0.6

res_file = "../results/results_disruption_network_with_edge_capacities_t0.01musd_d0.75_alpha1.15_time20251210_155444.pkl"

with open(res_file, "rb") as fin:
    res = load(fin)

x_star = pd.Series(res["x_star"], name="vals").to_frame()
x_star["country"] = x_star.index.str.split("_").str[0].str.upper()
x_star_ctry = x_star.groupby(by="country")["vals"].sum()
x_mrio["country"] = x_mrio.index.str.split("_").str[0].str.upper()

x_mrio_ctry = x_mrio.groupby(by="country")[0].sum()


x_loss_ctry = (x_mrio_ctry - x_star_ctry)
k = 20
x_top_k = x_loss_ctry.sort_values(ascending=False)[:k].to_frame()
x_loss_mape = (x_loss_ctry*100)/x_mrio_ctry
x_top_k_mape = x_loss_mape.sort_values(ascending=False)[:k].to_frame()







RC_PARAMS = {
        'text.usetex': True,
        'font.family': 'serif',
        # 'font.serif': 'Times New Roman',
        'legend.frameon': False,
        'xtick.labelsize': 8,
        'ytick.labelsize': 20,
        'axes.labelsize':25
        }

# sns.set_theme(style="whitegrid", rc=RC_PARAMS)
# plt.figure(figsize=(8,6))
# ax = sns.barplot(x="country", y=0, data=x_top_k)
# ax.set_xlabel("Country")
# ax.set_ylabel("Output Loss (in mUSD)")
# # ax.set_ylabel("Output Loss \%")
# ax.set_yscale("log")
# plt.savefig(f"../plots/osd_disr_country_loss_top{k}_delta{delta}.pdf", bbox_inches="tight")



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




