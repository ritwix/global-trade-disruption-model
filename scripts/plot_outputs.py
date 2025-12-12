from pickle import load
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pdb import set_trace
from glob import glob
threshold=0.01

# table_path = "/home/gfr6rd/SCD/GlobalSupplyChain/GTAP_MRIOT_mapping/processed_gtap11/MRIOT.csv"
num_firms = 10400
# table = pd.read_csv(table_path)
# hh_demand = table.iloc[0:num_firms, num_firms: ]

# mrio_flows = pd.read_parquet(f"../data/rev_mrio_firm_flows_t{threshold}musd.parquet").drop('supplying_sector', axis=1)

# hh_demand.index= mrio_flows.columns
# x_mrio = pd.concat([mrio_flows, hh_demand], axis=1).sum(axis=1)
x_mrio = pd.read_parquet(f"../data/rev_mrio_firm_outputs_t{threshold}musd.parquet")[0]
x_mrio.index.name = "firm"
x_mrio_df = x_mrio.to_frame()
x_mrio_df['country']  = x_mrio_df['firm'].str.split("_").str[-1]
x_mrio_ctry = x_mrio_df.groupby(by="country").sum()


filelist = glob("../results/results_disruption_network_with_edge_capacities_t0.01musd_d0.*_alpha1.[012]?_time*.pkl") + glob("../results/results_disruption_network_with_edge_capacities_t0.01musd_d0.*_alpha1.0_time*.pkl")

tot_out_mrio = np.sum(x_mrio)
result_df_list = []
country_list = ["usa", "bra", "chn"]
for country in country_list:
        
    for result_file in filelist:
        delta = float(result_file.split("/")[-1].split("_")[7][1:])
        alpha = float(result_file.split("/")[-1].split("_")[8][5:])
        with open(result_file, "rb") as fin:
            res = load(fin)
        
        x_star_dict = res["x_star"]
        x_star = pd.Series(x_star_dict)
        x_star.index.name = 'firm'
        x_star_df = x_star.to_frame()
        set_trace()
        x_star_df['country']  = x_star_df['firm'].str.split("_").str[-1]
        x_star_ctry = x_star_df.groupby(by="country").sum()
        
        
        
            
        # tot_out_star = x_star.sum()
        # tot_out_loss = tot_out_mrio - tot_out_star
        # mean_abs_err = np.mean((x_mrio - x_star).abs())
        # mape = np.mean(((x_mrio-x_star)*100)/x_mrio)
        # res_df = pd.DataFrame({'delta': [delta], 
        #                         'alpha': [alpha],
        #                           'tot_out_loss': [tot_out_loss],
        #                           'mean_abs_err': [mean_abs_err],
        #                           'mape': [mape]
        #                          })
        result_df_list.append(res_df)



result_df = pd.concat(result_df_list, axis=0)
result_df['mrio_tot_out'] = tot_out_mrio
result_df['tau'] = threshold

result_df['tot_out_loss_perc'] = (result_df['tot_out_loss']*100)/result_df['mrio_tot_out']

RC_PARAMS = {
        'text.usetex': True,
        'font.family': 'serif',
        # 'font.serif': 'Times New Roman',
        'legend.frameon': False,
        'xtick.labelsize': 25,
        'ytick.labelsize': 25,
        'legend.fontsize': 25,
        'legend.title_fontsize': 25,
        'axes.labelsize':25
        }
result_df =result_df.rename(columns = {"alpha": r"$\alpha$"})
set_trace()
sns.set_theme(style='whitegrid', rc=RC_PARAMS)
plt.figure(figsize=(8,8))
ax = sns.lineplot(x='delta', y='tot_out_loss_perc', hue=r'$\alpha$', style=r'$\alpha$', data=result_df, marker="o")
# ax = sns.lineplot(x='delta', y='mape', style='alpha', data=result_df, marker="o")
ax.set_xlabel(r'Disruption $\delta$')

ax.set_ylabel('Global Output Loss \%')
# ax.set_ylabel('Mean Loss \% Across Firms')
# ax.set_ylabel('MAPE in output')

plt.savefig(f"../plots/osd_disr_tot_output_loss_pct_alpha_1-1.25.pdf", bbox_inches="tight")

