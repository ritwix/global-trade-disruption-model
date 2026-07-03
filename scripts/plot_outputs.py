from pickle import load
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pdb import set_trace
from glob import glob
threshold=0.01

'''
num_firms = 10400
x_mrio = pd.read_parquet(f"../data/rev_mrio_firm_outputs_t{threshold}musd.parquet")[0]
x_mrio.index.name = "firm"
x_mrio.name = "output"
x_mrio_df = x_mrio.to_frame().reset_index()
x_mrio_df['country']  = x_mrio_df['firm'].str.split("_").str[0]
x_mrio_ctry = x_mrio_df.groupby(by="country")["output"].sum()

filelist = glob("../results/results_disruption_network_with_edge_capacities_t0.01musd_d0.*alpha-bra_osd-chn_alpha0.*_time*.pkl") 

# + glob("../results/results_disruption_network_with_edge_capacities_t0.01musd_d0.*_alpha1.0_time*.pkl")

tot_out_mrio = np.sum(x_mrio)
result_df_list = []
country_list = ["usa", "bra", "chn"]
        
for result_file in filelist:
    delta = float(result_file.split("/")[-1].split("_")[7][1:])
    alpha = float(result_file.split("/")[-1].split("_")[10][5:])
    # Saved brazil-chn alpha increase results as alpha=0.05, ...
    if alpha < 1.0:
        alpha = 1+alpha
    with open(result_file, "rb") as fin:
        res = load(fin)
    if res["x_star"] == None:
        print(f"{result_file} empty!")
        continue
    x_star_dict = res["x_star"]
    
    x_star = pd.Series(x_star_dict, name="output")
    x_star.index.name = 'firm'
    x_star_df = x_star.reset_index()
    
    x_star_df['country']  = x_star_df['firm'].str.split("_").str[0]
    x_star_ctry = x_star_df.groupby(by="country")["output"].sum()
 
    
    loss_ctry =  x_mrio_ctry - x_star_ctry
    loss_pct = (loss_ctry*100)/x_mrio_ctry
 
    res_df = {
        "country": [],
        "loss": [],
        "loss_pct": []
    }
    
    
    for country in country_list:
        res_df["country"].append( country)
        res_df["loss"].append(loss_ctry.loc[country]),
        res_df["loss_pct"].append(loss_pct.loc[country])
    res_df["delta"] = delta
    res_df["alpha"] = alpha
    
    

    
    
    
    # for country in country_list:
    
    
        
    tot_out_star = x_star.sum()
    tot_out_loss = tot_out_mrio - tot_out_star
    tot_out_loss_pct = (tot_out_loss*100)/tot_out_mrio
    mean_abs_err = np.mean((x_mrio - x_star).abs())
    mape = np.mean(((x_mrio-x_star)*100)/x_mrio)
    res_df["country"].append("Glo")
    res_df["loss"].append(tot_out_loss)
    res_df["loss_pct"].append(tot_out_loss_pct)
    
    # res_df = pd.DataFrame({
    #                         'tot_out_loss': [tot_out_loss],
    #                         'tot_out_loss_pct': [tot_out_loss_pct],
    #                         'mean_abs_err': [mean_abs_err],
    #                         'mape': [mape]
    #                          })
    res_df = pd.DataFrame(res_df)
    result_df_list.append(res_df)
    result_df_list.append(res_df)
'''
result_df = pd.read_csv("../plots/osd_disr_country_wise_loss_alpha_bra_osd-chn.csv")
# result_df = pd.concat(result_df_list, axis=0)
# result_df.to_csv("../plots/osd_disr_country_wise_loss_alpha_bra_osd-chn.csv", index=False)
# result_df['mrio_tot_out'] = tot_out_mrio
# result_df['tau'] = threshold
# 
# result_df['tot_out_loss_perc'] = (result_df['tot_out_loss']*100)/result_df['mrio_tot_out']

set_trace()
# delta_filt=0.15
alpha_filt=1.05
result_df = result_df[result_df['alpha'] == alpha_filt]
# result_df = result_df[result_df["delta"] == delta_filt]
result_df["country"]  = result_df["country"].str.upper()


RC_PARAMS = {
        'text.usetex': True,
        'font.family': 'serif',
        # 'font.serif': 'Times New Roman',
        'legend.frameon': False,
        'xtick.labelsize': 25,
        'ytick.labelsize': 25,
        'legend.fontsize': 30,
        'legend.title_fontsize': 30,
        'axes.labelsize':30
        }
result_df =result_df.rename(columns = {
                                        "alpha": r"$\alpha$",
                                        "delta": r"$\delta$",
                                        "country": "Country"
                                        })
sns.set_theme(style='whitegrid', rc=RC_PARAMS)
plt.figure(figsize=(8,8))
# x_axis = r"$\alpha$"
x_axis = r"$\delta$"
ax = sns.lineplot(x=x_axis, y='loss_pct', hue="Country", data=result_df, marker="o")
# ax = sns.lineplot(x='delta', y='mape', style='alpha', data=result_df, marker="o")
# ax.set_xlabel(r'Capacity $\alpha$')
ax.set_xlabel(r'Disruption $\delta$')

ax.set_ylabel('Output Loss \%')
# ax.set_ylabel('Mean Loss \% Across Firms')
# ax.set_ylabel('MAPE in output')

plt.savefig(f"../plots/osd_disr_alpha_bra_osd-chn_sel_countries_loss_pct_vary_delta_alpha{alpha_filt}.pdf", bbox_inches="tight")
# plt.savefig(f"../plots/osd_disr_alpha_bra_osd-chn_sel_countries_loss_pct_vary_alpha_delta{delta_filt}.pdf", bbox_inches="tight")

