import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def export_legend(ax, filename="../plots/gtap12_2023/mideast/realloc/top5_out_loss_methods_legend_v_beta.pdf"):
    handles, labels = ax.get_legend_handles_labels()
    legend = plt.legend(handles, labels, ncols=1, #len(labels)s, 
                        bbox_to_anchor=(0,2.2),
            columnspacing=1,
            handletextpad=.5,)
    fig  = legend.figure
    fig.canvas.draw()
    bbox  = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(filename, bbox_inches=bbox)

    
RC_PARAMS = {
    'text.usetex': True,
    'legend.frameon': False,
    'legend.fontsize': 18,
    'legend.title_fontsize': 18,
    'xtick.labelsize': 36,
    'ytick.labelsize': 36,
    'axes.labelsize': 36,
}

res = {}
gulf_country_list = ["SAU", "QAT", "ARE", "KWT", "BAH", "OMN"]
gulf_country_hh_list = ["y_sau", "y_qat", "y_are", "y_kwt", "y_bah", "y_omn"]



# ../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161512_set0.3_0.2_0.2_l11.0_l21.0_l31e-06_w100.0.pkl
# ../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161513_set0.3_0.05_0.05_l11.0_l21.0_l31e-06_w100.0.pkl


# lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alpha_beta_t20260404_152425_set0.5_0.0_0.0_l11.0_l21.0_l31e-06_w100.0.pkl
# lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alpha_beta_t20260404_152426_set0.3_0.0_0.0_l11.0_l21.0_l31e-06_w100.0.pkl
# lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alpha_beta_t20260404_152426_set0.7_0.0_0.0_l11.0_l21.0_l31e-06_w100.0.pkl


# ../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161512_set0.3_0.2_0.2_l11.0_l21.0_l31e-06_w100.0.pkl
# ../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161513_set0.3_0.05_0.05_l11.0_l21.0_l31e-06_w100.0.pkl
# ../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161513_set0.3_0.1_0.1_l11.0_l21.0_l31e-06_w100.0.pkl








res[0.05] = pd.read_pickle("../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161513_set0.3_0.05_0.05_l11.0_l21.0_l31e-06_w100.0.pkl")
res[0.1] = pd.read_pickle("../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161513_set0.3_0.1_0.1_l11.0_l21.0_l31e-06_w100.0.pkl")
res[0.2] = pd.read_pickle("../results/gtap12_2023/mideast/realloc/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alphaglobal_betatop_gas_t20260409_161512_set0.3_0.2_0.2_l11.0_l21.0_l31e-06_w100.0.pkl")

mrio = pd.read_parquet("../csv_results/gtap12_2023/base_mrio_t0.01musd.parquet")


disr_out1 = pd.Series(res[0.05]['x_star'])
disr_out2 = pd.Series(res[0.1]['x_star'])
disr_out3 = pd.Series(res[0.2]['x_star'])

num_firms = len(mrio) - 1
mrio_out = mrio.iloc[:num_firms, :].sum(axis=1)

data_df = pd.concat([disr_out1, disr_out2, disr_out3, mrio_out], axis=1)

columns = ['0.05', '0.1', '0.2', '0']
data_df.columns = columns

data_df = data_df.reset_index().rename(columns={'index': 'firm'})
data_df['Country'] = data_df['firm'].str.slice(0,3).str.upper()
data_df_grp = data_df.groupby(by='Country')[columns].sum()
data_df_grp = data_df_grp.reset_index().rename(columns={'index': 'Country'})
data_df_grp = data_df_grp[~(data_df_grp['Country'].isin(gulf_country_list))]
data_df_grp[columns[:-1]]  = data_df_grp['0'].values[:, None] - data_df_grp[columns[:-1]]
# print(data_df_grp)

data_df_grp = data_df_grp.sort_values(columns[0], ascending=False)


top_k= 5
data_df_grp = data_df_grp[0:top_k]

# data_df_grp[['0.05', '0.1', '0.2']] = data_df_grp[['0.05', '0.1', '0.2']].div(data_df_grp['0'], axis=0)*100
# print(data_df_grp)
data_df_grp_m = pd.melt(
    data_df_grp,
    id_vars=['Country'],
    value_vars=columns[:-1],
    var_name='disr',
    value_name='Output Loss'
)
print(data_df_grp_m)
data_df_grp_m["disr"] = data_df_grp_m['disr'].astype("float")
sns.set_theme(style="whitegrid", rc = RC_PARAMS)
ax = sns.lineplot(
    data=data_df_grp_m,
    x='disr',
    y='Output Loss',
    hue='Country',
    style='Country',
    markers=True,
    linewidth=6,
)
# ax.set_yscale('log')
# ax.set_xlabel(r'Disruption $\delta$')
# ax.set_xlabel(r'Disruption parameter $\delta$')
# ax.set_xlabel(r'Reallocation parameter $\alpha$')
ax.set_xlabel(r'Primary input increase $\beta$')
# ax.set_ylabel(r"Output Loss \%")
ax.set_ylabel("Output Loss")
ax.get_legend().remove()
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.savefig(f"../plots/gtap12_2023/mideast/realloc/output_loss_musd_qtr_gas_top_{top_k}_countries_vs_beta.pdf", dpi=300, bbox_inches="tight")
export_legend(ax)
ax.clear()
'''





disr_hh1 = pd.Series(res[0.05]['h_star'])
disr_hh2 = pd.Series(res[0.1]['h_star'])
disr_hh3 = pd.Series(res[0.2]['h_star'])
hh_demand = mrio.iloc[:num_firms, num_firms:]
mrio_hh = hh_demand[hh_demand > 0].stack()
disr_hh = pd.concat([mrio_hh, disr_hh1, disr_hh2, disr_hh3], axis=1)
print(disr_hh)
disr_hh = disr_hh.reset_index()
columns = ['0', '0.05', '0.1', '0.2']
disr_hh.columns = ['firm', 'region'] + columns
disr_hh = disr_hh.groupby(by='region')[columns].sum()

print(disr_hh)
top_k = 5


disr_hh = disr_hh[~(disr_hh.index.isin(gulf_country_hh_list))]
disr_hh[columns[1:]] = disr_hh['0'].values[:, None] - disr_hh[columns[1:]]

disr_hh_loss = disr_hh.sort_values(columns[1], ascending=False)
disr_hh_top = disr_hh_loss[0:top_k]
# disr_hh_top.loc[:,['0.05', '0.1', '0.2']] = disr_hh_top[['0.05', '0.1', '0.2']].div(disr_hh['0'], axis=0) * 100
disr_hh_top = disr_hh_top.reset_index().rename(columns={'region': 'country'})
disr_hh_top['Country']  = disr_hh_top['country'].str.slice(-3).str.upper()
 #print(disr_hh_top)

disr_hh_m = pd.melt(
    disr_hh_top,
    id_vars=['Country'],
    value_vars=columns[1:],
    var_name='disr',
    value_name='Household Loss'
)
disr_hh_m["disr"] = disr_hh_m['disr'].astype("float")
print(disr_hh_m)
sns.set_theme(style="whitegrid", rc=RC_PARAMS)
ax = sns.lineplot(
    data=disr_hh_m,
    x='disr',
    y='Household Loss',
    hue='Country',
    style='Country',
    markers=True,
    linewidth=6,
)
# ax.set_yscale('log')
# ax.set_xlabel(r'Disruption parameter $\delta$')
# ax.set_xlabel(r'Reallocation parameter $\alpha$')
ax.set_xlabel(r'Primary input increase $\beta$')
# ax.set_xlabel(r'$\beta$')
ax.set_ylabel(r"Final Demand Loss")
# ax.set_ylabel("Household Loss (in mUSD)")
# ax.set_yscale('log')
ax.get_legend().remove()
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
plt.savefig(f"../plots/gtap12_2023/mideast/realloc/hh_loss_musd_top_{top_k}_countries_vs_beta.pdf", dpi=300, bbox_inches="tight")
export_legend(ax)
ax.clear()
'''