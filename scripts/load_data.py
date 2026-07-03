import numpy as np
import pandas as pd
from pdb import set_trace


threshold = 0.01
cf_thresh = 1e-5

def load_data():
    
   
    mrio_path = "/project/bii_nssac/people/anil/DPI/SCD/GTAP12/raw_gtap12_dataset/2023/MRIOT.csv"
    table = pd.read_csv(mrio_path)
    regions_path = "/project/bii_nssac/people/anil/DPI/SCD/GTAP12/RegionGTAP12.csv"
    regions  = pd.read_csv(regions_path)['Code'].to_list()
    num_regions = len(regions)
    sectors_path = "/project/bii_nssac/people/anil/DPI/SCD/GTAP12/SectorGTAP12.csv"
    sectors = pd.read_csv(sectors_path)['Code'].to_list()
    # clean_sectors = [ ''.join(s.split('_')) if '_' in s else s for s in sectors]
    num_sectors = len(sectors)
    num_primary_inputs = 1
    num_firms = num_regions * num_sectors
    flow_mat = pd.read_parquet(f"/project/biocomplexity/ritwick/supply_chain/data/GTAP12_rev_mrio_firm_flows_t{threshold}musd.parquet")
    firms = list(flow_mat.columns)
    edgelist = flow_mat.stack().rename('weight')
    edgelist = edgelist[edgelist > 0]
    z_mrio = edgelist.to_dict()
    firm_edges = list(z_mrio)



    hh_demand = table.iloc[0:num_firms, num_firms: num_firms+num_regions]
    hh_demand[hh_demand < threshold] = 0
    hh_demand.index = firms
    hh_demand.columns = hh_demand.columns.str.lower()
    hh_nodes = list(hh_demand.columns)
    h_mrio = hh_demand[hh_demand > 0.0].stack().to_dict()
    hh_edges = list(h_mrio)


    primary_inputs = table.iloc[num_firms:num_firms + num_primary_inputs, 0:num_firms]
    primary_inputs.columns = primary_inputs.columns.str.lower()
    primary_inputs.index = ['primary']
    primary_inp = primary_inputs.loc[primary_inputs.index == "primary"].T["primary"].to_dict()
    input_coeff = pd.read_parquet(f"/project/biocomplexity/ritwick/supply_chain/data/GTAP12_rev_sector_input_coeff_t{threshold}musd.parquet")
    input_coeff[input_coeff < cf_thresh] = 0
    A_coeff = input_coeff.loc[input_coeff.index  != "primary"]
    prim_cf = input_coeff.loc[input_coeff.index == "primary"].T["primary"].to_dict()

    A_cf = A_coeff[input_coeff > 0.0].stack().to_dict()
    

    sector_df = pd.DataFrame({'firm': firms})
    sector_df['sector'] = sector_df['firm'].str.slice(-3)
    sector_dict = sector_df.groupby(by='sector')['firm'].apply(list).to_dict()

    # res_disr = pd.read_pickle(args.disr_path)
    # z_disr = res_disr['z_star']
    # h_disr = res_disr['h_star']
    
    
    set_trace()

    return firms, hh_nodes, firm_edges, hh_edges, sectors, A_cf, prim_cf, primary_inp, z_mrio, h_mrio, sector_dict 



def main():
    load_data()

if __name__=="__main__":
    main()
