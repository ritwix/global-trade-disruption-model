import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
from pdb import set_trace
from pickle import dump
import networkx as nx
import argparse
import logging
from datetime import datetime
import sys
import time
import re

MAX_FEASIBILITY_TIME = 3600*24


class GurobiLogHandler:
    def __init__(self, logger):
        self.logger = logger

    def write(self, msg):
        # Gurobi prints newline often; skip empty traces
        msg = msg.strip()
        if msg:
            self.logger.info(msg)

    def flush(self):
        pass


def load_data(threshold, cf_thresh, disr_path):
    
    if threshold >= 1:
        threshold = int(threshold)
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
    hh_demand = table.iloc[0:num_firms, num_firms: num_firms+num_regions]
    hh_demand[hh_demand < threshold] = 0
    hh_demand.index = firms
    hh_demand.columns = hh_demand.columns.str.lower()
    primary_inputs = table.iloc[num_firms:num_firms + num_primary_inputs, 0:num_firms]
    primary_inputs.columns = primary_inputs.columns.str.lower()
    primary_inputs.index = ['primary']
    
    input_coeff = pd.read_parquet(f"/project/biocomplexity/ritwick/supply_chain/data/GTAP12_rev_sector_input_coeff_t{threshold}musd.parquet")
    input_coeff[input_coeff < cf_thresh] = 0

    res_disr = pd.read_pickle(args.disr_path)
    z_disr = res_disr['z_star']
    h_disr = res_disr['h_star']
    
    
    

    return firms, regions, sectors, input_coeff, hh_demand, primary_inputs, flow_mat, z_disr, h_disr


def scan_extreme_values(model, threshold=1e-7):
    print(f"{'--- Scanning for Coefficients < ' + str(threshold) + ' ---':^60}")
    
    found_any = False
    
    # Iterate through all constraints
    for constr in model.getConstrs():
        row = model.getRow(constr)
        for i in range(row.size()):
            val = abs(row.getCoeff(i))
            
            # Check if the coefficient is non-zero but smaller than our threshold
            if 0 < val < threshold:
                var = row.getVar(i)
                print(f"Constraint: {constr.ConstrName}")
                print(f"  -> Variable: {var.VarName}")
                print(f"  -> Tiny Value: {val:.2e}")
                print("-" * 30)
                found_any = True
                
    if not found_any:
        print("No coefficients found below the threshold in constraints.")




def solve_io_disr_sequence(firm_nodes, hh_nodes, firm_edges, hh_edges,
    A_coeff, primary_inputs, z_mrio, h_mrio,
    z_disr, h_disr,
    file_handler, logger, 
    setting,
    disr_edges = [], disr_hh_edges=[], alpha_edges=[], alpha_hh_edges = [], beta_firms=[],
    l1 = 1.0,
    l2 = 1.0,
    l3 = 1e-3,
    waste_ub = 1e3,
    res_name = "/project/biocomplexity/ritwick/supply_chain/results/gtap12_2023/lp_io_disr"
):
    """
    Single-phase solve with new objective
    """


    G = nx.DiGraph()
    G.add_nodes_from(firm_nodes)
    G.add_nodes_from(hh_nodes)
    G.add_edges_from(firm_edges)
    G.add_edges_from(hh_edges)
    # logger.info(f"hh_edges:{hh_edges[0:10]}... Length: {len(hh_edges)}")


    sector_df = pd.DataFrame({'firm': firm_nodes})
    sector_df['sector'] = sector_df['firm'].str.slice(-3)
    sector_dict = sector_df.groupby(by='sector')['firm'].apply(list).to_dict()

    try:
        sys.stdout = file_handler.stream

        model = gp.Model("Flow_IO_LP_disruption")

        # If you want consistent LP behavior (optional)
        model.setParam("TimeLimit", MAX_FEASIBILITY_TIME)
        # model.setParam("Method", 1)   # dual simplex
        # model.setParam("Threads", 32)

        # -------------------------
        # Variables
        # -------------------------
        logger.info("Adding variables.")
        x = model.addVars(firm_nodes, name="x", lb=0.0)
        z = model.addVars(firm_edges, name="z", lb=0.0)
        h = model.addVars(hh_edges, name="h", lb=0.0)
        e = model.addVars(list(sector_dict), firm_nodes, name="e", lb=0.0, ub=waste_ub) 


        # Convenience expressions
        total_output = gp.quicksum(x[i] for i in firm_nodes)

        # Sectoral flows
        

        # -------------------------
        # Constraints (same as your code)
        # -------------------------

        logger.info("Adding Firm-level Constraints.")
        out_firm_map = {i: [] for i in firm_nodes}
        for (u, v) in firm_edges:
            out_firm_map[u].append(v)

        out_hh_map = {i: [] for i in firm_nodes}
        for (u, r) in hh_edges:
            out_hh_map[u].append(r)

        t0 = time.time()
        
        primary_cnstr = {}
        for idx, i in enumerate(firm_nodes):
            if idx % 200 == 0:
                logger.info(f"Firm constraints: {idx}/{len(firm_nodes)} elapsed={time.time()-t0:.1f}s")

            in_neighbors = list(G.predecessors(i))
            if len(in_neighbors) > 0:
                for sector, firmlist in sector_dict.items():
                    in_neighbor_sect = list(set(firmlist) & set(in_neighbors))
                    if len(in_neighbor_sect) > 0:
                        model.addConstr(
                            A_coeff.loc[sector, i] * x[i] + e[sector, i] == gp.quicksum(z[j,i] for j in in_neighbor_sect),
            # gp.quicksum(z[(j,i)] for j in in_neighbor_sect),
                            name=f"IntInput_{sector}_{i}"
                        )
                    
            primary_cnstr[i] = model.addConstr(
                (A_coeff.loc["primary", i] * x[i] <= primary_inputs.loc["primary", i]),
                name=f"Primary_Input{i}"
            )

            out_firm = out_firm_map[i]
            out_hh_regions = out_hh_map[i]
            # Total Outflow == Production
            model.addConstr(
                gp.quicksum(z[(i, j)] for j in out_firm) +
                gp.quicksum(h[(i, r)] for r in out_hh_regions)
                == x[i],
                name=f"Outflow_Output[{i}]"
            )
    
        # total_waste_input =gp.quicksum(e[sector, i]* for sector in list(sector_dict) for i in firm_nodes) 
        objective = gp.quicksum(x[i] for i in firm_nodes)   \
            + l1*gp.quicksum(z[edge] for edge in firm_edges)  \
            + l2*gp.quicksum(h[edge] for edge in hh_edges)   \
            - l3*gp.quicksum(e[sector, i] for sector in list(sector_dict) for i in firm_nodes)
            
        
        model.setObjective(objective, GRB.MAXIMIZE)

        result = {}
        d, a, b = setting
        
        res_name_str = f"{res_name}_set{d}_{a}_{b}_l1{l1}_l2{l2}_l3{l3}_w{waste_ub}.pkl"
        logger.info(f"Setting: {setting}")
        

        logger.info(f"Upper Limits for Firm edges: {alpha_edges[0:10]}")
        for edge, val in z_mrio.items():
            z[edge].UB = val
        
        for edge in alpha_edges:
            z[edge].UB =  (1+a)*z_mrio[edge]
            if edge in z_disr:
                z[edge].LB = (1-a)*z_disr[edge]
                logger.info(f"LB for {edge} set to disr value")
            else:
                z[edge].LB = (1-a)*z_mrio[edge]
                logger.info(f"LB for {edge} set to mrio value")
            # logger.info(f"{edge}: [{z[edge].LB},{z[edge].UB}]")

        for edge in disr_edges:
            z[edge].UB = (1-d)*z_mrio[edge]


        logger.info(f"Upper Limits for HH edges: {alpha_hh_edges[0:10]}")
        
        for edge, val in h_mrio.items():
            h[edge].UB = val
        for edge in alpha_hh_edges:
            h[edge].UB = (1+a)*h_mrio[edge]
            if edge in h_disr:
                h[edge].LB = (1-a)*h_disr[edge]
                logger.info(f"LB for {edge} set to disr value")
            else:
                h[edge].LB = (1-a)*h_mrio[edge]
                logger.info(f"LB for {edge} set to mrio value")
            # logger.info(f"{edge}: [{h[edge].LB},{h[edge].UB}]")
        
        for edge in disr_hh_edges:
            h[edge].UB = (1-d)*h_mrio[edge]

        # # Use last solution as Lower Limits
        # if len(prev_result) > 0:
        #     for edge in firm_edges:
        #         z[edge].LB = (1-c)*prev_result['z_star'][edge]
        #     for edge in hh_edges:
        #         h[edge].LB = (1-c)*prev_result['h_star'][edge]
        
        
        if (b > 0):
            for i in beta_firms:
                logger.info(f"Updating primary RHS for {i}: to {(1+b)*primary_inputs.loc['primary', i]}")
                primary_cnstr[i].RHS = (1+b)*primary_inputs.loc["primary", i]
        model.update()
        
        model.optimize()
        if model.status != GRB.OPTIMAL:
            logger.error(f"Could not find solution. Status: {model.status}.")
            return None
        else:
            logger.info(f"Solution found. Objective val: {model.objVal}.")
            x_results = {i: x[i].X for i in firm_nodes}
            z_results = {(i, j): z[i, j].X for (i, j) in firm_edges}
            h_results = {(i, j): h[i, j].X for (i, j) in hh_edges}
            e_results =  {(s, i) : e[s, i].X for s in list(sector_dict) for i in firm_nodes}
            result = {
                'x_star': x_results, 
                'z_star': z_results,
                'h_star': h_results,
                'e_star': e_results,
                'obj': model.objVal
            }
            
            with open(res_name_str, "wb") as fout:
                dump(result, fout)
        
        return None
        
        

    except gp.GurobiError as e:
        logger.error(f"Gurobi Error code {e.errno}: {e}")
        return None, None, None
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        return None, None, None

def solve_io_disruption(
    A_coeff, hh_demand, primary_inputs, x_mrio, z_mrio,
    file_handler, logger, disr_delta, alpha_val, threshold, alpha_desc,
    disruption={}, hh_disruption={}, alpha={}, alpha_capacities_hh={},
    cold_start=True,
    init_cap = 1.0,
    l1 = 1.0,
    l2 = 1.0,
    hh_sector_flag = 0
):
    """
    Single-phase solve with new objective
    """


    # -------------------------
    # Build nodes/edges (same as your code)
    # -------------------------
    hh_index = hh_demand.index
    hh_columns = hh_demand.columns
    firm_nodes = list(A_coeff.columns)
    hh_nodes = list(hh_columns)

    firm_edges = list(z_mrio.keys())

    hh_edges = []
    hh_demand.index = hh_index
    hh_demand.columns = hh_columns
    hh_edgelist = hh_demand.stack().rename( 'weight')
    hh_edgelist = hh_edgelist[hh_edgelist > 0]
    hh_mrio_dict = hh_edgelist.to_dict()
    hh_edges = list(hh_mrio_dict.keys())
    # for i in firm_nodes:
    #     row = hh_demand.loc[i, :]
    #     for r, val in row.items():
    #         if val > 0:
    #             hh_edges.append((i, r))

    G = nx.DiGraph()
    G.add_nodes_from(firm_nodes)
    G.add_nodes_from(hh_nodes)
    G.add_edges_from(firm_edges)
    G.add_edges_from(hh_edges)
    # logger.info(f"hh_edges:{hh_edges[0:10]}... Length: {len(hh_edges)}")

    nodelist_firms = firm_nodes

    sector_df = pd.DataFrame({'firm': firm_nodes})
    sector_df['sector'] = sector_df['firm'].str.slice(-3)
    sector_dict = sector_df.groupby(by='sector')['firm'].apply(list).to_dict()

    try:
        sys.stdout = file_handler.stream

        model = gp.Model("Flow_IO_LP_disruption")

        # If you want consistent LP behavior (optional)
        model.setParam("TimeLimit", MAX_FEASIBILITY_TIME)
        # model.setParam("Method", 1)   # dual simplex
        # model.setParam("Threads", 32)

        # -------------------------
        # Variables
        # -------------------------
        logger.info("Adding variables.")
        x = model.addVars(nodelist_firms, name="x", lb=0.0)
        z = model.addVars(firm_edges, name="z", lb=0.0)
        h = model.addVars(hh_edges, name="h", lb=0.0)
        
    

        # Convenience expressions
        total_output = gp.quicksum(x[i] for i in nodelist_firms)

        # -------------------------
        # Constraints (same as your code)
        # -------------------------

        logger.info("Adding Firm-level Constraints.")
        out_firm_map = {i: [] for i in firm_nodes}
        for (u, v) in firm_edges:
            out_firm_map[u].append(v)

        out_hh_map = {i: [] for i in firm_nodes}
        for (u, r) in hh_edges:
            out_hh_map[u].append(r)

        t0 = time.time()
        
        primary_cnstr = {}
        for idx, i in enumerate(nodelist_firms):
            if idx % 200 == 0:
                logger.info(f"Firm constraints: {idx}/{len(nodelist_firms)} elapsed={time.time()-t0:.1f}s")

            in_neighbors = list(G.predecessors(i))
            if len(in_neighbors) > 0:
                for sector, firmlist in sector_dict.items():
                    in_neighbor_sect = list(set(firmlist) & set(in_neighbors))
                    if len(in_neighbor_sect) > 0:
                        model.addConstr(
                            A_coeff.loc[sector, i] * x[i] <= gp.quicksum(z[(j,i)] for j in in_neighbor_sect),
                            name=f"IntInput_{sector}_{i}"
                        )
                    
                    
            # logger.info(f'Firm {i} intermediate input constraints added.')
            primary_cnstr[i] = model.addConstr(
                (A_coeff.loc["primary", i] * x[i] <= primary_inputs.loc["primary", i]),
                name=f"Primary_Input{i}"
            )

            # logger.info(f'Firm {i} primary input constraints added.')
            out_firm = out_firm_map[i]
            out_hh_regions = out_hh_map[i]
            # Total Outflow == Production
            model.addConstr(
                gp.quicksum(z[(i, j)] for j in out_firm) +
                gp.quicksum(h[(i, r)] for r in out_hh_regions)
                == x[i],
                name=f"Outflow_Output[{i}]"
            )

        # -------------------------
        # Firm edge capacities (baseline UBs from Z_MRIO)
        # -------------------------
        # logger.info("Setting baseline firm edge capacities (UBs) from z_mrio.")
        for key, mrio_val in z_mrio.items():
            z[key].UB = mrio_val
        
        
    
        if hh_sector_flag == 1:
            logger.info("Sector-level Household bounds.") 
            for k in hh_demand.columns:
                in_nbrs = list(G.predecessors(k))
                
                for sector, firmlist in sector_dict.items():
                    in_nbrs_sect = list(set(firmlist) & set(in_nbrs))
                    hh_sect_upper_bound = hh_demand.loc[in_nbrs_sect, k].sum()
                    if len(in_nbrs_sect) > 0:
                        model.addConstr(
                            gp.quicksum(h[(j,k)] for j in in_nbrs_sect)
                            <= hh_sect_upper_bound,
                            name="HHFlowUB_{sector}_{k}"
                        )
        else:
            
            # -------------------------
            # Household edge capacities (baseline UBs from MRIO hh_demand)
            # -------------------------
            logger.info("Adding Household Constraints.")
            logger.info("Individual Flow-level bounds.")
            for key, val in hh_mrio_dict.items():
                h[key].UB = val
         
    
        logger.info("Setting increased capacity on alpha edges.")
        for key, val in alpha.items():
            z[key].UB = val
        for key, val in alpha_capacities_hh.items():
            h[key].UB = val

        logger.info("Setting reduced capacity on disrupted edges.")
        for key, val in disruption.items():
            z[key].UB = val

        logger.info("Setting household disruption capacities.")
        for key, val in hh_disruption.items():
            h[key].UB = val


        # -------------------------
        # Slack definition
        # -------------------------
        # H_total = float(hh_demand.sum().sum())
        # model.addConstr(H_total - gp.quicksum(h[e] for e in hh_edges) == gamma, name="TotalSlackHH")

        objective = gp.quicksum(x[i] for i in firm_nodes)  +  \
            l1*gp.quicksum(z[edge] for edge in firm_edges) +  \
            l2*gp.quicksum(h[edge] for edge in hh_edges)
        
        model.setObjective(objective, GRB.MAXIMIZE)

        model.optimize()
        
        if model.status == GRB.OPTIMAL:
           
           logger.info(f"Solution found. Objective val: {model.objVal}.")
           x_results = {i: x[i].X for i in nodelist_firms}
           z_results = {(i, j): z[i, j].X for (i, j) in firm_edges}
           h_results = {(i, j): h[i, j].X for (i, j) in hh_edges}
           logger.info("At optimality:")
           logger.info(f"Total Output: {np.sum(list(x_results.values()))}")
           logger.info(f"Total Int. Flow: {np.sum(list(z_results.values()))}")
           logger.info(f"Total HH Flow: {np.sum(list(h_results.values()))}")
           return x_results, z_results, h_results
        else:
           
           logger.error(f"Could not find solution. Status: {model.status}.")
           return None, None, None
        

    except gp.GurobiError as e:
        logger.error(f"Gurobi Error code {e.errno}: {e}")
        return None, None, None
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        return None, None, None

        
def main(args):
    
    logger = logging.getLogger("gurobi")
    logger.setLevel(logging.INFO)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  
    logfilename = f"/project/biocomplexity/ritwick/supply_chain/logs/sensitivity/obj/lp_io_eq_qtr_gas_t{args.threshold}_coeff{args.cf_thresh}_d{args.delta}_alpha{args.alpha_desc}_{args.alpha}_beta{args.beta}_{args.beta_firms}_l1{args.l1}_l2{args.l2}_l3{args.l3}_w{args.waste_ub}_hhbound{args.hh_sector}_topgas{args.top_gas}_t{timestamp}.log"
    handler = logging.FileHandler(logfilename)
    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    logger.info("Arguments: \n")
    logger.info(args)
    logger.info("\n")
    
    logger.info(f"Network Flow Threshold: {args.threshold}")

    logger.info(f"Input Coeff. Threshold: {args.cf_thresh}")
    firms, regions, sectors, A_coeff, hh_demand, primary_inputs, flow_mat, z_disr, h_disr= load_data(args.threshold, args.cf_thresh, args.disr_path)
    logger.info("Data loaded.")
    num_firms = len(firms)
    # ---------------------------------------------------------
    # Increase primary input availability using beta
    # ---------------------------------------------------------
    # beta_pct = args.beta
    # 
    # beta_firms_raw = (args.beta_firms or "").strip()
    # if beta_pct != 0:
    #     primary_inputs = primary_inputs.copy()
    # 
    #     if beta_firms_raw == "":
    #         # Apply to all firms
    #         primary_inputs.loc["primary", :] = (1.0 + beta_pct) * primary_inputs.loc["primary", :].astype(float)
    #         logger.info(f"Applied beta globally to all firms: beta={beta_pct}")
    #     else:
    #         # Apply only to specified firms
    #         beta_firms = [f.strip() for f in beta_firms_raw.split(",") if f.strip()]
    # 
    #         # Validate
    #         missing = [f for f in beta_firms if f not in primary_inputs.columns]
    #         if missing:
    #             raise ValueError(
    #                 f"--beta_firms contains firms not found in primary_inputs columns: {missing[:10]}"
    #                 + (" ..." if len(missing) > 10 else "")
    #             )
    # 
    #         # Scale only selected firms
    #         primary_inputs.loc["primary", beta_firms] = (
    #             (1.0 + beta_pct) * primary_inputs.loc["primary", beta_firms].astype(float)
    #         )
    #         logger.info(f"Applied beta to firms={beta_firms} with beta={beta_pct}")
    # else:
    #     logger.info("Beta = 0: primary inputs unchanged.")

    edgelist = flow_mat.stack().rename( 'weight')
    edgelist = edgelist[edgelist > 0]
    z_mrio = edgelist.to_dict()
    firm_edges = list(z_mrio)
    logger.info(f"Firm-to-firm edgelist length: {len(firm_edges)}")

    h_mrio = hh_demand[hh_demand > 0.0].stack().to_dict()
    hh_edges = list(h_mrio)
    hh_columns = hh_demand.columns
    hh_nodes = list(hh_columns)

    # FOR BASE CASE: use # disruption = {} 
    # GULF Fertilizer scenario
    # origin_string = "qat_chm,sau_chm,irn_chm,are_chm,kwt_chm,bhr_chm"
    # terminal_string = "all"
    # QTR-GAS SCENARIO

    origin_string = "qat_gas"
    terminal_string = "all"
    # US-CHINA OILSEED SCENARIO
    # origin_string = "usa_osd"
    # terminal_string = "chn_all"

    origin_nodes = origin_string.split(",")
    terminal_nodes = []
    hh_terminal_nodes =  []

    pattern =r"^[a-z]{3}_all"
    if terminal_string == "all":
        terminal_nodes = firms
        hh_terminal_nodes = hh_demand.columns.to_list()
    elif bool(re.match(pattern, terminal_string)):
        country = terminal_string.split("_")[0]
        terminal_nodes = [firm for firm in firms if firm.startswith(f"{country}_")]
        hh_terminal_nodes = [f"y_{country}"]
    else:
        terminal_nodes = terminal_string.split(",")
    
    logger.info(f"Disruption Origin nodes:{origin_nodes[0:10]}...Length= {len(origin_nodes)}.")
    logger.info(f"Disruption Terminal nodes:{terminal_nodes[0:10]}...Length= {len(terminal_nodes)}.")
    logger.info(f"Disruption Household Terminal nodes:{hh_terminal_nodes[0:10]}...Length= {len(hh_terminal_nodes)}.")

    
    
    
    

    disr_rows = flow_mat.index.isin(origin_nodes)
    disr_cols = flow_mat.columns.isin(terminal_nodes) 
    sub_flow_mat = flow_mat.loc[disr_rows,disr_cols] 
    disr_edges = sub_flow_mat.stack().rename("weight")
    disr_edges = disr_edges[disr_edges > 0].index.to_list()
    
    # logger.info(f"Selected Edges for disruption: {disr_edges}\n Length: {len(disr_edges)}")

    
    # Household disruption: firm i -> region k
    hh_disr_rows = hh_demand.index.isin(origin_nodes)
    hh_disr_cols = hh_demand.columns.isin(hh_terminal_nodes)   # adjust to your region code

    disr_hh_sub = hh_demand.loc[hh_disr_rows, hh_disr_cols]

    disr_hh_edges = disr_hh_sub.stack().rename("weight")
    disr_hh_edges =  disr_hh_edges[disr_hh_edges > 0].index.to_list()

    # logger.info(f"Selected household edges for disruption: {disr_hh_edges}\n Length: {len(disr_hh_edges)}")

    # hh_disruption = {key: (1 - args.disr_delta) * val for key, val in hh_disr_dict.items()}
    # logger.info(f"Household disruption (new UB): {hh_disruption}")

    # Increase flow capacity using alpha
    # Construct alpha edges
    top_gas_ctry = args.top_gas.split(",")
    
    top_gas_firms = [ctry  + "_gas" for ctry in top_gas_ctry]
    logger.info(f"Top Gas firms: {top_gas_firms}")
    # top_gas_firms = "usa_gas,rus_gas,nor_gas,can_gas,aus_gas,dza_gas".split(",")
    if args.alpha_desc == "global":
        alpha_edges = firm_edges
        alpha_hh_edges = hh_edges
    elif args.alpha_desc == "domestic":
        domestic_firms = flow_mat.columns.str.startswith("bra_")
        sub_flow = flow_mat.loc[domestic_firms, domestic_firms].stack()
        sub_flow_edges = sub_flow[sub_flow > 0.0].index.to_list()
        alpha_edges = sub_flow_edges
        alpha_hh_edges = []
    elif args.alpha_desc == "top_gas":
        alpha_firms = top_gas_firms 
        logger.info(f"Alpha originating firms: {alpha_firms}.")
        sub_flow_mat = flow_mat.iloc[:num_firms,:num_firms]
        sub_flow=sub_flow_mat.loc[alpha_firms, :].stack()
        sub_flow_edges = sub_flow[sub_flow>0].index.to_list()
        alpha_edges = sub_flow_edges
        sub_flow_hh= hh_demand.loc[alpha_firms, :].stack()
        sub_flow_hh_edges = sub_flow_hh[sub_flow_hh>0].index.to_list()
        alpha_hh_edges = sub_flow_hh_edges
        
    else:
        alpha_edges = []
        alpha_hh_edges = []
        


    # logger.info(f"Z Alpha edges: {alpha_edges}.")
    # logger.info(f"HH Alpha edges: {alpha_hh_edges}.")

        
    if args.beta_firms == "":
        beta_firms = []
    elif args.beta_firms == "global":
        beta_firms = firms
    elif args.beta_firms == "top_gas":
        beta_firms = top_gas_firms
    else:
        beta_firms = args.beta_firms.split(",")
        
    # Construct setting sequence
    setting = [args.delta, args.alpha, args.beta]
    #settings_seq = []

    #settings_seq.append([args.delta, 0.0, 0.0, 0.0])
    #if args.alpha > 0:
    #    settings_seq.append([args.delta, args.alpha, 0.0, 0.0])
    #if args.contract > 0:
    #    settings_seq.append([args.delta, args.alpha, args.contract, 0.0])
    #if (args.alpha > 0) and (args.beta > 0):
    #    settings_seq.append([args.delta, args.alpha, args.contract, args.beta])
    logger.info(f"Setting:\n{setting}")

    # if args.alpha_desc == "global":
    #     edgelist = edgelist*(1+alpha_pct)
    #     z_mrio = edgelist.to_dict()
    #     # hh_demand = hh_demand*(1+alpha_pct)
    #     logger.info(f"Capacity increases globally excl. household demand")
    #     alpha_capacities = {}
    #     alpha_capacities_hh = {}
    # elif args.alpha_desc == "bra-chn": 
    #     alpha_rows = flow_mat.index.isin(["bra_osd"])
    #     alpha_cols = flow_mat.columns.str.startswith("chn_")
    #     alpha_sub_flow_mat = flow_mat.loc[alpha_rows, alpha_cols]
    #     alpha_edges = alpha_sub_flow_mat.stack().rename("weight")
    #     alpha_edges = alpha_edges[alpha_edges > 0]
    #     alpha_dict = alpha_edges.to_dict()
    #     logger.info(f"Selected edges for adding capacitiy: {alpha_dict}\n Length:{len(alpha_dict)}")
    #     alpha_capacities = {key : (1+alpha_pct)*val for key, val in alpha_dict.items()}
    #     logger.info(f"Capacity increases: {alpha_capacities}.")

    #     hh_demand.index = hh_index
    #     hh_demand.columns = hh_columns
    #     
    #     # Increase hh flow capacity using alpha
    #     alpha_rows_hh = hh_demand.index.isin(["bra_osd"])
    #     alpha_cols_hh = hh_demand.columns.str.startswith("y_chn")
    #     
    #     alpha_hh_sub = hh_demand.loc[alpha_rows_hh, alpha_cols_hh]
    #     alpha_pct = args.alpha
    #     alpha_hh_edges = alpha_hh_sub.stack().rename("weight")
    #     
    #     alpha_dict_hh = alpha_hh_edges.to_dict()
    #     logger.info(f"Selected edges for adding Household capacitiy: {alpha_dict_hh}\n Length:{len(alpha_dict_hh)}")
    #     
    #     alpha_capacities_hh = {key : (1+alpha_pct)*val for key, val in alpha_dict_hh.items()}
    #     logger.info(f"HH Capacity increases: {alpha_capacities_hh}.")
    # elif args.alpha_desc == "bra_domestic":
    #     domestic_firms = flow_mat.columns.str.startswith("bra_")
    #     sub_flow = flow_mat.loc[domestic_firms, domestic_firms].stack()
    #     sub_flow_dict = sub_flow[sub_flow > 0.0].to_dict()
    #     alpha_capacities = {key: (1+ alpha_pct)*val  for key, val in sub_flow_dict.items()}
    #     alpha_capacities_hh = {}
    #     logger.info(f"Capacity increases on BRA domestic: {list(alpha_capacities.keys())[0:10]}...Length = {len(alpha_capacities)}")
    # elif args.alpha_desc == "":
    #     alpha_capacities = {}
    #     alpha_capacities_hh = {}


    logger.info("Calling the LP solver method.")

    res_name = f"/project/biocomplexity/ritwick/supply_chain/results/sensitivity/obj/lp_io_eq_qtr_gas_t{args.threshold}musd_coeff{args.cf_thresh}_alpha{args.alpha_desc}_beta{args.beta_firms}_topgas{args.top_gas}_t{timestamp}"
    solve_io_disr_sequence(
        firms,
        hh_nodes,
        firm_edges,
        hh_edges,
        A_coeff,
        primary_inputs,
        z_mrio,
        h_mrio,
        z_disr,
        h_disr,
        handler, 
        logger,
        setting,
        disr_edges,
        disr_hh_edges,
        alpha_edges,
        alpha_hh_edges,
        beta_firms,
        l1 = args.l1,
        l2 = args.l2,
        l3 = args.l3,
        waste_ub = args.waste_ub,
        res_name = res_name
    )
    '''
    if len(solution_list) > 0:
        result_filename = f"/project/biocomplexity/ritwick/supply_chain/results/gtap12_2023/lp_io_qtr_gas_t{args.threshold}musd_coeff{args.cf_thresh}_d{args.delta}_alpha{args.alpha_desc}_{args.alpha}_beta{args.beta_firms}_{args.beta}_l1{args.l1}_l2{args.l2}_sequential_t{timestamp}.pkl"
        with open(result_filename, "wb") as fout:
            dump(solution_list, fout)
        logger.info(f"Result file'{result_filename}' created successfully with the solution list.")
    else:
        logger.error(f"Solution list Empty!")
    
    '''
    # if x_star != None:
    #     results_dict = {
    #         'delta': disr_delta,
    #         'disruption': disruption,
    #         'alpha': args.alpha,
    #         'beta': args.beta,
    #         'x_star': x_star,
    #         'z_star': z_star,
    #         'h_star': h_star,
    #         'l1': args.l1,
    #         'l2': args.l2
    #     }
    #     with open(f"/project/biocomplexity/ritwick/supply_chain/results/gtap12_2023/lp_io_t{args.threshold}musd_coeff{args.cf_thresh}_d{disr_delta}_alpha{args.alpha_desc}_{args.alpha}_beta{args.beta_firms}_{args.beta}_l1{args.l1}_l2{args.l2}_hhbound{args.hh_sector}_time{timestamp}.pkl", "wb") as fin:
    #         dump(results_dict, fin)
            
    print(f"Log file '{logfilename}' created successfully with combined output.")
    return 
    #compare with equilibrium flow


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--threshold", type=float, default=1, help="Flow threshold below which edges are dropped.")
    parser.add_argument("--cf_thresh", type=float, default=1e-05, help="Input Coeff threshold below coefficiens are zeroed out.")
    parser.add_argument("--slack", type=int, default=1, help="1: Allow demand slack, 0: No slack.")
    parser.add_argument("--delta", type=float, default=0.5, help="fraction of flow disrupted.")
    parser.add_argument("--alpha_desc", type=str, default="global", help="Edge flow capacity parameter description. 'global': applies to all flows including household flows. Else: applies to flows from firm bra_osd to all chn firms.")
    parser.add_argument("--alpha", type=float, default=0, help="Edge flow capacity parameter.")
    parser.add_argument("--contract", type=float, default=0, help="Edge flow contraction bound.")
    parser.add_argument("--beta", type=float, default=0.0, help="Primary input capacity increase fraction.")
    parser.add_argument(
        "--beta_firms",
        type=str,
        default="",
        help="Comma-separated firm IDs to apply beta to (e.g., 'bra_osd,usa_osd'). Empty => apply to all firms."
    )
    parser.add_argument(
        "--init_cap",
        type=float,
        default=1.0,
        help="Initial capacity budget to start the search; default=1.0."
    )
    parser.add_argument(
        "--l1", type=float, default=1.0, help="Lambda_1 parameter controlling objective"
    )
    parser.add_argument(
        "--l2", type=float, default=1.0, help="Lambda_2 parameter controlling objective"
    )
    parser.add_argument(
        "--l3", type=float, default=1e-3, help="Lambda_3 parameter controlling penalty for wasted flows"
    )
    parser.add_argument(
        "--waste_ub", type=float, default=1e3, help="Upper bound of a sector-firm waste flow."
    )
    
    parser.add_argument(
        "--hh_sector", type=int, default=0, help="Whether to bound hh flows at a sector-level (1) or flow-level (0)"
    )
    parser.add_argument(
        "--disr_path", type=str, default="../results/gtap12_2023/mideast/lp_io_eq_qtr_gas_t0.01musd_coeff1e-05_alpha_beta_t20260404_152426_set0.3_0.0_0.0_l11.0_l21.0_l31e-06_w100.0.pkl", help="Path to disruption solution."
    )
    parser.add_argument(
        "--top_gas", type=str, default="usa,rus,nor,can,aus,dza"
    )
    
    args = parser.parse_args()
    
    main(args)
            
        
        
        
        

        
         

    
