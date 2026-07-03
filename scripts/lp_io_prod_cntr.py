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

MAX_FEASIBILITY_TIME = 3600*24
SRCH_PRC = 100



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


def load_data(threshold, cf_thresh):
    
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

    return firms, regions, sectors, input_coeff, hh_demand, primary_inputs, flow_mat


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

def solve_io_disruption_cap(
    A_coeff, hh_demand, primary_inputs, x_mrio, z_mrio,
    file_handler, logger, disr_delta, alpha_val, threshold, alpha_desc,
    disruption={}, hh_disruption={}, alpha={}, alpha_capacities_hh={},
    eta={},
    eta_val=0.1,
    eta_prec = 100,
    cold_start=True,
    init_cap = 1.0,
    l1 = 1.0,
    l2 = 1.0,
    hh_sector_flag = 0,
    skip_cap = 0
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
    logger.info(f"hh_edges:{hh_edges[0:10]}... Length: {len(hh_edges)}")

    nodelist_firms = firm_nodes

    sector_df = pd.DataFrame({'firm': firm_nodes})
    sector_df['sector'] = sector_df['firm'].str.slice(-3)
    sector_dict = sector_df.groupby(by='sector')['firm'].apply(list).to_dict()

    try:
        sys.stdout = file_handler.stream

        model = gp.Model("Flow_IO_LP_disruption_Capacity")


        # -------------------------
        # Variables
        # -------------------------
        logger.info("Adding variables.")
        x = model.addVars(nodelist_firms, name="x", lb=0.0)
        z = model.addVars(firm_edges, name="z", lb=0.0)
        h = model.addVars(hh_edges, name="h", lb=0.0)

        a = model.addVars(nodelist_firms, name="a", lb=0.0)
        # b = model.addVars(firm_edges, name="b", lb=0.0)
        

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
            model.addConstr(
                (A_coeff.loc["primary", i] * x[i] <= primary_inputs.loc["primary", i] + a[i]),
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
        # model.addConstrs((z[edge] 
        #     <= mrio_val + b[edge] for edge, mrio_val in z_mrio.items()),
        #      "Flow Capacity bound"
        # )

        # Flat-rate budget for flow increase
        model.addConstrs((z[edge] <= (1+alpha_val)*mrio_val for edge, mrio_val in z_mrio.items()),
                "Flow Capacity bound"
        )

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

        C = init_cap        

        cap_budget_cnstr = model.addConstr(
            gp.quicksum(a[i] for i in nodelist_firms) <= C,
            name = "cap_budget_cnstr"
        )

        logger.info("Setting reduced capacity on disrupted edges.")
        for key, val in disruption.items():
            z[key].UB = val

        logger.info("Setting household disruption capacities.")
        for key, val in hh_disruption.items():
            h[key].UB = val

        logger.info("Setting increased capacity on alpha edges.")
        for key, val in alpha.items():
            z[key].UB = val
        for key, val in alpha_capacities_hh.items():
            h[key].UB = val

        slack_var = model.addVar(lb=0.0, name='feasibility_slack')
        logger.info("Setting production constraints on eta edges.")
        eta_constrs = model.addConstrs((x[key]  + slack_var >= val for key, val in eta.items()), name='ProdIncrSlack')

        main_objective = gp.quicksum(x[i] for i in firm_nodes)  +  \
            l1*gp.quicksum(z[edge] for edge in firm_edges) +  \
            l2*gp.quicksum(h[edge] for edge in hh_edges)
        # for key, val in eta.items():
        #     x[key].UB = val
        #     x[key].LB = val
        # -------------------------
        # Slack definition
        # -------------------------
        # H_total = float(hh_demand.sum().sum())
        # model.addConstr(H_total - gp.quicksum(h[e] for e in hh_edges) == gamma, name="TotalSlackHH")
        if not skip_cap:

            found = False
            max_cap_iter = 30
            

            # Set objective and gurobi model parameters for the search
            model.setObjective(slack_var, GRB.MINIMIZE)
            model.setParam('Method', 2)
            model.setParam('BarConvTol', 1e-4)
            model.setParam('BarIterLimit', 40)
            model.setParam('Crossover', 0)
            model.setParam('FeasibilityTol', 1e-4)
            # model.setObjective(main_objective, GRB.MAXIMIZE)
            C_max = C
            for i in range(max_cap_iter):
                cap_budget_cnstr.rhs = C
                logger.info(f"Iteration {i} ")

                if cold_start:
                    model.setParam('LPWarmStart', 0)  
                    model.reset()
                # scan_extreme_values(model, threshold=1e-7)

                
                
                model.optimize()
                s_obj = slack_var.X
                found = s_obj < eta_prec
                if found:
                    logger.info(f"Solution found. Objective val: {model.objVal} => Feasible at C = {C: .2f}. Stopping...")
                    C_max = C 
                    break
                else:
                    logger.info(f"Status={model.status}. Objective val: {model.objVal} => Infeasible at C = {C:.2f}. Doubling...")
                    C*=2
                    
                
            if not found:
                logger.error(f"Feasiblity not found even after doubling Capacity {max_iter_cap} times. Hint: might need to increase Alpha. Aborting...")
                return None, None, None, None


            ## Found range to do binary search on (C_max/2, C_max]
            bin_search_prec = eta_prec
            iteration = 1
            C_high = C_max
            C_low = C_max/2
            logger.info(f"Beginning binary search for capacity on ({C_low:.2f}, {C_high:.2f}]...")
            while C_high - C_low > bin_search_prec:
                if iteration > max_cap_iter:
                    logger.info(f"Reached max iteration limit in binary search: {max_cap_iter}! Quitting...")
                    break
                C_mid = (C_high + C_low)/2
                logger.info(f"Iteration {iteration} : Solving at C={C_mid}...")
                cap_budget_cnstr.rhs = C_mid
                model.optimize()
                s_obj = slack_var.X
                feasible = s_obj < eta_prec
                if feasible:
                    logger.info(f"Objective: {model.objVal} => Feasible at C = {C_mid: .2f}")
                    C_high = C_mid
                else:
                    logger.info(f"Objective: {model.objVal} => Infeasible at C = {C_mid:.2f}.")
                    C_low = C_mid

                
                iteration += 1
        
        # Full Optimization at min. capacity at which it is feasible
        if skip_cap:
            C_best = init_cap
        else:
            C_best = C_high
        logger.info(f'Full optimization with main objective at minimum feasible capacity C = {C_best}')
        cap_budget_cnstr.rhs = C_best
        # Bound the eta slack variable
        slack_var.lb = 0.0
        slack_var.ub = eta_prec
        
        model.setObjective(main_objective, GRB.MAXIMIZE)
        # Set gurobi parameters.
        model.setParam('Method', -1)
        model.setParam('BarConvTol', 1e-6)
        model.setParam('BarIterLimit', 200)
        model.setParam('Crossover', 1)
        model.update()
        model.optimize()
        
        if model.status ==  GRB.OPTIMAL:
            logger.info('Reached optimality.')

            # Extract solution
            x_results = {i: x[i].X for i in nodelist_firms}
            z_results = {(i, j): z[i, j].X for (i, j) in firm_edges}
            h_results = {(i, j): h[i, j].X for (i, j) in hh_edges}
            a_results = {i : a[i].X for i in nodelist_firms}
            logger.info(f"Solution found. At optimality:")
            logger.info(f"Total Output: {np.sum(list(x_results.values()))}")
            logger.info(f"Total Int. Flow: {np.sum(list(z_results.values()))}")
            logger.info(f"Total HH Flow: {np.sum(list(h_results.values()))}")
            logger.info(f'Total capacity required: {C_best}')
            return x_results, z_results, h_results, a_results
        else:
            logger.info(f'Did not reach optimality. Status: {model.status}')
            return None, None, None, None


    except gp.GurobiError as e:
        logger.error(f"Gurobi Error code {e.errno}: {e}")
        return None, None, None, None
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        return None, None, None, None

        
def main(args):
    
    logger = logging.getLogger("gurobi")
    logger.setLevel(logging.INFO)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  
    logfilename = f"/project/biocomplexity/ritwick/supply_chain/logs/gtap12_2023/lp_io_cap_t{args.threshold}_coeff{args.cf_thresh}_d{args.disr_delta}_alpha{args.alpha_desc}_{args.alpha}_beta{args.beta}_{args.beta_firms}_eta{args.eta}_l1{args.l1}_l2{args.l2}_hhbound{args.hh_sector}_t{timestamp}.log"
    handler = logging.FileHandler(logfilename)
    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    logger.info(f"Network Flow Threshold: {args.threshold}")

    logger.info(f"Input Coeff. Threshold:  {args.cf_thresh}")
    firms, regions, sectors, A_coeff, hh_demand, primary_inputs, flow_mat= load_data(args.threshold, args.cf_thresh)
    logger.info("Data loaded.")

    # ---------------------------------------------------------
    # Increase primary input availability using beta
    # ---------------------------------------------------------
    beta_pct = args.beta
    
    beta_firms_raw = (args.beta_firms or "").strip()
    if beta_pct != 0:
        primary_inputs = primary_inputs.copy()
    
        if beta_firms_raw == "":
            # Apply to all firms
            primary_inputs.loc["primary", :] = (1.0 + beta_pct) * primary_inputs.loc["primary", :].astype(float)
            logger.info(f"Applied beta globally to all firms: beta={beta_pct}")
        else:
            # Apply only to specified firms
            beta_firms = [f.strip() for f in beta_firms_raw.split(",") if f.strip()]
    
            # Validate
            missing = [f for f in beta_firms if f not in primary_inputs.columns]
            if missing:
                raise ValueError(
                    f"--beta_firms contains firms not found in primary_inputs columns: {missing[:10]}"
                    + (" ..." if len(missing) > 10 else "")
                )
    
            # Scale only selected firms
            primary_inputs.loc["primary", beta_firms] = (
                (1.0 + beta_pct) * primary_inputs.loc["primary", beta_firms].astype(float)
            )
            logger.info(f"Applied beta to firms={beta_firms} with beta={beta_pct}")
    else:
        logger.info("Beta = 0: primary inputs unchanged.")

    
    x_mrio = pd.concat([flow_mat, primary_inputs]).sum(axis=0).to_dict()
    edgelist = flow_mat.stack().rename( 'weight')
    edgelist = edgelist[edgelist > 0]
    z_mrio = edgelist.to_dict()
    logger.info(f"Edgelist extracted. Length: {len(edgelist)}")

    # FOR BASE CASE: use # disruption = {} 
    # US-CHINA OILSEED SCENARIO
    
    disr_rows = flow_mat.index.isin(["usa_osd"])
    disr_cols = flow_mat.columns.str.startswith("chn_") 
    sub_flow_mat = flow_mat.loc[disr_rows,disr_cols] 
    disr_edges = sub_flow_mat.stack().rename("weight")
    disr_edges = disr_edges[disr_edges > 0]
    disr_delta = args.disr_delta
    
    disr_dict = disr_edges.to_dict()
    logger.info(f"Selected Edges for disruption: {disr_dict}\n Length: {len(disr_dict)}")
    disruption = {key: (1-disr_delta)*val for key, val in disr_dict.items()}
    logger.info(f"Disruption: {disruption}.")

    hh_index = hh_demand.index
    hh_columns = hh_demand.columns
    
    # Household disruption: firm i -> region k
    hh_disr_rows = hh_demand.index.isin(["usa_osd"])
    hh_disr_cols = hh_demand.columns.isin(["y_chn"])   # adjust to your region code

    hh_sub = hh_demand.loc[hh_disr_rows, hh_disr_cols]

    hh_edges = hh_sub.stack().rename("weight")
    hh_edges = hh_edges[hh_edges > 0]

    hh_disr_dict = hh_edges.to_dict()   # {(firm, region): H*}
    logger.info(f"Selected household edges for disruption: {hh_disr_dict}\n Length: {len(hh_disr_dict)}")

    hh_disruption = {key: (1 - args.disr_delta) * val for key, val in hh_disr_dict.items()}
    logger.info(f"Household disruption (new UB): {hh_disruption}")

    # Increase flow capacity using alpha
    alpha_pct = args.alpha
    if args.alpha_desc == "global":
        edgelist = edgelist*(1+alpha_pct)
        z_mrio = edgelist.to_dict()
        hh_demand = hh_demand*(1+alpha_pct)
        logger.info(f"Capacity increases globally incl. household demand")
        alpha_capacities = {}
        alpha_capacities_hh = {}
    elif args.alpha_desc == "bra-chn": 
        alpha_rows = flow_mat.index.isin(["bra_osd"])
        alpha_cols = flow_mat.columns.str.startswith("chn_")
        alpha_sub_flow_mat = flow_mat.loc[alpha_rows, alpha_cols]
        alpha_edges = alpha_sub_flow_mat.stack().rename("weight")
        alpha_edges = alpha_edges[alpha_edges > 0]
        alpha_dict = alpha_edges.to_dict()
        logger.info(f"Selected edges for adding capacitiy: {alpha_dict}\n Length:{len(alpha_dict)}")
        alpha_capacities = {key : (1+alpha_pct)*val for key, val in alpha_dict.items()}
        logger.info(f"Capacity increases: {alpha_capacities}.")

        hh_demand.index = hh_index
        hh_demand.columns = hh_columns
        
        # Increase hh flow capacity using alpha
        alpha_rows_hh = hh_demand.index.isin(["bra_osd"])
        alpha_cols_hh = hh_demand.columns.str.startswith("y_chn")
        
        alpha_hh_sub = hh_demand.loc[alpha_rows_hh, alpha_cols_hh]
        alpha_pct = args.alpha
        alpha_hh_edges = alpha_hh_sub.stack().rename("weight")
        
        alpha_dict_hh = alpha_hh_edges.to_dict()
        logger.info(f"Selected edges for adding Household capacitiy: {alpha_dict_hh}\n Length:{len(alpha_dict_hh)}")
        
        alpha_capacities_hh = {key : (1+alpha_pct)*val for key, val in alpha_dict_hh.items()}
        logger.info(f"HH Capacity increases: {alpha_capacities_hh}.")
    elif args.alpha_desc == "":
        alpha_capacities = {}
        alpha_capacities_hh = {}

    # Production constraints
    eta_firms = args.eta_firms.split(",")
    eta_dict = {firm: (1+args.eta)*x_mrio[firm] for firm in eta_firms}
    
    logger.info(f"Eta val {args.eta} applied to: {eta_dict}.")
    init_cap = args.init_cap
    if args.init_cap == -1:             # auto
        init_cap = args.eta*primary_inputs.loc["primary", "bra_osd"]
    
    logger.info(f"Initial Capacity set to: {init_cap}")


    logger.info("Starting the LP solver.")


    x_star, z_star, h_star, a_star = solve_io_disruption_cap(
                                                A_coeff, hh_demand, primary_inputs, x_mrio, z_mrio,
                                                handler, logger, disr_delta, args.alpha, args.threshold, args.alpha_desc,
                                                disruption=disruption,
                                                hh_disruption=hh_disruption,
                                                alpha=alpha_capacities,
                                                alpha_capacities_hh=alpha_capacities_hh,
                                                eta= eta_dict,
                                                eta_val = args.eta,
                                                eta_prec = args.eta_prec,
                                                cold_start=False,   # set False if you later want warm-start speed
                                                init_cap = init_cap,
                                                l1 = args.l1,
                                                l2 = args.l2,
                                                hh_sector_flag = args.hh_sector,
                                                skip_cap= args.skip_cap
                                            )


    if x_star != None:
        results_dict = {
            'delta': disr_delta,
            'disruption': disruption,
            'alpha': args.alpha,
            'beta': args.beta,
            'eta': args.eta,
            'eta_firms':args.eta_firms,
            'x_star': x_star,
            'z_star': z_star,
            'h_star': h_star,
            'l1': args.l1,
            'l2': args.l2,
            'a_star': a_star,
        }
        with open(f"/project/biocomplexity/ritwick/supply_chain/results/gtap12_2023/lp_io_cap_t{args.threshold}musd_coeff{args.cf_thresh}_d{disr_delta}_alpha{args.alpha_desc}_{args.alpha}_beta{args.beta_firms}_{args.beta}_eta{args.eta_firms}_{args.eta}_l1{args.l1}_l2{args.l2}_hhbound{args.hh_sector}_time{timestamp}.pkl", "wb") as fin:
            dump(results_dict, fin)
            
    print(f"Log file '{logfilename}' created successfully with combined output.")
    return 
    #compare with equilibrium flow


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--threshold", type=float, default=1, help="Flow threshold below which edges are dropped.")
    parser.add_argument("--cf_thresh", type=float, default=1e-05, help="Input Coeff threshold below coefficiens are zeroed out.")
    parser.add_argument("--slack", type=int, default=1, help="1: Allow demand slack, 0: No slack.")
    parser.add_argument("--disr_delta", type=float, default=0.5, help="fraction of flow disrupted.")
    parser.add_argument("--alpha_desc", type=str, default="global", help="Edge flow capacity parameter description. 'global': applies to all flows including household flows. Else: applies to flows from firm bra_osd to all chn firms.")
    parser.add_argument("--alpha", type=float, default=0, help="Edge flow capacity parameter.")
    parser.add_argument("--eta", type=float, default=0, help="Prod function constraint parameter.")
    parser.add_argument("--eta_firms", type=str, default="bra_osd", help="Prod function constraint firms. Comma-separated list of firm IDs (e.g. 'bra_osd,usa_osd'.")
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
        "--hh_sector", type=int, default=0, help="Whether to bound hh flows at a sector-level (1) or flow-level (0)"
    )

    parser.add_argument(
        "--eta_prec", type=float, default=100, help="Precision in the production increase by eta"
    )
    parser.add_argument(
        "--skip_cap", type=int, default=0, help="Skip search for the capacity increase."
    )
    args = parser.parse_args()
    main(args)
            
        
        
        
        

        
         

    
