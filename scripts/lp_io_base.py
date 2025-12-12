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

MAX_FEASIBILITY_TIME = 3600*3
MAX_ITER = 30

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


def load_data(threshold):
    
    if threshold >= 1:
        threshold = int(threshold)
    mrio_path = "/home/gfr6rd/SCD/GlobalSupplyChain/GTAP_MRIOT_mapping/processed_gtap11/MRIOT.csv"
    table = pd.read_csv(mrio_path)
    regions_path = "/home/gfr6rd/SCD/GlobalSupplyChain/economic-impact-model/RegionGTAP11.csv"
    regions  = pd.read_csv(regions_path)['Code'].to_list()
    num_regions = len(regions)
    sectors_path = "/home/gfr6rd/SCD/GlobalSupplyChain/economic-impact-model/SectorGTAP10.csv"
    sectors = pd.read_csv(sectors_path)['Code'].to_list()
    clean_sectors = [ ''.join(s.split('_')) if '_' in s else s for s in sectors]
    num_sectors = len(sectors)
    num_primary_inputs = 1
    num_firms = num_regions * num_sectors
    flow_mat = pd.read_parquet(f"../data/rev_mrio_firm_flows_t{threshold}musd.parquet").drop('supplying_sector', axis=1)
    firms = list(flow_mat.columns)
    
    hh_demand = table.iloc[0:num_firms, num_firms: num_firms+num_regions]
    hh_demand.index = firms
    primary_inputs = table.iloc[num_firms:num_firms + num_primary_inputs, 0:num_firms]
    primary_inputs.index = ['primary']
    
    # firms_df = pd.DataFrame({'firm': firms})
    # firms_df['sector'] = firms_df['firm'].str.split("_").str[-1]
    # F_s = firms_df.groupby(by='sector')['firm'].apply(list).to_dict()
    
        
    
    # flow = pd.read_parquet("/project/biocomplexity/ritwick/supply_chain/flow_mrio_t1e-06.parquet")

    input_coeff = pd.read_parquet(f"/project/biocomplexity/ritwick/supply_chain/data/rev_sector_input_coeff_t{threshold}musd.parquet")
    
    # row_indices, col_indices = np.nonzero(flow.values)
    # row_labels = flow.index[row_indices].tolist()
    # col_labels = flow.columns[col_indices].tolist()
    # edgelist = [[r,c] for r, c in zip(row_labels, col_labels)]
    

    return firms, regions, clean_sectors, input_coeff, hh_demand, primary_inputs, flow_mat

def solve_lp_io_firmwise_model(firms,  A_coeff, hh_demand, primary_inputs):
    
    
    try:
        model = gp.Model("Flow_IO_LP")
        x = model.addVars(firms, name="x")
        
        z = model.addVars(firms, firms, name="z")
        

        max_output_obj= gp.quicksum(x[i] for i in firms)


        model.setObjective(max_output_obj, GRB.MAXIMIZE)

        # Add constraints
        for i in firms:
            for j in firms:
                constraint_lhs = A_coeff.loc[j,i]*x[i]
                model.addConstr(constraint_lhs <= z[j,i], name="Intermediate_Input")
            model.addConstr(
                A_coeff.loc["primary", i] * x[i] <= primary_inputs.loc["primary", i],
                name="Primary_Input"
            )
            constraint_demand_lhs = gp.quicksum(z[i,k] for k in firms) + hh_demand.loc[i,:].sum()
            
            model.addConstr(
                constraint_demand_lhs <= x[i],
                name="Demand_Output"
            )

        model.optimize()
    
        if model.status == GRB.OPTIMAL:
            print("\n--- Optimization Results ---")
            print(f"Optimal Objective Value: {model.ObjVal:.4f}")
            x_results = {i: x[i].X for i in firms}
            z_results = {(i,j): z[i,j].X for i in firms for j in firms}
        
            
    
            # print("\nOptimal x_i values:")
            # for i in firms:
            #     print(f"x_{i} = {x[i].X:.4f}")

    
            # print("\nOptimal z_ij values:")
            # for i in firms:
            #     for j in firms:
            #         print(f"z_{i}{j} = {z[i,j].X:.4f}")
            return x_results, z_results
    
        elif model.status == GRB.INFEASIBLE:
            print("Model is Infeasible")
            return None, None
        elif model.status == GRB.UNBOUNDED:
            print("Model is Unbounded")
            return None, None

    except gp.GurobiError as e:
        print(f'Gurobi Error code {e.errno}: {e}')
        return None, None
    
    except Exception as e:
        print(f'An error occurred: {e}')
        return None, None


def solve_io_disruption(A_coeff, hh_demand, primary_inputs, x_mrio, z_mrio, file_handler, logger, disruption={}, alpha = {}, isSlack = 1):
    edgelist = list(z_mrio.keys())
    G = nx.DiGraph()
    G.add_edges_from(edgelist)
    nodelist= list(G)
    
    try:
        sys.stdout = file_handler.stream
        
        model = gp.Model("Flow_IO_LP_disruption")
        logger.info("Adding x variables.")
    
        x = model.addVars(nodelist, name="x", lb=0.0)
        
        
        z = model.addVars(edgelist, name="z", lb = 0.0)
        logger.info("Adding z variables.")
        
        gamma = model.addVars(nodelist, name="gamma", lb = 0.0)
        logger.info("Adding slack (g) variables.")

        max_output_obj= gp.quicksum(x[i] for i in nodelist)
        model.setObjective(max_output_obj, GRB.MAXIMIZE)
        # Add constraints
        logger.info("Adding Constraints.")
        for i in nodelist:
            in_neighbors = list(G.predecessors(i))
            if len(in_neighbors) > 0:
                neighbor_df = pd.DataFrame({"neighbor": in_neighbors})
                neighbor_df["sector"] = neighbor_df["neighbor"].str.split("_").str[-1]
                grouped = neighbor_df.groupby(by="sector")["neighbor"].apply(list).to_dict()
                for sector, nodes in grouped.items():
                    sector_input_coeff = A_coeff.loc[sector, i]
                    model.addConstr(sector_input_coeff*x[i] <= gp.quicksum(z[j,i] for j in nodes), name="L_IntInput")
                
            model.addConstr(
                A_coeff.loc["primary", i] * x[i] <= primary_inputs.loc["primary", i],
                name="Primary_Input"
            )
            out_neighbors = list(G.successors(i))
            constraint_demand_lhs = gp.quicksum(z[i,j] for j in out_neighbors ) + hh_demand.loc[i,:].sum()
            
            model.addConstr(
                constraint_demand_lhs  <= x[i] + gamma[i],
                name="Demand_Output"
            )
            # intermediate flow from firm i cannot exceed output of firm i
            model.addConstr(
                gp.quicksum(z[i,j] for j in out_neighbors) <= x[i],
                name="Outflow_Output"
            )


        # Use MRIO flows as edge-capacities
        for key, val in z_mrio.items():
            var = z[key]
            var.UB = val
            
        logger.info(f"Setting reduced capacity on the disrupted edges.")
        # disruption is a dict {(firm_i, firm_j): fraction of mrio flow}
        for key, val in disruption.items():
            z_var = z[key] 
            z_var.UB = val
        logger.info(f"Setting increased capacity on some edge-flows.")
        for key, val in alpha.items():
            z_var = z[key]
            z_var.UB = val
        
        G_max_initial = hh_demand.sum().sum()         # safe initial slack 
        logger.info(f"G_max set initially to {G_max_initial:.4f}.")
        logger.info("Adding total slack constraint")
        total_slack_constraint = model.addConstr(gp.quicksum(gamma[i] for i in nodelist) == G_max_initial, name="Total_Slack")
        epsilon = 500      # precision
        logger.info(f"Precision epsilon set to {epsilon}.")
        G_min = 0.0
        G_max = G_max_initial
        G_best = G_max
        if not isSlack:
            logger.info("Slack turned off.")
            total_slack_constraint.rhs = 0
            model.update()
            # model.setParam(GRB.Param.SolutionLimit, GRB.INFINITY)
            model.setParam(GRB.Param.TimeLimit, MAX_FEASIBILITY_TIME)
            logger.info(f"Optimizing with zero slack until time limit {MAX_FEASIBILITY_TIME}.")
            model.optimize()
            if model.status == GRB.OPTIMAL:
                logger.info(f"Optimal solution found.")
                logger.info("\n--- Optimization Results ---")
                logger.info(f"Optimal Objective Value: {model.objVal:.4f}")
                x_results = {i: x[i].X for i in nodelist}
                z_results = {(i,j): z[i,j].X for (i,j) in edgelist}
                gamma_results = {i: gamma[i].X for i in nodelist} 
                return x_results, z_results, gamma_results
            elif model.status == GRB.TIME_LIMIT and model.solCount > 0:
                logger.info("Time limit reached. Best feasible solution found.")
                logger.info("\n--- Optimization Results ---")
                logger.info(f"Optimal Objective Value: {model.objVal:.4f}")
                x_results = {i: x[i].X for i in nodelist}
                z_results = {(i,j): z[i,j].X for (i,j) in edgelist}
                gamma_results = {i: gamma[i].X for i in nodelist} 
    
                logger.info("-" * 30)
                logger.info(f"Minimum required total slack G*: {G_best:.6f}")
                return x_results, z_results, gamma_results
            else:
                logger.error(f"Gurobi failed to find a feasible solution. Gurobi status:{model.status}")
                return None, None, None 

                
                
        # if len(disruption) == 0:
        #     G_max  = G_max_initial
        #     G_best = G_max
        #     epsilon=1
    
            
            # model.update()
            # model.optimize()
            # if model.status == GRB.OPTIMAL:
            #     print(f"Optimal Objective Value: {model.objVal:.4f}")
            #     x_results = {i: x[i].X for i in nodelist}
            #     z_results = {(i,j): z[i,j].X for (i,j) in edgelist}
            #     gamma_results = {i: gamma[i].X for i in nodelist} 
            #     return x_results, z_results, gamma_results
            # elif model.status == GRB.INFEASIBLE:
            #     print(f"Infeasible!.. Aborting")
            #     return None, None, None    

        # model.setParam('OutputFlag', 0)
        # model.setParam('LogFile', 'gurobi_log.txt')
        
        # Binary search on total slack
        iteration = 0
        # Check feasibility while binary search
        
        while G_max - G_min > epsilon:
            if iteration >= MAX_ITER:
                logger.info(f"Binary search: {MAX_ITER} iteration threshold reached! Stopping.")
                break
            G_test = (G_min + G_max)/2
            iteration += 1
            total_slack_constraint.rhs = G_test
    
            model.update()
            logger.info("############################")
            logger.info(f"Iter {iteration}: G_test = {G_test:.6f}. Optimizing...")
            # model.setParam(GRB.Param.Method, 1)
            model.setParam(GRB.Param.TimeLimit, MAX_FEASIBILITY_TIME)
            # model.setParam(GRB.Param.SolutionLimit, 1)
            model.optimize()
            
            if model.status == GRB.OPTIMAL or model.solCount > 0:
                # Feasible: Try a tighter (smaller) slack budget
                G_max = G_test
                G_best = G_test
                logger.info("Optimizing complete.")
                logger.info(f"Iter {iteration}: G_test={G_test:.6f} Result-> Feasible (New G_max)")
            elif model.status == GRB.TIME_LIMIT and model.solCount == 0:
                # Assume infeasible
                logger.info(f"Time limit {MAX_FEASIBILITY_TIME} reached. Optimizing stopped.")
                G_min = G_test
                logger.info(f"Iter {iteration}: G_test={G_test:.6f} Result -> Infeasible (New G_min)")
            elif model.status == GRB.INFEASIBLE:
                # Infeasible: Need a looser (larger) slack budget
                G_min = G_test
                logger.info("Optimizing stopped. Infeasible.")
                logger.info(f"Iter {iteration}: G_test={G_test:.6f} Result -> Infeasible (New G_min)")
            else:
                # Handle other statuses (e.g., unbounded, numerical issues)
                logger.warning(f"Solver stopped with status: {model.status}")
                break
        
        
       
        # Optimizing upto time limit with best slack
        if model.status == GRB.INFEASIBLE or GRB.SOLUTION_LIMIT:
            total_slack_constraint.rhs = G_best
            model.update()
            # model.setParam(GRB.Param.SolutionLimit, GRB.INFINITY)
            model.setParam(GRB.Param.TimeLimit, MAX_FEASIBILITY_TIME)
            logger.info(f"Optimizing with best feasible slack: {G_best:.6f} until time limit {MAX_FEASIBILITY_TIME}.")
            model.optimize()
        elif model.status == GRB.OPTIMAL:
            logger.info(f"Last iter optimal ... Returning best solution.")

        # Final check before returning the optimization results

        if model.status == GRB.OPTIMAL:
            logger.info("Optimal Solution found.")
            logger.info("\n--- Optimization Results ---")
            logger.info(f"Optimal Objective Value: {model.objVal:.4f}")
            x_results = {i: x[i].X for i in nodelist}
            z_results = {(i,j): z[i,j].X for (i,j) in edgelist}
            gamma_results = {i: gamma[i].X for i in nodelist} 
            logger.info("-" * 30)
            logger.info(f"Minimum required total slack G*: {G_best:.6f}")
            return x_results, z_results, gamma_results

        elif model.status == GRB.TIME_LIMIT and model.solCount > 0:
            logger.info("Time limit reached. Best feasible solution found.")
            
            logger.info("\n--- Optimization Results ---")
            logger.info(f"Optimal Objective Value: {model.objVal:.4f}")
            x_results = {i: x[i].X for i in nodelist}
            z_results = {(i,j): z[i,j].X for (i,j) in edgelist}
            gamma_results = {i: gamma[i].X for i in nodelist} 
    
            logger.info("-" * 30)
            logger.info(f"Minimum required total slack G*: {G_best:.6f}")
            return x_results, z_results, gamma_results
        else:
            logger.error(f"Gurobi failed to find a feasible solution. Gurobi status:{model.status}")
            return None, None, None 
            
    except gp.GurobiError as e:
        logger.error(f'Gurobi Error code {e.errno}: {e}')
        return None, None
    
    except Exception as e:
        logger.error(f'An error occurred: {e}')
        return None, None
        

    

def solve_lp_io_sectorwise_model( A_coeff, hh_demand, primary_inputs, x_mrio, z_mrio):
    
    try:
        model = gp.Model("Flow_IO_LP")
        x = model.addVars(firms, name="x")
        
        for key in z_mrio.keys():
            z = model.addVars(key, name="z")
        

        objective = gp.quicksum(x[i] for i in firms)

        model.setObjective(objective, GRB.MAXIMIZE)

        # Add constraints
        for i in firms:
            for s in sectors:
                firms_in_sector = F_s[s]
                constraint_rhs = gp.quicksum(z[j,i] for j in firms_in_sector)
                constraint_lhs = A_coeff.loc[s,i]*x[i]
                model.addConstr(constraint_lhs <= constraint_rhs, name="Intermediate_Input")
            model.addConstr(
                A_coeff.loc["primary", i] * x[i] <= primary_inputs.loc["primary", i],
                name="Primary_Input"
            )
            constraint_demand_lhs = gp.quicksum(z[i,j] for j in firms) + hh_demand.loc[i,:].sum()
            
            model.addConstr(
                constraint_demand_lhs == x[i],
                name="Demand_Output"
            )



        #  Plug in mrio table to check feasibility

        # for key, val in x_mrio.items():
        #     var = x[key]
        #     var.LB = val
        #     var.UB = val
        # Upper-bound flows by MRIO values as edge-capacities and solve LP
        for key, val in z_mrio.items():
            var = z[key]
            
        #     # var.LB = val
            var.UB = val




        model.optimize()
    
        if model.status == GRB.OPTIMAL:
            print("\n--- Optimization Results ---")
            print(f"Optimal Objective Value: {model.objVal:.4f}")
            x_results = {i: x[i].X for i in firms}
            z_results = {(i,j): z[i,j].X for i in firms for j in firms}
        
            
    
            print("\nOptimal x_i values:")
            # for i in firms:
            #     print(f"x_{i} = {x[i].X:.4f}")

    
            print("\nOptimal z_ij values:")
            # for i in firms:
            #     for j in firms:
            #         print(f"z_{i}{j} = {z[i,j].X:.4f}")
            return x_results, z_results
    
        elif model.status == GRB.INFEASIBLE:
            print("Model is Infeasible")
            return None, None
        elif model.status == GRB.UNBOUNDED:
            print("Model is Unbounded")
            return None, None

    except gp.GurobiError as e:
        print(f'Gurobi Error code {e.errno}: {e}')
        return None, None
    
    except Exception as e:
        print(f'An error occurred: {e}')
        return None, None


def main(args):
    
    logger = logging.getLogger("gurobi")
    logger.setLevel(logging.INFO)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  
    logfilename = f"../logs/lp_io_disruption_t{args.threshold}_d{args.disr_delta}_alpha{args.alpha_desc}_{args.alpha}_{timestamp}.log"
    handler = logging.FileHandler(logfilename)
    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    logger.info(f"Threshold: {args.threshold}")
    firms, regions, sectors, A_coeff, hh_demand, primary_inputs, flow_mat= load_data(args.threshold)
    logger.info("Data loaded.")
    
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

    # Increase flow capacity using alpha

    alpha_rows = flow_mat.index.isin(["bra_osd"])
    alpha_cols = flow_mat.columns.str.startswith("chn_")
    alpha_sub_flow_mat = flow_mat.loc[alpha_rows, alpha_cols]
    alpha_edges = alpha_sub_flow_mat.stack().rename("weight")
    alpha_edges = alpha_edges[alpha_edges > 0]
    alpha_pct = args.alpha
    alpha_dict = alpha_edges.to_dict()
    logger.info(f"Selected edges for adding capacitiy: {alpha_dict}\n Length:{len(alpha_dict)}")
    alpha_capacities = {key : (1+alpha_pct)*val for key, val in alpha_dict.items()}
    logger.info(f"Capacity increases: {alpha_capacities}.")
    

    
    logger.info("Starting the LP solver.")

    x_star, z_star, gamma_results = solve_io_disruption(A_coeff, hh_demand, primary_inputs, x_mrio, z_mrio, handler, logger, disruption, alpha_capacities, isSlack=args.slack)
    
    
    results_dict = {
        'delta': disr_delta,
        'disruption': disruption,
        'alpha': args.alpha,
        'x_star': x_star,
        'z_star': z_star,
        'gamma_results': gamma_results
    }
    with open(f"../results/results_disruption_network_with_edge_capacities_t{args.threshold}musd_d{disr_delta}_alpha{args.alpha_desc}_{args.alpha}_time{timestamp}.pkl", "wb") as fin:
        dump(results_dict, fin)
    print(f"Log file '{logfilename}' created successfully with combined output.")
    return 
    #compare with equilibrium flow

    



if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--threshold", type=float, default=1, help="Flow threshold below which edges are dropped.")
    parser.add_argument("--slack", type=int, default=1, help="1: Allow demand slack, 0: No slack.")
    parser.add_argument("--disr_delta", type=float, default=0.5, help="fraction of flow disrupted.")
    parser.add_argument("--alpha_desc", type=str, default="global", help="Edge flow capacity parameter description.")
    parser.add_argument("--alpha", type=float, default=0, help="Edge flow capacity parameter.")
    args = parser.parse_args()
    main(args)
            
        
        
        
        

        
         

    
