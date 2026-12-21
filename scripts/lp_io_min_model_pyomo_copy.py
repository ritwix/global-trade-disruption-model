from pyomo.opt import SolverFactory, SolverStatus, TerminationCondition
import pyomo.environ as pe
from load_data import load_data



model = pe.ConcreteModel()

firm_nodes, hh_nodes, int_edges, final_edges, sectors, A_cf, primary_cf, primary_inputs, z_mrio, h_mrio, sector_dict = load_data()

W_max = 1e2

# =============================================================================
# SETS
# =============================================================================
model.F = pe.Set(
    initialize=firm_nodes, 
    doc="Set of all individual producing firms or industry nodes in the network. Each node is a (country, sector) pair." 
    "From Global Trade Analysis Project (GTAP-12): Countries are Regions in https://www.gtap.agecon.purdue.edu/databases/regions.aspx"
    "Sector descriptions are found here. https://www.gtap.agecon.purdue.edu/databases/contribute/detailedsector.asp"
)
model.H = pe.Set(
    initialize=hh_nodes, 
    doc="Set of all household or final demand nodes consuming final goods. Each node is a final demand region, i.e., a country."
    "From Global Trade Analysis Project (GTAP-12): Countries are Regions in https://www.gtap.agecon.purdue.edu/databases/regions.aspx"
)
model.E_I = pe.Set(
    initialize=int_edges, 
    dimen=2, 
    doc="Set of directed edges (j, i) representing intermediate supply links between firms."
)
model.E_H = pe.Set(
    initialize=final_edges, 
    dimen=2, 
    doc="Set of directed edges (i, r) representing final demand supply links from firm nodes to final demand nodes."
)
model.S = pe.Set(
    initialize=sectors, 
    doc="Set of economic macro-sectors or product types that partition firm set."
    "Sector descriptions are found here. https://www.gtap.agecon.purdue.edu/databases/contribute/detailedsector.asp"
)

# =============================================================================
# PARAMETERS
# =============================================================================
model.A = pe.Param(
    model.S, model.F, 
    mutable=False, 
    initialize=A_cf,
    doc="Leontief input coefficient matrix. Amount of input from sector S required per unit of output of firm i."
)
model.B = pe.Param(
    model.F, 
    mutable=False, 
    initialize=primary_cf,
    doc="Primary input coefficient vector. Units of non-produced resource (e.g., labor, land) required per unit of output of firm i."
)
model.primary_inp = pe.Param(
    model.F, 
    mutable=True, 
    initialize=primary_inputs,
    doc="Upper capacity limit of primary input resources available to each firm i."
)
model.Z_mrio = pe.Param(
    model.E_I, 
    mutable=True, 
    initialize=z_mrio,
    doc="Baseline intermediate flow capacities along supply edge (j, i) under normal conditions."
)
model.H_mrio = pe.Param(
    model.E_H, 
    mutable=True, 
    initialize=h_mrio,
    doc="Baseline final demand capacities along edge (i, r) under normal conditions."
)
model.W_max = pe.Param(
    initialize=W_max, 
    mutable=True,
    doc="Uniform global scalar upper bound for the maximum allowed wasted input flow per sector-firm layer."
)
model.lambda1 = pe.Param(
    initialize=1.0, 
    mutable=True,
    doc="Objective function weight tracking incentive/preference for maintaining intermediate supply flows."
)
model.lambda2 = pe.Param(
    initialize=1.0, 
    mutable=True,
    doc="Objective function weight tracking incentive/preference for meeting household final demand flows."
)
model.lambda3 = pe.Param(
    initialize=1e-06, 
    mutable=True,
    doc="Penalty cost weight penalized against unmatched or wasted input combinations in Leontief production."
)

# =============================================================================
# VARIABLES
# =============================================================================
model.x = pe.Var(
    model.F, 
    domain=pe.NonNegativeReals,
    doc="Decision variable tracking gross economic production output for each firm i."
)

def z_bounds_rule(m, i, j):
    '''
    Intermediate demand flows are bounded by capacities, by default, the baseline values.
    '''
    return (0, m.Z_mrio[i, j])
model.z = pe.Var(
    model.E_I, 
    bounds=z_bounds_rule,
    doc="Decision variable tracking the allocated volume of intermediate flow along edge (i, j)."
)

def h_bounds_rule(m, i, j):
    '''
    Final demand flows are bounded by capacities, by default, the baseline values.
    '''
    return (0, m.H_mrio[i, j])
model.h = pe.Var(
    model.E_H, 
    bounds=h_bounds_rule,
    doc="Decision variable tracking the allocated volume of final demand flow along edge (i, j)."
)

def e_bounds_rule(m, S, i):
    '''
    Each wasted flow slack is bounded by some bound W_max to reduce approximation error of the Leontief equilibrium."
    '''
    return (0, m.W_max)
model.epsilon = pe.Var(
    model.S, model.F, 
    bounds=e_bounds_rule,
    doc="Slack decision variable capturing input shortfalls or wasted material combinations failing to match Leontief ratios."
)

# =============================================================================
# OBJECTIVE
# =============================================================================
def obj_rule(m):
    prod_inc = sum(m.x[i] for i in m.F)
    inter_inc = m.lambda1 * sum(m.z[j, k] for (j, k) in m.E_I)
    final_inc = m.lambda2 * sum(m.h[l, r] for (l, r) in m.E_H)
    w_penalty = m.lambda3 * sum(m.epsilon[S, firm] for S in m.S for firm in m.F)
    return prod_inc + inter_inc + final_inc - w_penalty

model.obj = pe.Objective(
    rule=obj_rule, 
    sense=pe.maximize,
    doc="Maximizes total gross production, economic flow vitality, while penalizing structural input wastes."
)

# =============================================================================
# CONSTRAINTS
# =============================================================================
def leontief_int_rule(m, S, i):
    # Filter out firms belongs to sector S supplying firm i
    firms_Si = [firm for firm in sector_dict[S] if (firm, i) in m.E_I]
    if len(firms_Si) == 0:
        return pe.Constraint.Skip
    
    # Structural Leontief constraint tracking inputs required versus inputs received
    return m.A[S, i] * m.x[i] + m.epsilon[S, i] <= sum(m.z[j, i] for j in firms_Si)
    
model.leontief_int_con = pe.Constraint(
    model.S, model.F, 
    rule=leontief_int_rule,
    doc="Ensures total incoming sector intermediate flows satisfy minimum Leontief recipe requirements for firm production."
)

def leontief_prim_rule(m, i):
    return m.B[i] * m.x[i] <= m.primary_inp[i]

model.leontief_prim_con = pe.Constraint(
    model.F, 
    rule=leontief_prim_rule,
    doc="Caps gross production based on exogenous non-produced primary resource availability constraints."
)

def cons_flow_rule(m, i):
    # Use distinct dummy names (u, j) and (u, r) to prevent shadowing the outer function parameter 'i'
    out_inter = sum(m.z[u, j] for (u, j) in m.E_I if u == i)
    out_final = sum(m.h[u, r] for (u, r) in m.E_H if u == i)
    return out_inter + out_final == m.x[i]

model.cons_flow_con = pe.Constraint(
    model.F, 
    rule=cons_flow_rule,
    doc="Conservation of flow: Outgoing intermediate and final demand flows must equal total production output."
)

solver = SolverFactory('gurobi') # only gurobi is available in
solver.options['TimeLimit'] = 3600 # 5 min time limit
results = solver.solve(model , tee = False ) # tee must be False to suppress solver output , otherwise the output is overwhelming
print ("Solver Status: " , results.solver.status)
if (results.solver.status != SolverStatus.ok):
    print('Check solver. Not ok.')


print ("Termination Condition: " , results.solver.termination_condition)




if results.solver.termination_condition == TerminationCondition.optimal :    
    print('Optimal Objective Value: '. pe.value(model.obj))
    
else :
    print("Model is infeasible or unbounded")