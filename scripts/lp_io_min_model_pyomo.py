from pyomo.environ import pe

def load_data():
    sector_df = pd.DataFrame({'firm': firm_nodes})
    sector_df['sector'] = sector_df['firm'].str.slice(-3)
    sector_dict = sector_df.groupby(by='sector')['firm'].apply(list).to_dict()


model = pe.ConcreteModel()


firm_nodes, hh_nodes, int_edges, final_edges, sectors, A_cf, primary_cf, primary_inputs, z_mrio, h_mrio, sector_dict = load_data()

W_max = 1e2

# SETS
model.F = pe.Set(initialize = firm_nodes,)
model.H = pe.Set(initialize = hh_nodes)
model.E_I = pe.Set(initialize = int_edges, dimen = 2)
model.E_H = pe.Set(initialize = final_edges, dimen = 2)
model.S = pe.Set(initialize = sectors)





# PARAMETERS
# TODO: ADD Doc strings to parameters to facilitate model description creation
model.A = pe.Param(model.S, model.F, mutable = False, initialize = A_cf)
model.B = pe.Param(model.F, mutable=False, initialize = primary_cf)
model.primary_inp = pe.Param(model.F, mutable=True, initialize = primary_inputs)
model.Z_mrio  = pe.Param(model.E_I, mutable = True, initialize = z_mrio)
model.H_mrio = pe.Param(model.E_H, mutable = True, initialize = h_mrio)
model.W_max = pe.Param(initialize=W_max, mutable = True)
model.lambda1 = pe.Param(initialize=1.0, mutable=True)
model.lambda2 = pe.Param(initialize=1.0, mutable=True)
model.lambda3 = pe.Param(initialize=1e-06, mutable=True)


# VARIABLES

model.x = pe.Var(model.F, domain= pe.NonNegativeReals)   # production

def z_bounds_rule(m, i, j):
    return (0, m.Z_mrio[i, j])
model.z = pe.Var(model.E_I, bounds = z_bounds_rule)   # intermediate flows

def h_bounds_rule(m, i, j):
    return (0, m.H_mrio[i, j])
model.h = pe.Var(model.E_H, bounds = h_bounds_rule)   # final demand flows

def e_bounds_rule(m, S, i):
    return (0, m.W_max)
model.epsilon = pe.Var(model.S, model.F, bounds = e_bounds_rule)   # max allowed wasted input flows


#  OBJECTIVE
def obj_rule(m):
    prod_inc = sum(m.x[i] for i in m.F)
    inter_inc = m.lambda1 * sum(m.z[j,k] for (j, k) in m.E_I)
    final_inc = m.lambda2 * sum(m.h[l,r] for (l, r) in m.E_H)
    w_penalty = m.lambda3 * sum(m.epsilon[S, firm] for S in m.S for firm in m.F)
    return prod_inc + inter_inc + final_inc - w_penalty

model.obj = pe.Objective(rule = obj_rule, sense = pe.maximize)


def leontief_int_rule(m, S, i):
    firms_Si = [firm for firm in sector_dict[S] if (firm, i) in m.E_I]
    if len(firms_Si) == 0:
        return pe.Constraint.Skip
    
    return m.A[S,i]*m.x[i] + m.epsilon[S,i] <= sum(m.z[j,i] for j in firms_Si)
    
model.leontief_int_con = pe.Constraint(model.S, model.F, rule = leontief_int_rule)

def leontief_prim_rule(m, i):
    return m.B[i]*m.x[i] <= m.primary_inp[i]

model.leontief_prim_con = pe.Constraint(model.F, rule = leontief_prim_rule)

def cons_flow_rule(m, i):
    out_inter = sum(m.z[u, j] for (u, j) in m.E_I if u == i)
    out_final = sum(m.h[v, r] for (v, r) in m.E_H if v == i)
    return out_inter + out_final == m.x[i]

model.cons_flow_con = pe.Constraint(model.F, rule= cons_flow_rule)







# CONSTRAINTS













    