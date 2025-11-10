import numpy as np #fix the basisi none basisis and do a pdf 

def build_objective_row(n):
    z = np.zeros(n)
    for i in range(n):
        a=-1*float(input(f'Input your coeff x{i+1}: '))
        if a == 0:
            z[i]=0.0
        else:
            z[i]=a
    return z

def build_constraints(m,n):
    const = np.zeros((m,n))
    sol = np.zeros(m+1)
    signs = ['']*(m)
    for i in range (m):
        for j in range (n):
            const[i,j]=float(input(f'Pls input ur construction number {i+1} coeff x{j+1}: '))
        signs[i] = input('Pls input signs(≤, ≥, =): ').strip()
        sol[i+1]=float(input(f'Pls input ur RHS of const {i+1}: '))
    sol = sol.reshape(-1, 1)
    return const,sol,signs

def classify_constraints(signs):
    s=signs.count('≤')
    r=signs.count('≥')
    a=signs.count('≥')+signs.count('=')
    total_extra=s+r+a
    return total_extra,s,r,a

def build_extra_variables_matrix(m,total_extra,signs,s,r):
    A_extra = np.zeros((m+1,total_extra))
    begin_s=0
    begin_r = s
    begin_a=s+r
    s_idx = 0
    r_idx = 0
    a_idx = 0
    basis = [None]*m
    for i in range(1,m+1):
        op = signs[i-1]

        if op == '≤':
            col = begin_s+s_idx
            A_extra[i,col]=1.0
            basis[i-1] = col 
            s_idx += 1
        elif op == '≥':
            col1 = begin_r+r_idx
            col2 = begin_a+a_idx
            A_extra[i,col1]=-1.0
            A_extra[i,col2]=1.0
            basis[i-1] = col2
            r_idx += 1
            a_idx += 1

        elif op == '=':
            col = begin_a+a_idx
            A_extra[i,col]=1.0
            basis[i-1] = col 
            a_idx += 1
    a_cnt = a_idx
    return A_extra, begin_a, a_cnt, basis

def pick_M(A_extra, b, c_pos, 
           base=1_000_000.0,    
           alpha=1e5,            
           S_ok=1e3,              
           M_cap=1e12):         
    # Compute problem scale S = max(|A|, |b|, |c|)
    Amax = float(np.max(np.abs(A_extra))) if A_extra.size else 1.0
    bvec = b.reshape(-1) if b.ndim == 2 else b
    Bmax = float(np.max(np.abs(bvec[1:] if bvec.size > 1 else bvec))) if bvec.size else 1.0
    Cmax = float(np.max(np.abs(c_pos))) if c_pos.size else 1.0
    S = max(1.0, Amax, Bmax, Cmax)

    if S <= S_ok:
        return base                       # small/classroom scale → stick to 1e6
    # Large scale → bump proportionally (but keep within [base, M_cap])
    M = max(base, alpha * S)
    return min(M, M_cap)

def puttingM(A_extra,M,begin_a,a_count):
    A_extra[0, begin_a : begin_a + a_count]=M
    return A_extra

def table(z, const, A_extra,sol):
    B = np.vstack((z,const))
    D = np.concatenate((B,A_extra), axis=1)
    C = np.concatenate((D,sol), axis=1)
    return C 


def build_var_names(n, s, r, a_cnt):
    names = [f"x{j+1}" for j in range(n)]
    names += [f"s{j+1}" for j in range(s)]
    names += [f"r{j+1}" for j in range(r)]
    names += [f"a{j+1}" for j in range(a_cnt)]
    names += ["RHS"]
    return names

def converting_M_to_0(C,m,begin_a,a_cnt,M,basis):
    for i in range(1, m + 1):
        bcol_extras = basis[i-1]
        if bcol_extras is not None and bcol_extras >= begin_a:
            C[0, :] -= M * C[i, :]
    return C

big_neg_num = 1e-9

def choose_maximum_neg(table):
    obj = table[0, :-1]
    negs=[]
    for i,v in enumerate(obj):
        if v <= big_neg_num:
            negs.append(i)

    if not negs:
        return None
    minval = min(obj[i] for i in negs)
    return min(i for i in negs if obj[i] <= minval+big_neg_num)

def choose_minimal_pos(table, col):
    m = table.shape[0]-1 #with out z value 
    pos_rat = []
    index = []

    for i in range (1, m+1):
        a = table[i, col]
        if a > big_neg_num:
            ratio = table[i, -1] / a
            if ratio > -big_neg_num:  # Avoid negative ratios
                pos_rat.append(ratio)
                index.append(i)
    if not pos_rat:
        print("No valid pivot row found (unbounded solution)")
        return None
        
    min_rat = min(pos_rat)

    valid_indices = [idx for j, idx in enumerate(index) if abs(pos_rat[j] - min_rat) < big_neg_num]
    return min(valid_indices) if valid_indices else None
    #return min(index[j] for j, v in enumerate(pos_rat) if abs(pos_rat[j] - min_rat) < big_neg_num)

def pivot_col_to_1and0(table, row, col):
    pivot = table[row, col]
    table[row, : ] = table[row, :]/pivot
    m, n = table.shape
    for i in range(m):
        if i==row:
            continue # if it is owr row that we do gaussian_elimination so just skip it
        ge = table[i, col]
        if abs(ge) > big_neg_num:#?????
            table[i, : ] -= ge*table[row, :]
        table[np.abs(table) < 1e-12] = 0.0 #?????

def printing_iteration(table, basis, names):
    m=table.shape[0]-1 #without z row
    n=table.shape[1]-1 #without value of funct and const

    val = np.zeros(len(names)-1)#without right hand side 
    for i in range(1,m+1): #why we start from 1 bc of 0 is the obj function row
        col=basis[i-1]
        if col is not None:
            val[col]=table[i,-1]
    
    basis_arg = []
    for i in range(1,m+1):
        if basis[i-1] is not None:
            basis_arg.append(f'{names[basis[i-1]]}={table[i,-1]:.7g}')
    not_basis_arg =[]
    for j in range(len(names)-1):#without rhs
        if j not in basis:
            not_basis_arg.append(f'{names[j]}=0')   

    z_val = table[0,-1]
    print("  Basic:   " + ", ".join(basis_arg))
    print("  Nonbasic:" + (", ".join(not_basis_arg) if not_basis_arg else " (none)"))
    print(f"  z = {z_val:.7g}\n")

    print(f"{'Variable':<12}" + "  ".join(f"{name:>8}" for name in names[0:])) # <12 means 12 times lefter 8> righter
    for i in range(m + 1): 
        row = table[i, :]
        label = names[basis[i - 1]] if i != 0 else "Z"  
        print(f"{label:<12} " + "  ".join(f"{value:8.3f}" for value in row))#8.3 8 san 3 decimal oryn
    print("\n")

def run_simplex_max(num_vars, num_constraints):
    # Step 1: Get initial tableau
    z_row = build_objective_row(num_vars)
    A_matrix, rhs_column, signs = build_constraints(num_constraints, num_vars)
    
    # Normalize operators to handle both ASCII (<=, >=) and Unicode (≤, ≥)
    signs = [s.strip().replace('<=', '≤').replace('>=', '≥') for s in signs]
    print("Constraint signs:", signs)
    
    # Classify constraints: count slack, surplus, artificial
    total_extra, num_slack, num_surplus, num_artificial = classify_constraints(signs)
    
    # Build matrix for additional (slack/surplus/artificial) variables
    extras_matrix, start_artificial, artificial_count, basis = build_extra_variables_matrix(
        num_constraints, total_extra, signs, num_slack, num_surplus
    )
    
    # Compute Big-M value automatically
    c_positive = -z_row[0]  # since z_row stores -c
    M_value = pick_M(extras_matrix, rhs_column, c_positive)
    print(f"Using Big-M value: {M_value}")
    
    # Apply Big-M to artificial variable columns in extras
    extras_matrix = puttingM(extras_matrix, M_value, start_artificial, artificial_count)
    
    # Merge all into the initial tableau
    tableau = table(z_row, A_matrix, extras_matrix, rhs_column)
    
    # Print initial tableau
    printing_iteration(tableau, basis, build_var_names(num_vars, num_slack, num_surplus, num_artificial))
    
    # Step 2: Run Simplex iterations
    while True:
        # Step 2a: Check for optimality (if no negative values in the objective row)
        pivot_col = choose_maximum_neg(tableau)
        if pivot_col is None:
            print("\nOptimal solution reached!")
            break
        
        # Step 2b: Find the pivot row
        pivot_row = choose_minimal_pos(tableau, pivot_col)
        if pivot_row is None:
            print("Unbounded solution!")
            break
        
        # Step 2c: Pivot around the selected pivot element
        pivot_col_to_1and0(tableau, pivot_row, pivot_col)
        
        # Step 2d: Update the basis (replace leaving variable with entering variable)
        leaving_var_idx = basis[pivot_row - 1]  # Index of the leaving variable
        basis[pivot_row - 1] = pivot_col  # Update basis with entering variable index
        
        # Step 2e: Apply the Big-M corrections (if necessary) with updated basis
        tableau = converting_M_to_0(tableau, num_constraints, start_artificial, artificial_count, M_value, basis)
        
        # Step 3: Print the tableau after the iteration
        printing_iteration(tableau, basis, build_var_names(num_vars, num_slack, num_surplus, num_artificial))

'''def run_simplex_max(num_vars, num_constraints):
    # Step 1: Get initial tableau
    z_row = build_objective_row(num_vars)
    A_matrix, rhs_column, signs = build_constraints(num_constraints, num_vars)
    
    # Normalize operators to handle both ASCII (<=, >=) and Unicode (≤, ≥)
    signs = [s.strip().replace('<=', '≤').replace('>=', '≥') for s in signs]
    print("Constraint signs:", signs)
    
    # Classify constraints: count slack, surplus, artificial
    total_extra, num_slack, num_surplus, num_artificial = classify_constraints(signs)
    
    # Build matrix for additional (slack/surplus/artificial) variables
    extras_matrix, start_artificial, artificial_count, basis = build_extra_variables_matrix(
        num_constraints, total_extra, signs, num_slack, num_surplus
    )
    
    # Compute Big-M value automatically
    c_positive = -z_row[0]  # since z_row stores -c
    M_value = pick_M(extras_matrix, rhs_column, c_positive)
    print(f"Using Big-M value: {M_value}")
    
    # Apply Big-M to artificial variable columns in extras
    extras_matrix = puttingM(extras_matrix, M_value, start_artificial, artificial_count)
    
    # Merge all into the initial tableau
    tableau = table(z_row, A_matrix, extras_matrix, rhs_column)
    
    # Print initial tableau
    printing_iteration(tableau, basis, build_var_names(num_vars, num_slack, num_surplus, num_artificial))
    
    # Step 2: Run Simplex iterations
    while True:
        # Step 2a: Check for optimality (if no negative values in the objective row)
        pivot_col = choose_maximum_neg(tableau)
        if pivot_col is None:
            print("\nOptimal solution reached!")
            break
        
        # Step 2b: Find the pivot row
        pivot_row = choose_minimal_pos(tableau, pivot_col)
        if pivot_row is None:
            print("Unbounded solution!")
            break
        
        # Step 2c: Pivot around the selected pivot element
        pivot_col_to_1and0(tableau, pivot_row, pivot_col)
        
        # Step 2d: Apply the Big-M corrections (if necessary)
        tableau = converting_M_to_0(tableau, num_constraints, start_artificial, artificial_count, M_value, basis)
        
        # Step 3: Print the tableau after the iteration
        printing_iteration(tableau, basis, build_var_names(num_vars, num_slack, num_surplus, num_artificial))
'''
# --- Example Call ---
num_vars = 2  # Number of decision variables
num_constraints = 2  # Number of constraints
run_simplex_max(num_vars, num_constraints)





    

'''

# ---- MAIN PROGRAM ----

num_vars = int(input("Enter number of variables (n): "))
z_row = build_objective_row(num_vars)

num_constraints = int(input("Enter number of constraints (m): "))
A_matrix, rhs_column, signs = build_constraints(num_constraints, num_vars)

# Normalize operators to handle both ASCII (<=, >=) and Unicode (≤, ≥)
signs = [s.strip().replace('<=', '≤').replace('>=', '≥') for s in signs]
print("Constraint signs:", signs)

# Classify constraints: count slack, surplus, artificial
total_extra, num_slack, num_surplus, num_artificial = classify_constraints(signs)

# Build matrix for additional (slack/surplus/artificial) variables
extras_matrix, start_artificial, artificial_count,basis = build_extra_variables_matrix(
    num_constraints, total_extra, signs, num_slack, num_surplus
)
print(basis)
# Compute Big-M value automatically
c_positive = -z_row[0]  # since z_row stores -c
M_value = pick_M(extras_matrix, rhs_column, c_positive)
print(f"Using Big-M value: {M_value}")
np.set_printoptions(precision=2, suppress=True)
# Apply Big-M to artificial variable columns in extras
extras_matrix = puttingM(extras_matrix, M_value, start_artificial, artificial_count)
var_names = build_var_names(num_vars, num_slack, num_surplus, num_artificial)

tableau = table(z_row, A_matrix, extras_matrix, rhs_column)


print("\nInitial tableau:")
print("       ", "  ".join(f"{v:>8}" for v in var_names))
for i, row in enumerate(tableau):
    j=num_vars
    if i==0:
        label = "Z "
    else:
        b_index = basis[i-1]+num_vars
        if b_index is not None and b_index < len(var_names) - 1:
            label = var_names[b_index]
        else:
            label = f"R{i}"
    print(f"{label:>3}  " + "  ".join(f"{val:8.2f}" for val in row))



table_0 = converting_M_to_0(tableau,num_constraints,start_artificial,artificial_count,M_value,basis)

print("\nIter 0 tableau:")
print("       ", "  ".join(f"{v:>8}" for v in var_names))
for i, row in enumerate(table_0):
    label = "Z " if i == 0 else f"R{i:<2}"
    print(f"{label:>3}  " + "  ".join(f"{val:8.2f}" for val in row))'''
