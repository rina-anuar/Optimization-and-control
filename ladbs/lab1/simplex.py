import numpy as np

def build_objective_row(n):
    z = np.zeros(n)
    for i in range(n):
        a = -1 * float(input(f'Input your coeff x{i+1}: '))
        if a == 0:
            z[i] = 0.0
        else:
            z[i] = a
    return z

def build_constraints(m, n):
    const = np.zeros((m, n))
    sol = np.zeros(m + 1)
    signs = [''] * m
    for i in range(m):
        for j in range(n):
            const[i, j] = float(input(f'Pls input ur construction number {i+1} coeff x{j+1}: '))
        signs[i] = input('Pls input signs(≤, ≥, =): ').strip()
        sol[i + 1] = float(input(f'Pls input ur RHS of const {i+1}: '))
    sol = sol.reshape(-1, 1)
    return const, sol, signs

def classify_constraints(signs):
    s = signs.count('≤')
    r = signs.count('≥')
    a = signs.count('≥') + signs.count('=')
    total_extra = s + r + a
    return total_extra, s, r, a

def build_extra_variables_matrix(m, total_extra, signs, s, r):
    A_extra = np.zeros((m + 1, total_extra))
    begin_s = 0
    begin_r = s
    begin_a = s + r
    s_idx = 0
    r_idx = 0
    a_idx = 0
    basis = [None] * m
    for i in range(1, m + 1):
        op = signs[i - 1]

        if op == '≤':
            col = begin_s + s_idx
            A_extra[i, col] = 1.0
            basis[i - 1] = col
            s_idx += 1
        elif op == '≥':
            col1 = begin_r + r_idx
            col2 = begin_a + a_idx
            A_extra[i, col1] = -1.0
            A_extra[i, col2] = 1.0
            basis[i - 1] = col2
            r_idx += 1
            a_idx += 1

        elif op == '=':
            col = begin_a + a_idx
            A_extra[i, col] = 1.0
            basis[i - 1] = col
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

def puttingM(A_extra, M, begin_a, a_count):
    A_extra[0, begin_a:begin_a + a_count] = M
    return A_extra

def table(z, const, A_extra, sol):
    B = np.vstack((z, const))
    D = np.concatenate((B, A_extra), axis=1)
    C = np.concatenate((D, sol), axis=1)
    return C 

def build_var_names(n, s, r, a_cnt):
    names = [f"x{j + 1}" for j in range(n)]
    names += [f"s{j + 1}" for j in range(s)]
    names += [f"r{j + 1}" for j in range(r)]
    names += [f"a{j + 1}" for j in range(a_cnt)]
    names += ["RHS"]
    return names

def converting_M_to_0(C, m, begin_a, a_cnt, M, basis):
    for i in range(1, m + 1):
        bcol_extras = basis[i - 1]
        if bcol_extras is not None and bcol_extras >= begin_a:
            C[0, :] -= M * C[i, :]
    return C

def choose_maximum_neg(table):
    obj = table[0, :-1]
    negs = []
    for i, v in enumerate(obj):
        if v <= -1e-9:
            negs.append(i)

    if not negs:
        return None
    minval = min(obj[i] for i in negs)
    return min(i for i in negs if obj[i] <= minval + 1e-9)

def choose_minimal_pos(table, col):
    m = table.shape[0] - 1
    pos_rat = []
    index = []

    for i in range(1, m + 1):
        a = table[i, col]
        if a > 1e-9:
            pos_rat.append(table[i, -1] / a)
            index.append(i)
    if not index:
        return None
    min_rat = min(pos_rat)
    return min(index[j] for j, v in enumerate(pos_rat) if index[j] <= min_rat + 1e-9)

def pivot_col_to_1and0(table, row, col):
    pivot = table[row, col]
    table[row, :] = table[row, :] / pivot
    m, n = table.shape
    for i in range(m):
        if i == row:
            continue
        ge = table[i, col]
        if abs(ge) > 1e-9:
            table[i, :] -= ge * table[row, :]
    table[np.abs(table) < 1e-12] = 0.0

def printing_iteration(table, basis, names):
    m = table.shape[0] - 1
    n = table.shape[1] - 1

    val = np.zeros(len(names) - 1)
    for i in range(1, m + 1):
        col = basis[i - 1]
        if col is not None:
            val[col] = table[i, -1]
    
    basis_arg = []
    for i in range(1, m + 1):
        if basis[i - 1] is not None:
            basis_arg.append(f'{names[basis[i - 1]]}={table[i, -1]:.7g}')
    not_basis_arg = []
    for j in range(len(names) - 1):
        if j not in basis:
            not_basis_arg.append(f'{names[j]}=0')

    z_val = table[0, -1]
    print("  Basic:   " + ", ".join(basis_arg))
    print("  Nonbasic:" + (", ".join(not_basis_arg) if not_basis_arg else " (none)"))
    print(f"  z = {z_val:.7g}\n")

    print(f"{'Variable':<12}" + "  ".join(f"{name:>8}" for name in names[0:]))
    for i in range(m + 1):
        row = table[i, :]
        label = names[basis[i - 1]] if i != 0 else "Z"
        print(f"{label:<12} " + "  ".join(f"{value:8.3f}" for value in row))
    print("\n")

def run_simplex_max(num_vars, num_constraints):
    z_row = build_objective_row(num_vars)
    A_matrix, rhs_column, signs = build_constraints(num_constraints, num_vars)
    
    signs = [s.strip().replace('<=', '≤').replace('>=', '≥') for s in signs]
    print("Constraint signs:", signs)
    
    total_extra, num_slack, num_surplus, num_artificial = classify_constraints(signs)
    
    extras_matrix, start_artificial, artificial_count, basis = build_extra_variables_matrix(
        num_constraints, total_extra, signs, num_slack, num_surplus
    )
    
    c_positive = -z_row[0]
    M_value = pick_M(extras_matrix, rhs_column, c_positive)
    print(f"Using Big-M value: {M_value}")
    
    extras_matrix = puttingM(extras_matrix, M_value, start_artificial, artificial_count)
    
    tableau = table(z_row, A_matrix, extras_matrix, rhs_column)
    
    printing_iteration(tableau, basis, build_var_names(num_vars, num_slack, num_surplus, num_artificial))
    
    while True:
        pivot_col = choose_maximum_neg(tableau)
        if pivot_col is None:
            print("\nOptimal solution reached!")
            break
        
        pivot_row = choose_minimal_pos(tableau, pivot_col)
        if pivot_row is None:
            print("Unbounded solution!")
            break
        
        print(f"Pivot: Entering col {pivot_col}, Leaving row {pivot_row}")
        
        pivot_col_to_1and0(tableau, pivot_row, pivot_col)
        
        leaving_var_idx = basis[pivot_row - 1]
        basis[pivot_row - 1] = pivot_col
        print("Updated basis:", [build_var_names(num_vars, num_slack, num_surplus, artificial_count)[i] for i in basis if i is not None])
        
        tableau = converting_M_to_0(tableau, num_constraints, start_artificial, artificial_count, M_value, basis)
        
        printing_iteration(tableau, basis, build_var_names(num_vars, num_slack, num_surplus, num_artificial))

num_vars = 2
num_constraints = 2
run_simplex_max(num_vars, num_constraints)
