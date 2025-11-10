import numpy as np


def build_objective_row(n):
    z = np.zeros(n)
    for i in range(n):
        a = -1.0 * float(input(f'Input your coeff x{i+1}: '))
        z[i] = a
    return z

def build_constraints(m, n):
    A = np.zeros((m, n))
    b = np.zeros(m + 1)
    signs = [''] * m
    for i in range(m):
        for j in range(n):
            A[i, j] = float(input(f'Pls input ur construction number {i+1} coeff x{j+1}: '))
        signs[i] = input('Pls input signs(≤, ≥, =): ').strip()
        b[i + 1] = float(input(f'Pls input ur RHS of const {i+1}: '))
    return A, b.reshape(-1, 1), signs #reshape(-1, 1) - transpose


def classify_constraints(signs):
    s = signs.count('≤')                  # slack
    r = signs.count('≥')                  # surplus
    a = signs.count('≥') + signs.count('=')  # artificial
    return s + r + a, s, r, a

def build_extra_variables_matrix(m, n, total_extra, signs, s, r):
    A_extra = np.zeros((m + 1, total_extra))
    begin_s = 0
    begin_r = s
    begin_a = s + r

    s_idx = r_idx = a_idx = 0
    basis = [None] * m

    for i in range(1, m + 1):
        op = signs[i - 1]
        if op == '≤':
            col = begin_s + s_idx
            A_extra[i, col] = 1.0
            basis[i - 1] = n + col                    
            s_idx += 1

        elif op == '≥':
            col1 = begin_r + r_idx
            col2 = begin_a + a_idx
            A_extra[i, col1] = -1.0
            A_extra[i, col2] = 1.0
            basis[i - 1] = n + col2                    
            r_idx += 1
            a_idx += 1

        elif op == '=':
            col = begin_a + a_idx
            A_extra[i, col] = 1.0
            basis[i - 1] = n + col                    
            a_idx += 1

    return A_extra, begin_a, a_idx, basis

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
        return base                     
    M = max(base, alpha * S)
    return min(M, M_cap)


def puttingM(A_extra, M, begin_a, a_count):
    if a_count > 0:
        A_extra[0, begin_a:begin_a + a_count] = M
    return A_extra

def table(z, A, A_extra, b):
    top = np.vstack((z, A))
    left = np.concatenate((top, A_extra), axis=1)
    return np.concatenate((left, b), axis=1)

def build_var_names(n, s, r, a_cnt):
    names = [f"x{j+1}" for j in range(n)]
    names += [f"s{j+1}" for j in range(s)]
    names += [f"r{j+1}" for j in range(r)]
    names += [f"a{j+1}" for j in range(a_cnt)]
    names += ["RHS"]
    return names

def converting_M_to_0(T, m, begin_a_full, a_cnt, M, basis):
    if a_cnt == 0:
        return T
    for i in range(1, m + 1):
        col = basis[i - 1]
        if col is not None and begin_a_full <= col < begin_a_full + a_cnt:
            T[0, :] -= M * T[i, :]
    return T


def choose_maximum_neg(T):
    obj = T[0, :-1]
    candidates = [j for j, v in enumerate(obj) if v < -1e-9]
    if not candidates:
        return None
    minval = min(obj[j] for j in candidates)
    return min(j for j in candidates if abs(obj[j] - minval) <= 1e-9)

def choose_minimal_pos(T, col):
    m = T.shape[0] - 1
    ratios = []
    rows = []
    for i in range(1, m + 1):
        a = T[i, col]
        if a > 1e-9:
            ratios.append(T[i, -1] / a)
            rows.append(i)
    if not rows:
        return None
    minr = min(ratios)
    return min(rows[j] for j, r in enumerate(ratios) if abs(r - minr) <= 1e-9)

def pivot_col_to_1and0(T, row, col):
    piv = T[row, col]
    T[row, :] /= piv
    for i in range(T.shape[0]):
        if i != row:
            T[i, :] -= T[i, col] * T[row, :]
    T[np.abs(T) < 1e-15] = 0.0


def printing_iteration(T, basis, names):
    m = T.shape[0] - 1
    print("  Basic:   " + ", ".join(f"{names[basis[i-1]]}={T[i,-1]:.7g}" for i in range(1, m+1)))
    nonbasic = [names[j] for j in range(len(names)-1) if j not in basis]
    print("  Nonbasic:" + (", ".join(f"{nm}=0" for nm in nonbasic) if nonbasic else " (none)"))
    print(f"  z = {T[0,-1]:.7g}\n")

    print(f"{'Variable':<12}" + "  ".join(f"{nm:>8}" for nm in names))
    for i in range(m+1):
        label = "Z" if i == 0 else names[basis[i-1]]
        print(f"{label:<12} " + "  ".join(f"{v:8.3f}" for v in T[i, :]))
    print()

def infeasible_due_to_artificial(T, basis, begin_a_full, a_cnt, tol=1e-9):
    if a_cnt == 0:
        return False, 0.0
    total = 0.0
    for i in range(1, T.shape[0]):
        col = basis[i-1]
        if col is not None and begin_a_full <= col < begin_a_full + a_cnt:
            total += max(0.0, T[i, -1])
    return total > tol, total

def zero_reduced_cost_nonbasic(T, basis, tol=1e-9):
    obj = T[0, :-1]
    nonbasic = [j for j in range(T.shape[1]-1) if j not in basis]
    return [j for j in nonbasic if abs(obj[j]) <= tol]

def run_simplex_max(num_vars, num_constraints):
    z_row = build_objective_row(num_vars)
    A, b, signs = build_constraints(num_constraints, num_vars)
    signs = [s.strip().replace('<=', '≤').replace('>=', '≥') for s in signs]

    total_extra, s_cnt, r_cnt, a_cnt = classify_constraints(signs)
    A_extra, begin_a, a_count, basis = build_extra_variables_matrix(
        num_constraints, num_vars, total_extra, signs, s_cnt, r_cnt
    )

    # Big-M only matters if artificials exist
    c_pos = -z_row[0] if np.size(z_row) else 1.0
    M = pick_M(A_extra, b, c_pos)
    print(f"Using Big-M value: {M:.6g}")
    A_extra = puttingM(A_extra, M, begin_a, a_count)

    T = table(z_row, A, A_extra, b)
    names = build_var_names(num_vars, s_cnt, r_cnt, a_cnt)

    print("\nInitial tableau:")
    print("       ", "  ".join(f"{v:>8}" for v in names))
    for i, row in enumerate(T):
        j=num_vars
        if i==0:
            label = "Z "
        else:
            b_index = basis[i-1]+num_vars
            if b_index is not None and b_index < len(names) - 1:
                label = names[b_index]
            else:
                label = ""
        print(f"{label:>3}  " + "  ".join(f"{val:8.2f}" for val in row))

    begin_a_full = num_vars + begin_a
    T = converting_M_to_0(T, num_constraints, begin_a_full, a_count, M, basis)

    printing_iteration(T, basis, names)

    while True:
        col = choose_maximum_neg(T)
        if col is None:
            print("\nOptimal solution reached!")
            alts = zero_reduced_cost_nonbasic(T, basis, tol=1e-9)
            if alts:
                names_full = build_var_names(num_vars, s_cnt, r_cnt, a_cnt)
                print("Alternate optima exist (zero reduced cost at):", ", ".join(names_full[j] for j in alts))

                alt_col = alts[0]
                alt_row = choose_minimal_pos(T, alt_col)
                if alt_row is not None:
                    pivot_col_to_1and0(T, alt_row, alt_col)
                    basis[alt_row - 1] = alt_col
                    print("\nAlternate optimal:")
                    printing_iteration(T, basis, names_full)

            break
        row = choose_minimal_pos(T, col)
        if row is None:
            print("Unbounded solution!")
            break

        pivot_col_to_1and0(T, row, col)
        basis[row - 1] = col
        printing_iteration(T, basis, names)
        is_infeas, sum_a = infeasible_due_to_artificial(T, basis, begin_a_full, a_count)
        if is_infeas:
            print(f"Infeasible solution, sum of artificial variables = {sum_a:.6g} > 0")
            return



num_vars = int(input('input number of variable: '))
num_constraints = int(input('input number of constructions: '))
run_simplex_max(num_vars, num_constraints)