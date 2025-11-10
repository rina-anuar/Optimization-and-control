import numpy as np

def objective_row(n):
    z = np.zeros(n)
    for i in range(n):
        z[i]=-1*float(input(f'Input your coeff x{i+1}: '))
    return z

def const_solution_row(m,n):
    const = np.zeros((m,n))
    sol = np.zeros(m+1)
    ops = ['']*(m)
    for i in range (m):
        for j in range (n):
            const[i,j]=float(input(f'Pls input ur construction number {i+1} coeff x{j+1}: '))
        ops[i] = input('Pls input signs(≤, ≥, =): ').strip()
        sol[i+1]=float(input(f'Pls input ur RHS of const {i+1}: '))
    sol = sol.reshape(-1, 1)
    return const,sol,ops

def additionslly_variables(ops):
    s=ops.count('≤')
    r=ops.count('≥')
    a=ops.count('≥')+ops.count('=')
    k=s+r+a
    return k, s,r,a

def additionslly_variables_matrix(m,k,ops,s,r):
    A = np.zeros((m+1,k))
    begin_s=0
    begin_r = s
    begin_a = s+r
    s_idx = 0
    r_idx = 0
    a_idx = 0
    basis = [None]*m    # <-- new

    for i in range(1,m+1):
        op = ops[i-1]
        if op == '≤':
            col = begin_s+s_idx
            A[i,col]=1.0
            basis[i-1] = col             # <-- slack is basic
            s_idx += 1
        elif op == '≥':
            col1 = begin_r+r_idx
            col2 = begin_a+a_idx
            A[i,col1]=-1.0
            A[i,col2]=1.0
            basis[i-1] = col2            # <-- artificial is basic
            r_idx += 1
            a_idx += 1
        elif op == '=':
            col = begin_a+a_idx
            A[i,col]=1.0
            basis[i-1] = col             # <-- artificial is basic
            a_idx += 1

    a_cnt = a_idx
    return A, begin_a, a_cnt, basis       # <-- return basis too

def build_var_names(n, s, r, a_cnt):
    names = [f"x{j+1}" for j in range(n)]
    names += [f"s{j+1}" for j in range(s)]
    names += [f"r{j+1}" for j in range(r)]
    names += [f"a{j+1}" for j in range(a_cnt)]
    names += ["RHS"]
    return names


def pick_M(A, b, c_pos,  # A:(m,n), b:(m+1,1) or (m,), c_pos = +c
           base=1_000_000.0,      # your default for small tasks
           alpha=1e5,             # scale multiplier when data is large
           S_ok=1e3,              # if max coeff <= S_ok, keep base
           M_cap=1e12):           # hard cap to avoid crazy numbers
    # Compute problem scale S = max(|A|, |b|, |c|)
    Amax = float(np.max(np.abs(A))) if A.size else 1.0
    bvec = b.reshape(-1) if b.ndim == 2 else b
    Bmax = float(np.max(np.abs(bvec[1:] if bvec.size > 1 else bvec))) if bvec.size else 1.0
    Cmax = float(np.max(np.abs(c_pos))) if c_pos.size else 1.0
    S = max(1.0, Amax, Bmax, Cmax)

    if S <= S_ok:
        return base                       # small/classroom scale → stick to 1e6
    # Large scale → bump proportionally (but keep within [base, M_cap])
    M = max(base, alpha * S)
    return min(M, M_cap)

'''def puttingM(A,M,begin_a,k):
    for i in range(begin_a,k):
        A[0,i]=M
    return A'''

def merging_matrices(z, const, A_extras, sol):
    B = np.vstack((z,const))
    D = np.concatenate((B,A_extras), axis=1)
    C = np.concatenate((D,sol), axis=1)
    # Fixed M for small tasks
    M = pick_M(const, sol, c_pos, base=1_000_000.0)

    # Put -M in artificial columns of objective EXTRA row (row 0 in extras block),
    # then merge was already done, so we adjust directly on C:
    # (We know artificial block starts at global column n + begin_a)
    for t in range(a_cnt):
        C[0, n + begin_a + t] = -M

    # Consistency: zero artificial columns in z-row
    # add M * (row i) for each constraint row whose basic is artificial
    for i in range(1, m+1):
        bcol_extras = basis[i-1]          # index INSIDE the EXTRAS block
        if bcol_extras is not None and bcol_extras >= begin_a:
            C[0, :] += M * C[i, :]        # include RHS

    return C

TOL = 1e-9

def choose_entering_col_for_max(T):
    obj = T[0, :-1]
    # most negative coefficient enters
    candidates = [j for j, v in enumerate(obj) if v < -TOL]
    if not candidates: 
        return None
    minval = min(obj[j] for j in candidates)
    return min(j for j in candidates if obj[j] <= minval + TOL)  # Bland tie-break

def choose_leaving_row(T, col):
    m = T.shape[0] - 1
    ratios = []
    idxs = []
    for i in range(1, m+1):
        a = T[i, col]
        if a > TOL:
            ratios.append(T[i, -1] / a)
            idxs.append(i)
    if not idxs:
        return None  # unbounded
    rmin = min(ratios)
    return min(idxs[k] for k, r in enumerate(ratios) if r <= rmin + TOL)

def pivot(T, row, col):
    piv = T[row, col]
    T[row, :] /= piv
    m, n = T.shape
    for i in range(m):
        if i == row: 
            continue
        factor = T[i, col]
        if abs(factor) > TOL:
            T[i, :] -= factor * T[row, :]
    T[np.abs(T) < 1e-12] = 0.0

def print_iteration(T, basis, names):
    m = T.shape[0] - 1
    # basic/non-basic values
    # Build full solution vector per current basis
    vals = np.zeros(len(names)-1)  # exclude RHS name
    for i in range(1, m+1):
        col = basis[i-1]
        if col is not None:
            vals[col] = T[i, -1]
    # pretty log
    basic_pairs = [f"{names[basis[i-1]]}={T[i,-1]:.6g}" for i in range(1, m+1)]
    nonbasic_pairs = []
    for j in range(len(names)-1):
        if j not in basis:
            nonbasic_pairs.append(f"{names[j]}=0")
    zval = T[0, -1]
    print("  Basic:   " + ", ".join(basic_pairs))
    print("  Nonbasic:" + (", ".join(nonbasic_pairs) if nonbasic_pairs else " (none)"))
    print(f"  z = {zval:.6g}\n")

def run_simplex_max(C, basis, names):
    iter_k = 0
    while True:
        enter = choose_entering_col_for_max(C)
        if enter is None:
            print("Optimal: no negative reduced costs.")
            break
        leave = choose_leaving_row(C, enter)
        if leave is None:
            print(f"Unbounded along column {names[enter]}.")
            break
        print(f"Iter {iter_k}: Enter {names[enter]}, Leave {names[basis[leave-1]]}")
        pivot(C, leave, enter)
        basis[leave-1] = enter
        print_iteration(C, basis, names)
        iter_k += 1

# ---- MAIN (single block) ----
n = int(input('Pls enter your dim of x: '))
z = objective_row(n).reshape(1, -1)   # (-c) as 1×n

m = int(input('Pls enter your count of construction: '))
const, sol, ops = const_solution_row(m, n)   # const:(m,n), sol:(m+1,1)

ops = [s.strip().replace('<=', '≤').replace('>=', '≥') for s in ops]
print("ops:", ops)
c_pos = -z[0]  # +c

k, s, r, a = additionslly_variables(ops)
A_extras, begin_a, a_cnt, basis = additionslly_variables_matrix(m, k, ops, s, r)

# Merge: [ x | extras | RHS ]
C = merging_matrices(z, const, A_extras, sol)

# Big-M (fixed 1e6 for small tasks)
M = pick_M(const, sol, c_pos, base=1_000_000.0)

# Put -M in artificial columns of z-row (global indices start at n+begin_a)
for t in range(a_cnt):
    C[0, n + begin_a + t] = -M

# Consistency: add M * row for rows with artificial basic
for i in range(1, m+1):
    bcol_extras = basis[i-1]               # index inside EXTRAS block
    if bcol_extras is not None and bcol_extras >= begin_a:
        C[0, :] += M * C[i, :]

# Build column names for logging
names = build_var_names(n, s, r, a_cnt)

# Print initial tableau and iteration 0 snapshot
print("\nInitial tableau (after Big-M adjustment):")
print(" | ".join(f"{nm:>6}" for nm in names))
for row in C:
    print(" | ".join(f"{v:>6.2f}" for v in row))

print("\nIteration 0 (starting BFS):")
print_iteration(C, basis, names)

# Run simplex with logs
run_simplex_max(C, basis, names)

# Final solution
print("Final solution:")
x_vals = np.zeros(n)
for i in range(1, m+1):
    col = basis[i-1]
    if 0 <= col < n:
        x_vals[col] = C[i, -1]
print("x* =", ", ".join(f"x{j+1}={x_vals[j]:.6g}" for j in range(n)))
print(f"z* = {C[0, -1]:.6g}")