import numpy as np 
import matplotlib.pyplot as plt

def f_xy(point):
    x, y = point
    Q = (x + 27.0)**2 + (y + 73.0)**2          # same as x^2 + y^2 + 146y + 54x + 6058
    E = np.exp(-Q / 25.0)
    return np.sin(x + y)**2 + 5.0 + np.cos(y)**2 - E


def grad(point):
    x, y = point
    Q = (x + 27.0)**2 + (y + 73.0)**2
    E = np.exp(-Q / 25.0)

    gx = np.sin(2.0*(x + y)) + E * (2.0*x + 54.0) / 25.0
    gy = np.sin(2.0*(x + y)) - np.sin(2.0*y) + E * (2.0*y + 146.0) / 25.0
    return np.array([gx, gy], dtype=float)

def hession(point):
    x, y = point
    Q = (x + 27.0)**2 + (y + 73.0)**2
    E = np.exp(-Q / 25.0)

    dxx = 2.0*np.cos(2.0*(x + y)) + E*( 2.0/25.0 - ((2.0*x + 54.0)**2) / (25.0**2) )
    dyy = 2.0*np.cos(2.0*(x + y)) - 2.0*np.cos(2.0*y) + E*( 2.0/25.0 - ((2.0*y + 146.0)**2) / (25.0**2) )
    dxy = 2.0*np.cos(2.0*(x + y)) - E*((2.0*x + 54.0)*(2.0*y + 146.0)) / (25.0**2)
    return np.array([[dxx, dxy], [dxy, dyy]], dtype=float)

BOX_MIN, BOX_MAX = -5000.0, 5000.0

def backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5, t_min=1e-30):
    t = t_ini
    fx = f_xy(x)
    x_trial = x + t * p
    x_trial = np.clip(x_trial, BOX_MIN, BOX_MAX)
    p_eff = x_trial - x# actual step after projection
    if f_xy(x_trial) <= fx + alpha * np.dot(g, p_eff):
        return t, x_trial
    t *= beta
    if t < t_min:
        return 0.0, x



def gd(x):
    g = grad(x)
    delta_x = -g
    return backtr(x, delta_x, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def newton_step(x, g, lam0=1e-6, lam_max=1e6):
    H = hession(x)
    lam = lam0
    for _ in range(12):                           # try a few dampings
        try:
            p = -np.linalg.solve(H + lam*np.eye(2), g)
        except np.linalg.LinAlgError:
            lam = max(lam*10.0, 1e-6)
            continue
        if np.dot(g, p) < 0:                      # descent direction
            return p
        lam = min(lam*10.0, lam_max)              # make it more gradient-like
    return -g 

def newton(x):
    g = grad(x)
    p = newton_step(x, g)
    return backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def gd_run(x0, max_iter=800, tol = 1e-20):
    x = np.array(x0, dtype=float)
    for i in range(1,max_iter+1):
        g = grad(x)
        if np.linalg.norm(g)<tol:#alredy converged
            return x, i-1
        t,x_new = gd(x)
        if t==0.0:# backtracking failed stop
            return x, i-1
        x = x_new
    return x, max_iter

def newton_run(x0, max_iters=100, tol=1e-10):
    x = np.array(x0, dtype=float)
    for k in range(1, max_iters+1):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return x, k-1
        t, x_new = newton(x)
        if t == 0.0:
            return x, k-1
        x = x_new
    return x, max_iters

def run_all(starts):
    results = []  # keep everything
    best = {"x": None, "f": np.inf, "method": None, "iters": None, "start": None}

    for s in starts:
        x_gd, it_gd = gd_run(s, max_iter=2000, tol=1e-12)
        f_gd = f_xy(x_gd)
        results.append({"start": s, "method": "GD", "x": x_gd, "f": f_gd, "iters": it_gd})
        if f_gd < best["f"]:
            best = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": s}

        x_nt, it_nt = newton_run(s, max_iters=200, tol=1e-10)
        f_nt = f_xy(x_nt)
        results.append({"start": s, "method": "Newton", "x": x_nt, "f": f_nt, "iters": it_nt})
        if f_nt < best["f"]:
            best = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": s}

    return best, results

"""# ---------- run ----------
np.random.seed(0)
starts = [
    np.array([100., 100.]),
    np.array([-27., -73.]),
    np.array([-27., -73.]) + np.random.randn(2)*2,
    np.array([-27., -73.]) + np.random.randn(2)*5,
    np.array([-28., -73.])
]

best, results = run_all(starts)

for r in results:
    print(f"start={r['start']}, {r['method']:6s} -> x*={r['x']}, f*={r['f']:.6f}, iters={r['iters']}")

print(f"\nBEST: {best['method']} from start {best['start']} -> x*={best['x']}, f*={best['f']:.6f}, iters={best['iters']}")"""

def random_starts(n, low=BOX_MIN, high=BOX_MAX, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.uniform(low, high, size=2) for _ in range(n)]

def round_key(x, tol=1e-6):
    return tuple(np.round(x, int(abs(np.log10(tol)))).tolist())

def dedup_and_sort(results, tol=1e-6):
    seen = {}
    for r in results:
        k = (r["method"], round_key(r["x"], tol))
        if k not in seen or r["f"] < seen[k]["f"]:
            seen[k] = r
    uniq = list(seen.values())
    uniq.sort(key=lambda r: (r["method"], r["f"]))
    return uniq

def summarize(results):
    rows = []
    for r in results:
        rows.append((
            r["method"],
            f"[{r['x'][0]:.6f}, {r['x'][1]:.6f}]",
            f"{r['f']:.10f}",
            r["iters"]
        ))
    w = [max(len(str(c)) for c in col) for col in zip(*([("meth","x*","f*","iters")] + rows))]
    def fmt(t): return "  ".join(str(c).ljust(w[i]) for i,c in enumerate(t))
    print(fmt(("meth","x*","f*","iters")))
    for row in rows: print(fmt(row))


starts = random_starts(40000, BOX_MIN, BOX_MAX, seed=42)

best, results = run_all(starts)
uniq = dedup_and_sort(results, tol=1e-6)
summarize(uniq)

print(f"\nBEST OVERALL: {best['method']} from start {best['start']} "
      f"-> x*={best['x']}, f*={best['f']:.12f}, iters={best['iters']}")


xs = np.linspace(-60, 10, 400)
ys = np.linspace(-90, -50, 400)
XX, YY = np.meshgrid(xs, ys)
ZZ = np.sin(XX+YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX+27)**2 + (YY+73)**2)/25.0)

plt.figure(figsize=(6,5))
cs = plt.contour(XX, YY, ZZ, levels=30)
plt.clabel(cs, inline=True, fontsize=8)
for r in uniq:
    plt.plot(r["x"][0], r["x"][1], 'o', ms=5)
plt.title("f(x,y) contours with found minima")
plt.xlabel("x"); plt.ylabel("y")
plt.tight_layout()
plt.show()


"""# ---- random starts (global + local) with NumPy ----
np.random.seed(42)  # reproducible

# 1) Global uniform over the whole box
global_starts = np.random.uniform(BOX_MIN, BOX_MAX, size=(40, 2))

# 2a) Local UNIFORM around the bump: a small square box centered at (-27, -73)
center = np.array([-27.0, -73.0])
half_width_x, half_width_y = 1.0, 1.0  # try 0.5..2.0 if you want tighter/looser
local_uniform = center + np.column_stack([
    np.random.uniform(-half_width_x, half_width_x, size=30),
    np.random.uniform(-half_width_y, half_width_y, size=30),
])

# 2b) Local GAUSSIAN around the bump (optional alternative)
sigma_x, sigma_y = 0.6, 0.6  # std devs in x and y
local_normal = center + np.random.randn(30, 2) * np.array([sigma_x, sigma_y])

# Choose one local strategy (uniform or normal), or concatenate both:
local_starts = local_uniform  # or: local_normal, or: np.vstack([local_uniform, local_normal])

# Build the final list of starts your run_all expects
starts = [s for s in np.vstack([global_starts, local_starts])]

best, results = run_all(starts)
uniq = dedup_and_sort(results, tol=1e-8)
summarize(uniq)
print("\nBEST OVERALL:", best)
"""