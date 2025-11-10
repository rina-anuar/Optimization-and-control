import numpy as np 
import matplotlib.pyplot as plt

def f_xy(point):
    x,y = point
    return x**10+y**2

def grad(point):
    x,y = point
    dx = 10.0*x**9
    dy = 2.0*y
    return np.array([dx, dy], dtype=float)
def hession(point):
    x,y = point
    dxx = 90.0*x**8
    dyy = 2.0
    dxy = 0.0
    return np.array([[dxx, dxy],[dxy, dyy]], dtype=float)
BOX_MIN, BOX_MAX = -5000, 5000

"""def f_xy(point):
    x, y = point
    return x**2 + y**2

def grad(point):
    x, y = point
    return np.array([2.0*x, 2.0 * y])

def hession(point):  # Fixed spelling
    x, y = point
    dxx = 2.0
    dyy = 2.0
    return np.array([[dxx, 0.0], [0.0, dyy]])"""

def backtr(point, delta_x, g, t_ini=1.0, alpha = 1e-4, beta = 0.5, t_min=1e-30, max_backtracks=10000):
    t=t_ini
    x = point.astype(float)
    f_x = f_xy(x)

    for _ in range(max_backtracks):
        x_new = x+t*delta_x
        if f_xy(x_new)<f_x+alpha*t*np.dot(g, delta_x):#armijo condition 
            return t, x_new
        t *= beta
        if t<t_min:
            break
    return 0.0, x

def gd(x):
    g = grad(x)
    delta_x = -g
    return backtr(x, delta_x, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def newton(x):
    g = grad(x)
    H = hession(x)
    Hinv = np.linalg.inv(H)
    delta_x = - np.dot(Hinv, g)
    #delta_x = np.linalg.solve(H, -g)# Hx=-g -> x=-H^-1 g
    return backtr(x, delta_x, g, t_ini=1.0, alpha=1e-4, beta=0.5)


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

def newton_run(x0, max_iters=100, tol=1e-8):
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
"""
strart = np.array([100, 100], dtype=float)
xmin_gd, it_gd = gd_run(strart)
xmin_nt, it_nt = newton_run(strart)
print("GD   -> x* =", xmin_gd, "f* =", f_xy(xmin_gd), "iters:", it_gd)
print("Newton -> x* =", xmin_nt, "f* =", f_xy(xmin_nt), "iters:", it_nt)"""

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

# --- random starts over the whole box ---
starts = random_starts(500, BOX_MIN, BOX_MAX, seed=42)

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