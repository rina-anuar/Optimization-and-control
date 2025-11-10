import numpy as np
import matplotlib.pyplot as plt

# ---------- objective, grad, Hessian ----------
def f_xy(point):
    x, y = point
    Q = (x + 27.0)**2 + (y + 73.0)**2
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

# ---------- search region & quadrants ----------
BOX_MIN, BOX_MAX = -5000.0, 5000.0
X_MIN, X_MAX = -60.0, 10.0
Y_MIN, Y_MAX = -90.0, -50.0
CX, CY = -27.0, -73.0  # quadrant center

def in_quadrant(pt, q):
    x, y = pt
    if q == 1:  # x >= CX, y >= CY
        return (x >= CX) and (y >= CY)
    if q == 2:  # x <  CX, y >= CY
        return (x <  CX) and (y >= CY)
    if q == 3:  # x <  CX, y <  CY
        return (x <  CX) and (y <  CY)
    if q == 4:  # x >= CX, y <  CY
        return (x >= CX) and (y <  CY)
    return False

def which_quadrant(pt):
    x, y = pt
    if x >= CX and y >= CY: return 1
    if x <  CX and y >= CY: return 2
    if x <  CX and y <  CY: return 3
    return 4

def random_starts_quadrant(n, q, seed=0):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(X_MIN, X_MAX, size=n*2)
    ys = rng.uniform(Y_MIN, Y_MAX, size=n*2)
    pts = []
    for x, y in zip(xs, ys):
        if in_quadrant((x, y), q):
            pts.append(np.array([x, y], dtype=float))
        if len(pts) >= n:
            break
    if len(pts) < n:  # fallback if not enough due to boundaries
        while len(pts) < n:
            x = rng.uniform(X_MIN, X_MAX)
            y = rng.uniform(Y_MIN, Y_MAX)
            if in_quadrant((x, y), q):
                pts.append(np.array([x, y], dtype=float))
    return pts

# ---------- backtracking (fixed) ----------
def backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5, t_min=1e-30):
    t = t_ini
    fx = f_xy(x)
    while t >= t_min:
        x_trial = x + t * p
        x_trial = np.clip(x_trial, BOX_MIN, BOX_MAX)
        p_eff = x_trial - x
        if f_xy(x_trial) <= fx + alpha * np.dot(g, p_eff):
            return t, x_trial
        t *= beta
    return 0.0, x

# ---------- steps ----------
def gd_step(x):
    g = grad(x)
    p = -g
    return backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def newton_step_dir(x, g, lam0=1e-6, lam_max=1e6):
    H = hession(x)
    lam = lam0
    for _ in range(12):
        try:
            p = -np.linalg.solve(H + lam*np.eye(2), g)
        except np.linalg.LinAlgError:
            lam = max(lam*10.0, 1e-6)
            continue
        if np.dot(g, p) < 0:
            return p
        lam = min(lam*10.0, lam_max)
    return -g

def newton_step(x):
    g = grad(x)
    p = newton_step_dir(x, g)
    return backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5)

# ---------- runs with per-iteration printing ----------
def gd_run(x0, max_iter=800, tol=1e-12, tag="GD"):
    x = np.array(x0, dtype=float)
    for i in range(1, max_iter+1):
        g = grad(x)
        ng = np.linalg.norm(g)
        fx = f_xy(x)
        print(f"[{tag}] iter={i:03d} x=({x[0]: .8f}, {x[1]: .8f}) f={fx:.12f} ||g||={ng:.3e}")
        if ng < tol:
            return x, i-1
        t, x_new = gd_step(x)
        if t == 0.0:
            return x, i-1
        x = x_new
    return x, max_iter

def newton_run(x0, max_iters=200, tol=1e-10, tag="Newton"):
    x = np.array(x0, dtype=float)
    for k in range(1, max_iters+1):
        g = grad(x)
        ng = np.linalg.norm(g)
        fx = f_xy(x)
        print(f"[{tag}] iter={k:03d} x=({x[0]: .8f}, {x[1]: .8f}) f={fx:.12f} ||g||={ng:.3e}")
        if ng < tol:
            return x, k-1
        t, x_new = newton_step(x)
        if t == 0.0:
            return x, k-1
        x = x_new
    return x, max_iters

# ---------- utilities ----------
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

def run_all(starts, verbose_tag=""):
    results = []
    best_overall = {"x": None, "f": np.inf, "method": None, "iters": None, "start": None}
    best_by_method = {
        "GD":     {"x": None, "f": np.inf, "method": "GD",     "iters": None, "start": None},
        "Newton": {"x": None, "f": np.inf, "method": "Newton", "iters": None, "start": None},
    }

    for s in starts:
        # GD
        x_gd, it_gd = gd_run(s, max_iter=2000, tol=1e-12, tag=f"GD{verbose_tag}")
        f_gd = f_xy(x_gd)
        r_gd = {"start": s, "method": "GD", "x": x_gd, "f": f_gd, "iters": it_gd}
        results.append(r_gd)
        if f_gd < best_by_method["GD"]["f"]:
            best_by_method["GD"] = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": s}
        if f_gd < best_overall["f"]:
            best_overall = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": s}

        # Newton
        x_nt, it_nt = newton_run(s, max_iters=400, tol=1e-10, tag=f"Newton{verbose_tag}")
        f_nt = f_xy(x_nt)
        r_nt = {"start": s, "method": "Newton", "x": x_nt, "f": f_nt, "iters": it_nt}
        results.append(r_nt)
        if f_nt < best_by_method["Newton"]["f"]:
            best_by_method["Newton"] = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": s}
        if f_nt < best_overall["f"]:
            best_overall = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": s}

    return best_overall, best_by_method, results


def summarize(results):
    rows = []
    for r in results:
        rows.append((
            r["method"],
            f"[{r['x'][0]:.6f}, {r['x'][1]:.6f}]",
            f"{r['f']:.12f}",
            r["iters"]
        ))
    w = [max(len(str(c)) for c in col) for col in zip(*([("meth","x*","f*","iters")] + rows))]
    def fmt(t): return "  ".join(str(c).ljust(w[i]) for i,c in enumerate(t))
    print(fmt(("meth","x*","f*","iters")))
    for row in rows: print(fmt(row))

# ---------- quadrant sweep (generate starts per nominal quadrant) ----------
quadrant_best = {}
per_quadrant_by_method = {}
overall_best = {"x": None, "f": np.inf, "method": None, "iters": None, "start": None, "quadrant": None}

# NEW: best by FINAL quadrant and METHOD
best_final = {1: {"GD": None, "Newton": None},
              2: {"GD": None, "Newton": None},
              3: {"GD": None, "Newton": None},
              4: {"GD": None, "Newton": None}}

for q in (1, 2, 3, 4):
    print("\n" + "="*70)
    print(f"Quadrant Q{q}: relative to center (-27, -73)")
    starts_q = random_starts_quadrant(n=8, q=q, seed=42+q)

    best_q_overall, best_q_by_method, results_q = run_all(starts_q, verbose_tag=f"_Q{q}")
    uniq_q = dedup_and_sort(results_q, tol=1e-6)

    print(f"\nUnique minima found in Q{q}:")
    summarize(uniq_q)

    quadrant_best[q] = best_q_overall
    per_quadrant_by_method[q] = best_q_by_method

    # update "best by FINAL quadrant and method"
    for r in results_q:
        qf = which_quadrant(r["x"])         # FINAL quadrant of the solution
        m  = r["method"]
        cur = best_final[qf][m]
        if (cur is None) or (r["f"] < cur["f"]):
            best_final[qf][m] = r

    # track overall best (any quadrant, any method)
    if best_q_overall["f"] < overall_best["f"]:
        overall_best = dict(best_q_overall)
        overall_best["quadrant"] = which_quadrant(best_q_overall["x"])

# --------- summaries AFTER the loop ---------
print("\n" + "#"*70)
print("BEST PER FINAL QUADRANT (by method):")
for qid in (1, 2, 3, 4):
    b_gd = best_final[qid]["GD"]
    b_nt = best_final[qid]["Newton"]
    if b_gd is not None:
        print(f"Q{qid} — GD:     start={b_gd['start']} -> x*={b_gd['x']}, f*={b_gd['f']:.12f}, iters={b_gd['iters']}")
    else:
        print(f"Q{qid} — GD:     (no solution landed in this quadrant)")

    if b_nt is not None:
        print(f"Q{qid} — Newton: start={b_nt['start']} -> x*={b_nt['x']}, f*={b_nt['f']:.12f}, iters={b_nt['iters']}")
    else:
        print(f"Q{qid} — Newton: (no solution landed in this quadrant)")

print("\nBEST OVERALL (by final location):")
bo = overall_best
print(f"{bo['method']} in Q{which_quadrant(bo['x'])} from start {bo['start']} -> x*={bo['x']}, f*={bo['f']:.12f}, iters={bo['iters']}")

"""# --------- plot AFTER the loop ---------
xs = np.linspace(X_MIN, X_MAX, 500)
ys = np.linspace(Y_MIN, Y_MAX, 500)
XX, YY = np.meshgrid(xs, ys)
ZZ = np.sin(XX + YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX + 27)**2 + (YY + 73)**2) / 25.0)

plt.figure(figsize=(6, 5))
plt.contourf(XX, YY, ZZ, levels=60, alpha=0.1)     # heatmap for visibility
cs = plt.contour(XX, YY, ZZ, levels=30, linewidths=0.4)
plt.clabel(cs, inline=True, fontsize=7, fmt="%.1f")
plt.axvline(CX, ls="--", lw=1, color='k', alpha=0.6)
plt.axhline(CY, ls="--", lw=1, color='k', alpha=0.6)

# --- Smooth shaded background (looks 3D-like but still 2D)
ls = LightSource(azdeg=315, altdeg=45)
rgb = ls.shade(ZZ, cmap=plt.cm.viridis, vert_exag=0.6, blend_mode='soft')

plt.imshow(rgb, extent=[X_MIN, X_MAX, Y_MIN, Y_MAX], origin='lower', aspect='auto')

# --- Add smooth contours (no numbers)
contours = plt.contour(XX, YY, ZZ, levels=25, colors='white', linewidths=0.6, alpha=0.35)
# remove numbers: (don't use plt.clabel)

# --- Add colorbar with label
im = plt.imshow(ZZ, extent=[X_MIN, X_MAX, Y_MIN, Y_MAX], origin='lower', cmap="viridis", alpha=0.0)
cbar = plt.colorbar(im)
cbar.set_label("Function value f(x, y)", fontsize=11)
cbar.ax.tick_params(labelsize=9)

# --- Axis lines for quadrants
plt.axvline(CX, ls="--", lw=1, color='white', alpha=0.8)
plt.axhline(CY, ls="--", lw=1, color='white', alpha=0.8)

# consistent colors per quadrant, markers per method
q_color = {1: 'C0', 2: 'C1', 3: 'C2', 4: 'C3'}
m_marker = {'GD': 's', 'Newton': '^'}

for qid in (1, 2, 3, 4):
    for meth in ('GD', 'Newton'):
        b = best_final[qid][meth]
        if b is None: 
            continue
        x, y = b["x"]
        plt.plot(x, y, m_marker[meth], ms=7, color=q_color[qid],
                 label=f"Q{qid} {meth} best")

plt.title("f(x,y) contours with best per FINAL quadrant (GD ■, Newton ▲)")
plt.xlabel("x"); plt.ylabel("y")
# deduplicate legend entries
handles, labels = plt.gca().get_legend_handles_labels()
unique = dict(zip(labels, handles))
plt.legend(unique.values(), unique.keys(), fontsize=8, loc="upper left", frameon=True)
plt.tight_layout()
plt.show()

"""

# --------- BEAUTIFUL FINAL PLOT ---------
from matplotlib.colors import LightSource

xs = np.linspace(X_MIN, X_MAX, 800)
ys = np.linspace(Y_MIN, Y_MAX, 800)
XX, YY = np.meshgrid(xs, ys)
ZZ = np.sin(XX + YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX + 27)**2 + (YY + 73)**2) / 25.0)

plt.figure(figsize=(7.5, 5.8))

# --- Smooth shaded background (looks 3D-like but still 2D)
ls = LightSource(azdeg=315, altdeg=45)
rgb = ls.shade(ZZ, cmap=plt.cm.viridis, vert_exag=0.6, blend_mode='soft')

plt.imshow(rgb, extent=[X_MIN, X_MAX, Y_MIN, Y_MAX], origin='lower', aspect='auto')

# --- Add smooth contours (no numbers)
contours = plt.contour(XX, YY, ZZ, levels=25, colors='white', linewidths=0.6, alpha=0.35)
# remove numbers: (don't use plt.clabel)

# --- Add colorbar with label
im = plt.imshow(ZZ, extent=[X_MIN, X_MAX, Y_MIN, Y_MAX], origin='lower', cmap="viridis", alpha=0.0)
cbar = plt.colorbar(im)
cbar.set_label("Function value f(x, y)", fontsize=11)
cbar.ax.tick_params(labelsize=9)

# --- Axis lines for quadrants
plt.axvline(CX, ls="--", lw=1, color='white', alpha=0.8)
plt.axhline(CY, ls="--", lw=1, color='white', alpha=0.8)

# --- Plot points
markers = {'GD': 's', 'Newton': '^'}
colors = {1: 'dodgerblue', 2: 'orange', 3: 'limegreen', 4: 'crimson'}

for q in (1, 2, 3, 4):
    b = quadrant_best[q]
    if b["x"] is not None:
        x, y = b["x"]
        plt.plot(x, y, markers[b["method"]], ms=10,
                 color=colors[q], markeredgecolor='k', markeredgewidth=0.8,
                 label=f"Q{q} best ({b['method']})")

plt.title("f(x, y) landscape — dark = minimum region", fontsize=13, pad=10)
plt.xlabel("x", fontsize=11)
plt.ylabel("y", fontsize=11)
plt.legend(fontsize=9, loc="upper left", frameon=True, facecolor='white', edgecolor='gray')
plt.grid(alpha=0.15)
plt.tight_layout()
plt.show()
""""