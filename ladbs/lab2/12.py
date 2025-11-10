import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

# =========================
# Fixed domain: square [-500,500]^2 (side = 1000)
# =========================
DOMAIN = (-500.0, 500.0, -500.0, 500.0)

# =========================
# Objective, grad, Hessian
# =========================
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

# =========================
# Helpers
# =========================
def clip_to_domain(z, domain=DOMAIN):
    xmin, xmax, ymin, ymax = domain
    return np.array([np.clip(z[0], xmin, xmax),
                     np.clip(z[1], ymin, ymax)], dtype=float)

def which_quadrant_cartesian(pt):
    x, y = pt
    if x >= 0.0 and y >= 0.0: return 1
    if x <  0.0 and y >= 0.0: return 2
    if x <  0.0 and y <  0.0: return 3
    return 4  # x >= 0, y < 0

def in_quadrant_cartesian(pt, q):
    x, y = pt
    if q == 1: return (x >= 0.0) and (y >= 0.0)
    if q == 2: return (x <  0.0) and (y >= 0.0)
    if q == 3: return (x <  0.0) and (y <  0.0)
    if q == 4: return (x >= 0.0) and (y <  0.0)
    return False

def random_starts_quadrant(n, q, sample_box, seed=None):
    xmin, xmax, ymin, ymax = sample_box
    rng = np.random.default_rng(seed)
    pts = []
    xs = rng.uniform(xmin, xmax, size=n*6)
    ys = rng.uniform(ymin, ymax, size=n*6)
    for x, y in zip(xs, ys):
        p = np.array([x, y], dtype=float)
        if in_quadrant_cartesian(p, q):
            pts.append(p)
        if len(pts) >= n:
            break
    return pts[:n]  # may be < n if sample_box doesn't intersect this quadrant

# =========================
# Line search & steps (clip to DOMAIN)
# =========================
def backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5, t_min=1e-30):
    t = t_ini
    fx = f_xy(x)
    while t >= t_min:
        x_trial = clip_to_domain(x + t*p, DOMAIN)
        p_eff = x_trial - x
        if f_xy(x_trial) <= fx + alpha*np.dot(g, p_eff):
            return t, x_trial
        t *= beta
    return 0.0, x

def gd_step(x):
    g = grad(x)
    p = -g
    return backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def safe_newton_dir(x, g, tau0=1e-6, tau_max=1e6):
    H = hession(x)
    tau = tau0
    for _ in range(20):
        try:
            L = np.linalg.cholesky(H + tau*np.eye(2))
            y = np.linalg.solve(L, -g)
            p = np.linalg.solve(L.T, y)
            if np.dot(g, p) < 0:
                return p, tau
        except np.linalg.LinAlgError:
            pass
        tau *= 10.0
        if tau > tau_max:
            break
    return -g, tau

def newton_step(x):
    g = grad(x)
    p, _ = safe_newton_dir(x, g)
    return backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5)

# =========================
# Single-run solvers
# =========================
def gd_run(x0, max_iter=2000, tol=1e-12):
    x = clip_to_domain(np.array(x0, dtype=float), DOMAIN)
    for k in range(1, max_iter+1):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return x, k-1
        t, x_new = gd_step(x)
        if t == 0.0:
            return x, k-1
        x = x_new
    return x, max_iter

def newton_run(x0, max_iters=400, eps=1e-8):
    x = clip_to_domain(np.array(x0, dtype=float), DOMAIN)
    for k in range(1, max_iters+1):
        g = grad(x)
        p, tau = safe_newton_dir(x, g, tau0=1e-6)
        try:
            H = hession(x)
            L = np.linalg.cholesky(H + tau*np.eye(2))
            y = np.linalg.solve(L, g)
            v = np.linalg.solve(L.T, y)
            lam_sq = float(np.dot(g, v))
        except np.linalg.LinAlgError:
            lam_sq = float(np.dot(g, g))
        if lam_sq/2.0 <= eps:
            return x, k-1
        t, x_new = backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5)
        if t == 0.0:
            return x, k-1
        x = x_new
    return x, max_iters

# =========================
# Batch runs and utilities
# =========================
def run_all(starts, verbose_tag=""):
    results = []
    best_overall = {"x": None, "f": np.inf, "method": None, "iters": None, "start": None}
    best_by_method = {
        "GD":     {"x": None, "f": np.inf, "method": "GD",     "iters": None, "start": None},
        "Newton": {"x": None, "f": np.inf, "method": "Newton", "iters": None, "start": None},
    }
    for s in starts:
        x_gd, it_gd = gd_run(s, max_iter=2000, tol=1e-12)
        f_gd = f_xy(x_gd)
        r_gd = {"start": clip_to_domain(np.array(s), DOMAIN), "method": "GD", "x": x_gd, "f": f_gd, "iters": it_gd}
        results.append(r_gd)
        if f_gd < best_by_method["GD"]["f"]:
            best_by_method["GD"] = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": r_gd["start"]}
        if f_gd < best_overall["f"]:
            best_overall = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": r_gd["start"]}

        x_nt, it_nt = newton_run(s, max_iters=400, eps=1e-8)
        f_nt = f_xy(x_nt)
        r_nt = {"start": clip_to_domain(np.array(s), DOMAIN), "method": "Newton", "x": x_nt, "f": f_nt, "iters": it_nt}
        results.append(r_nt)
        if f_nt < best_by_method["Newton"]["f"]:
            best_by_method["Newton"] = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": r_nt["start"]}
        if f_nt < best_overall["f"]:
            best_overall = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": r_nt["start"]}
    return best_overall, best_by_method, results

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

# =========================
# Zoom sampling (uses a "sample box"; steps still clip to DOMAIN)
# =========================
def zoom_box_around(point, half_dx, half_dy):
    x0, y0 = point
    return (x0 - half_dx, x0 + half_dx, y0 - half_dy, y0 + half_dy)

def multi_zoom(rounds=3, starts_per_q=8, box0=None, half_dx=150.0, half_dy=150.0, shrink=0.5, seed=None):
    sample_box = DOMAIN if box0 is None else box0
    results_all = []
    best_overall = {"x": None, "f": np.inf, "method": None, "iters": None, "start": None}
    rng = np.random.default_rng(seed)

    for r in range(1, rounds+1):
        for q in (1, 2, 3, 4):
            starts_q = random_starts_quadrant(
                n=starts_per_q, q=q, sample_box=sample_box,
                seed=None if seed is None else int(rng.integers(0, 2**31-1))
            )
            if not starts_q:
                continue
            best_q_overall, best_q_by_method, results_q = run_all(starts_q, verbose_tag=f"_R{r}Q{q}")
            results_all.extend(results_q)
            if best_q_overall["f"] < best_overall["f"]:
                best_overall = dict(best_q_overall)
        if best_overall["x"] is None:
            break
        sample_box = zoom_box_around(best_overall["x"], half_dx, half_dy)
        half_dx *= shrink
        half_dy *= shrink

    final_sample_box = sample_box
    best_final = {1: {"GD": None, "Newton": None},
                  2: {"GD": None, "Newton": None},
                  3: {"GD": None, "Newton": None},
                  4: {"GD": None, "Newton": None}}
    for r in results_all:
        qf = which_quadrant_cartesian(r["x"])
        m  = r["method"]
        cur = best_final[qf][m]
        if (cur is None) or (r["f"] < cur["f"]):
            best_final[qf][m] = r

    return best_overall, final_sample_box, best_final, results_all

# =========================
# Plotting (extents = last sample box; axes through origin)
# =========================
def plot_landscape(sample_box, best_final, title="f(x,y) with best per Cartesian quadrant (GD ■, Newton ▲)"):
    xmin, xmax, ymin, ymax = sample_box
    xs = np.linspace(xmin, xmax, 600)
    ys = np.linspace(ymin, ymax, 600)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = np.sin(XX + YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX+27)**2 + (YY+73)**2)/25.0)

    plt.figure(figsize=(7.8, 6.0))
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(ZZ, cmap=plt.cm.viridis, vert_exag=0.6, blend_mode='soft')
    plt.imshow(rgb, extent=[xmin, xmax, ymin, ymax], origin='lower', aspect='auto')

    plt.contour(XX, YY, ZZ, levels=25, colors='white', linewidths=0.6, alpha=0.35)

    plt.axvline(0.0, ls="--", lw=1, color='white', alpha=0.9)
    plt.axhline(0.0, ls="--", lw=1, color='white', alpha=0.9)

    q_color = {1: 'C0', 2: 'C1', 3: 'C2', 4: 'C3'}
    m_marker = {'GD': 's', 'Newton': '^'}

    for qid in (1, 2, 3, 4):
        for meth in ('GD', 'Newton'):
            b = best_final[qid][meth]
            if b is None:
                continue
            x, y = b["x"]
            plt.plot(x, y, m_marker[meth], ms=8, color=q_color[qid],
                     markeredgecolor='k', markeredgewidth=0.8,
                     label=f"Q{qid} {meth} best")

    handles, labels = plt.gca().get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    if uniq:
        plt.legend(uniq.values(), uniq.keys(), fontsize=8, loc="upper left", frameon=True)
    plt.title(title)
    plt.xlabel("x"); plt.ylabel("y")
    plt.tight_layout()
    plt.show()

def print_summary(best_overall, final_sample_box, best_final):
    print("\n" + "#"*70)
    print(f"BEST OVERALL: {best_overall['method']} from start {best_overall['start']} "
          f"-> x*={best_overall['x']}, f*={best_overall['f']:.12f}, iters={best_overall['iters']}")
    print(f"Final sample box: x∈[{final_sample_box[0]:.3f},{final_sample_box[1]:.3f}], "
          f"y∈[{final_sample_box[2]:.3f},{final_sample_box[3]:.3f}]")
    print("\nBEST PER CARTESIAN QUADRANT (by method):")
    for qid in (1, 2, 3, 4):
        for m in ("GD","Newton"):
            b = best_final[qid][m]
            if b is None:
                print(f"Q{qid} — {m}: (none)")
            else:
                print(f"Q{qid} — {m}: start={b['start']} -> x*={b['x']}, f*={b['f']:.12f}, iters={b['iters']}")

# =========================
# Demo run (starts from full DOMAIN, no explicit INITIAL_BOX)
# =========================
if __name__ == "__main__":
    best_overall, final_box, best_final, _all = multi_zoom(
        rounds=3,
        starts_per_q=8,
        box0=None,           # None => start from full DOMAIN
        half_dx=150.0,       # initial zoom half-width
        half_dy=150.0,       # initial zoom half-height
        shrink=0.5,
        seed=None
    )
    print_summary(best_overall, final_box, best_final)
    plot_landscape(final_box, best_final)
