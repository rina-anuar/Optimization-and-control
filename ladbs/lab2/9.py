#working code rank 1 the best one ****

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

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

# ---------- STRICT WINDOW HELPERS (no global mutation) ----------
def center_of(box):
    xmin, xmax, ymin, ymax = box
    return 0.5*(xmin+xmax), 0.5*(ymin+ymax)

def clip_to_box(z, box):
    xmin, xmax, ymin, ymax = box
    return np.array([np.clip(z[0], xmin, xmax),
                     np.clip(z[1], ymin, ymax)], dtype=float)

def in_quadrant(pt, q, box):
    cx, cy = center_of(box)
    x, y = pt
    if q == 1: return (x >= cx) and (y >= cy)
    if q == 2: return (x <  cx) and (y >= cy)
    if q == 3: return (x <  cx) and (y <  cy)
    if q == 4: return (x >= cx) and (y <  cy)
    return False

def which_quadrant(pt, box):
    cx, cy = center_of(box)
    x, y = pt
    if x >= cx and y >= cy: return 1
    if x <  cx and y >= cy: return 2
    if x <  cx and y <  cy: return 3
    return 4

def random_starts_quadrant(n, q, box, seed=None):
    xmin, xmax, ymin, ymax = box
    rng = np.random.default_rng(seed)  # seed=None -> fresh each run
    pts = []
    # oversample a bit then filter by quadrant
    xs = rng.uniform(xmin, xmax, size=n*4)
    ys = rng.uniform(ymin, ymax, size=n*4)
    for x, y in zip(xs, ys):
        p = np.array([x, y], dtype=float)
        if in_quadrant(p, q, box):
            pts.append(p)
        if len(pts) >= n: break
    # fallback if boundaries are tight
    while len(pts) < n:
        p = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)], dtype=float)
        if in_quadrant(p, q, box): pts.append(p)
    return pts

def backtr(x, p, g, box, t_ini=1.0, alpha=1e-4, beta=0.5, t_min=1e-30):
    t = t_ini
    fx = f_xy(x)
    while t >= t_min:
        x_trial = clip_to_box(x + t*p, box)
        p_eff = x_trial - x
        if f_xy(x_trial) <= fx + alpha*np.dot(g, p_eff):
            return t, x_trial
        t *= beta
    return 0.0, x

def gd_step(x, box):
    g = grad(x)
    p = -g
    return backtr(x, p, g, box, t_ini=1.0, alpha=1e-4, beta=0.5)

def safe_newton_dir(x, g, box, tau0=1e-6, tau_max=1e6):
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
        if tau > tau_max: break
    return -g, tau  # fallback

def newton_step(x, box):
    g = grad(x)
    p, _ = safe_newton_dir(x, g, box)
    return backtr(x, p, g, box, t_ini=1.0, alpha=1e-4, beta=0.5)

def gd_run(x0, box, max_iter=800, tol=1e-12, tag="GD"):
    x = clip_to_box(np.array(x0, dtype=float), box)
    for i in range(1, max_iter+1):
        g = grad(x); ng = np.linalg.norm(g)
        if ng < tol: return x, i-1
        t, x_new = gd_step(x, box)
        if t == 0.0: return x, i-1
        x = x_new
    return x, max_iter

def newton_run(x0, box, max_iters=200, eps=1e-8, tag="Newton"):
    x = clip_to_box(np.array(x0, dtype=float), box)
    for k in range(1, max_iters+1):
        g = grad(x)
        p, tau = safe_newton_dir(x, g, box, tau0=1e-6)
        # Newton decrement with same tau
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
        t, x_new = backtr(x, p, g, box, t_ini=1.0, alpha=1e-4, beta=0.5)
        if t == 0.0: return x, k-1
        x = x_new
    return x, max_iters

def run_all(starts, box, verbose_tag=""):
    results = []
    best_overall = {"x": None, "f": np.inf, "method": None, "iters": None, "start": None}
    best_by_method = {
        "GD":     {"x": None, "f": np.inf, "method": "GD",     "iters": None, "start": None},
        "Newton": {"x": None, "f": np.inf, "method": "Newton", "iters": None, "start": None},
    }
    for s in starts:
        x_gd, it_gd = gd_run(s, box, max_iter=2000, tol=1e-12, tag=f"GD{verbose_tag}")
        f_gd = f_xy(x_gd)
        r_gd = {"start": clip_to_box(np.array(s), box), "method": "GD", "x": x_gd, "f": f_gd, "iters": it_gd}
        results.append(r_gd)
        if f_gd < best_by_method["GD"]["f"]:
            best_by_method["GD"] = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": r_gd["start"]}
        if f_gd < best_overall["f"]:
            best_overall = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": r_gd["start"]}

        x_nt, it_nt = newton_run(s, box, max_iters=400, eps=1e-8, tag=f"Newton{verbose_tag}")
        f_nt = f_xy(x_nt)
        r_nt = {"start": clip_to_box(np.array(s), box), "method": "Newton", "x": x_nt, "f": f_nt, "iters": it_nt}
        results.append(r_nt)
        if f_nt < best_by_method["Newton"]["f"]:
            best_by_method["Newton"] = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": r_nt["start"]}
        if f_nt < best_overall["f"]:
            best_overall = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": r_nt["start"]}
    return best_overall, best_by_method, results
BOX = (-28, 28, -75, 75)

# build starts per quadrant strictly inside BOX
starts = []
for q in (1, 2, 3, 4):
    starts += random_starts_quadrant(n=8, q=q, box=BOX, seed=None)

best_overall, best_by_method, results = run_all(starts, box=BOX)

# print
def which_q(pt): return which_quadrant(pt, BOX)
print("BEST OVERALL:",
      best_overall["method"], "in Q", which_q(best_overall["x"]),
      "start=", best_overall["start"],
      "-> x*=", best_overall["x"],
      "f*=", best_overall["f"], "iters=", best_overall["iters"])
xmin,xmax,ymin,ymax = BOX
xs = np.linspace(xmin, xmax, 800)
ys = np.linspace(ymin, ymax, 800)
XX, YY = np.meshgrid(xs, ys)
ZZ = np.sin(XX + YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX+27)**2 + (YY+73)**2)/25.0)

plt.figure(figsize=(7.5,5.8))
ls = LightSource(azdeg=315, altdeg=45)
rgb = ls.shade(ZZ, cmap=plt.cm.viridis, vert_exag=0.6, blend_mode='soft')
plt.imshow(rgb, extent=[xmin, xmax, ymin, ymax], origin='lower', aspect='auto')
plt.contour(XX, YY, ZZ, levels=20, colors='white', linewidths=0.6, alpha=0.35)

# mark the per-method best that are inside BOX already
for m in ("GD","Newton"):
    b = best_by_method[m]
    if b["x"] is not None:
        plt.plot(b["x"][0], b["x"][1], 's' if m=="GD" else '^',
                 ms=9, color='orange' if m=="GD" else 'dodgerblue',
                 markeredgecolor='k', markeredgewidth=0.8,
                 label=f"{m} best")
plt.legend(loc="upper left", fontsize=9, frameon=True)
plt.tight_layout()
plt.show()
