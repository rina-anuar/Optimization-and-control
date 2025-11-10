# ================== YOUR ORIGINAL CORE (unchanged) ============================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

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
    return -g, tau

def newton_step(x, box):
    g = grad(x)
    p, _ = safe_newton_dir(x, g, box)
    return backtr(x, p, g, box, t_ini=1.0, alpha=1e-4, beta=0.5)

def gd_run(x0, box, max_iter=2000, tol=1e-12, tag="GD"):
    x = clip_to_box(np.array(x0, dtype=float), box)
    for i in range(1, max_iter+1):
        g = grad(x); ng = np.linalg.norm(g)
        if ng < tol: return x, i-1
        t, x_new = gd_step(x, box)
        if t == 0.0: return x, i-1
        x = x_new
    return x, max_iter

def newton_run(x0, box, max_iters=400, eps=1e-8, tag="Newton"):
    x = clip_to_box(np.array(x0, dtype=float), box)
    for k in range(1, max_iters+1):
        g = grad(x)
        p, tau = safe_newton_dir(x, g, box, tau0=1e-6)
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

# ================== NEW: strict per-quadrant BOX flow =========================

def split_into_quadrant_boxes(box):
    """Return strict sub-box for each quadrant (1..4) inside 'box'."""
    xmin, xmax, ymin, ymax = box
    cx, cy = center_of(box)
    return {
        1: (cx, xmax,  cy, ymax),
        2: (xmin, cx,  cy, ymax),
        3: (xmin, cx,  ymin, cy),
        4: (cx, xmax,  ymin, cy),
    }

def random_starts_in_box(n, box, seed=None):
    xmin, xmax, ymin, ymax = box
    rng = np.random.default_rng(seed)
    xs = rng.uniform(xmin, xmax, size=n)
    ys = rng.uniform(ymin, ymax, size=n)
    return [np.array([x, y], dtype=float) for x, y in zip(xs, ys)]

def run_quadrant_boxes_report(global_box, starts_per_q=8, seed=None, print_each_start=True):
    """
    For the given GLOBAL BOX, split into 4 strict quadrant boxes and run:
      - several random starts per quadrant (inside that quadrant's own box),
      - both GD and Newton from each start,
      - print every attempt,
      - print BEST PER FINAL QUADRANT (by method) in the requested format.
    Returns (per_q_best, all_results).
    """
    rng = np.random.default_rng(seed)
    qboxes = split_into_quadrant_boxes(global_box)
    all_results = []
    per_q_best = {1: {"GD": None, "Newton": None},
                  2: {"GD": None, "Newton": None},
                  3: {"GD": None, "Newton": None},
                  4: {"GD": None, "Newton": None}}

    for q in (1,2,3,4):
        qbox = qboxes[q]
        print(f"\n=== Quadrant {q} BOX: x∈[{qbox[0]:.6f},{qbox[1]:.6f}], y∈[{qbox[2]:.6f},{qbox[3]:.6f}] ===")
        starts_q = random_starts_in_box(
            n=starts_per_q,
            box=qbox,
            seed=None if seed is None else int(rng.integers(0, 2**31-1))
        )

        # track best per method in this quadrant
        best_gd = None
        best_nt = None

        for idx, s in enumerate(starts_q, start=1):
            # GD
            x_gd, it_gd = gd_run(s, qbox, max_iter=2000, tol=1e-12)
            f_gd = f_xy(x_gd)
            rec_gd = {"q": q, "method": "GD", "start": s, "x": x_gd, "f": f_gd, "iters": it_gd}
            all_results.append(rec_gd)
            if print_each_start:
                print(f"[Q{q} start {idx:02d}] GD     -> x*={x_gd}, f*={f_gd:.12f}, iters={it_gd}, start={s}")
            if (best_gd is None) or (f_gd < best_gd["f"]):
                best_gd = rec_gd

            # Newton
            x_nt, it_nt = newton_run(s, qbox, max_iters=400, eps=1e-8)
            f_nt = f_xy(x_nt)
            rec_nt = {"q": q, "method": "Newton", "start": s, "x": x_nt, "f": f_nt, "iters": it_nt}
            all_results.append(rec_nt)
            if print_each_start:
                print(f"[Q{q} start {idx:02d}] Newton -> x*={x_nt}, f*={f_nt:.12f}, iters={it_nt}, start={s}")
            if (best_nt is None) or (f_nt < best_nt["f"]):
                best_nt = rec_nt

        per_q_best[q]["GD"] = best_gd
        per_q_best[q]["Newton"] = best_nt

    # final requested block
    print("\nBEST PER FINAL QUADRANT (by method):")
    for q in (1,2,3,4):
        for m in ("GD", "Newton"):
            b = per_q_best[q][m]
            if b is None:
                print(f"Q{q} — {m}: (no solution landed in this quadrant)")
            else:
                print(f"Q{q} — {m}: start={b['start']} -> x*={b['x']}, f*={b['f']:.12f}, iters={b['iters']}")

    # overall best (optional)
    cands = [per_q_best[q][m] for q in (1,2,3,4) for m in ("GD","Newton") if per_q_best[q][m] is not None]
    if cands:
        overall_best = min(cands, key=lambda r: r["f"])
        print("\n### OVERALL BEST ###")
        print(f"{overall_best['method']} in Q{overall_best['q']} -> x*={overall_best['x']}, "
              f"f*={overall_best['f']:.12f}, iters={overall_best['iters']}, start={overall_best['start']}")
    else:
        overall_best = None
        print("\n### OVERALL BEST ###\n(no solutions)")

    return per_q_best, all_results, qboxes, overall_best

# ================== NEW: full-domain plotting (no zoom) =======================

def plot_full_domain_with_quadrant_boxes(full_box, results, qboxes, title="FULL domain (no zoom)"):
    xmin, xmax, ymin, ymax = full_box
    xs = np.linspace(xmin, xmax, 600)
    ys = np.linspace(ymin, ymax, 600)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = np.sin(XX + YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX+27)**2 + (YY+73)**2)/25.0)

    plt.figure(figsize=(9.5, 7.0))
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(ZZ, cmap=plt.cm.viridis, vert_exag=0.6, blend_mode='soft')
    plt.imshow(rgb, extent=[xmin, xmax, ymin, ymax], origin='lower', aspect='auto')
    plt.contour(XX, YY, ZZ, levels=25, colors='white', linewidths=0.6, alpha=0.25)

    # color by quadrant
    q_color = {1: 'C0', 2: 'C1', 3: 'C2', 4: 'C3'}

    # plot starts & convergences
    for rec in results:
        q = rec["q"]; col = q_color[q]
        s = rec["start"]; xstar = rec["x"]
        plt.plot(s[0], s[1], '.', ms=2.0, color=col, alpha=0.45)
        marker = 's' if rec["method"] == "GD" else '^'
        plt.plot(xstar[0], xstar[1], marker, ms=6, color=col,
                 markeredgecolor='k', markeredgewidth=0.7)

    # draw the four quadrant boxes (strict sub-boxes)
    for q in (1,2,3,4):
        bxmin, bxmax, bymin, bymax = qboxes[q]
        plt.plot([bxmin,bxmax,bxmax,bxmin,bxmin],
                 [bymin,bymin,bymax,bymax,bymin],
                 '--', lw=1.2, color='w', alpha=0.9, label=None)

    plt.title(title); plt.xlabel("x"); plt.ylabel("y")
    plt.tight_layout(); plt.show()

# ================== DEMO: one manual GLOBAL BOX run ===========================
if __name__ == "__main__":
    # You change this GLOBAL BOX by hand between runs:
    BOX = (-27, 27, -74, 74)  # <-- edit manually each time

    per_q_best, all_results, qboxes, overall_best = run_quadrant_boxes_report(
        global_box=BOX, starts_per_q=8, seed=None, print_each_start=True
    )

    # Always show the FULL domain; overlay all points + the 4 quadrant sub-boxes:
    FULL = (-5000.0, 5000.0, -5000.0, 5000.0)
    plot_full_domain_with_quadrant_boxes(FULL, all_results, qboxes,
        title="All starts & convergences on FULL domain (4 quadrant BOXes drawn)")
