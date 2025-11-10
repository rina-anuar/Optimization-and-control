
#top 0;40 itnwill be final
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

def random_starts_quadrant(n, q, box, seed=42):
    xmin, xmax, ymin, ymax = box
    rng = np.random.default_rng(seed)  # fixed seed => deterministic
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

# ---------- line search ----------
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
    p, tau = safe_newton_dir(x, g, box)
    t, x_new = backtr(x, p, g, box, t_ini=1.0, alpha=1e-4, beta=0.5)
    return t, x_new, tau

# ---------- traced runs (per-iteration logs) ----------
def gd_run_trace(x0, box, max_iter=800, tol=1e-12):
    x = clip_to_box(np.array(x0, dtype=float), box)
    trace = []
    for k in range(1, max_iter+1):
        g = grad(x)
        ng = float(np.linalg.norm(g))
        f = float(f_xy(x))
        if ng < tol:
            trace.append({"k": k-1, "f": f, "ng": ng, "t": 0.0, "x": x.copy(), "note": "converged"})
            return x, k-1, trace
        t, x_new = gd_step(x, box)
        f_new = float(f_xy(x_new))
        ng_new = float(np.linalg.norm(grad(x_new)))
        trace.append({"k": k, "f": f_new, "ng": ng_new, "t": float(t), "x": x_new.copy()})
        if t == 0.0:
            return x, k-1, trace
        x = x_new
    return x, max_iter, trace

def newton_run_trace(x0, box, max_iters=200, eps=1e-8):
    x = clip_to_box(np.array(x0, dtype=float), box)
    trace = []
    for k in range(1, max_iters+1):
        g = grad(x)
        p, tau = safe_newton_dir(x, g, box, tau0=1e-6)
        # Newton decrement with same tau (regularized)
        try:
            H = hession(x)
            L = np.linalg.cholesky(H + tau*np.eye(2))
            y = np.linalg.solve(L, g)
            v = np.linalg.solve(L.T, y)
            lam_sq = float(np.dot(g, v))
        except np.linalg.LinAlgError:
            lam_sq = float(np.dot(g, g))
        if lam_sq/2.0 <= eps:
            trace.append({"k": k-1, "f": float(f_xy(x)), "ng": float(np.linalg.norm(g)),
                          "t": 0.0, "x": x.copy(), "tau": float(tau), "lam2": lam_sq, "note": "converged"})
            return x, k-1, trace
        t, x_new = backtr(x, p, g, box, t_ini=1.0, alpha=1e-4, beta=0.5)
        f_new = float(f_xy(x_new))
        ng_new = float(np.linalg.norm(grad(x_new)))
        trace.append({"k": k, "f": f_new, "ng": ng_new, "t": float(t), "x": x_new.copy(),
                      "tau": float(tau), "lam2": lam_sq})
        if t == 0.0:
            return x, k-1, trace
        x = x_new
    return x, max_iters, trace# ---------- small helper: choose left/right reps inside a quadrant ----------
def left_right_indices_by_x(points):
    """
    Given a list/array of 2D points in one quadrant, return (left_idx, right_idx)
    where 'left' is the minimal x (tie -> minimal y), and 'right' is the maximal x
    (tie -> maximal y). Guaranteed deterministic.
    """
    if not points:
        return None, None
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    # primary key: x; tie-break: y
    order = np.lexsort((ys, xs))          # ascending by x then y
    left_idx = int(order[0])
    right_idx = int(order[-1])
    return left_idx, right_idx

# ---------- printing helpers (tag-aware) ----------
def fmt_xy(x):
    return f"({x[0]: .6f}, {x[1]: .6f})"

def print_trace(method, q, start, trace, tag=None):
    tag_str = f" [{tag}]" if tag else ""
    print(f"\n[Q{q}] {method}{tag_str} start {fmt_xy(start)}")
    print(" iter |  step(t)      f(x)         ||g||        x")
    print("------|-----------|--------------|-----------|--------------------------")
    for rec in trace:
        note = ("  <- " + rec.get("note","")) if ("note" in rec) else ""
        print(f"{rec['k']:5d} | {rec['t']: .3e} | {rec['f']: .9f} | {rec['ng']: .3e} | {fmt_xy(rec['x'])}{note}")

# ---------- run all starts, but show BC-left/BC-right + BEST traces per quadrant ----------
def run_all_with_traces(starts, box, print_each_iter=False,
                        show_lr_traces=True, show_best_traces=True):
    """
    - Groups starts by quadrant.
    - For each quadrant, identifies BC-LEFT (min x) and BC-RIGHT (max x) representatives.
    - Runs GD and Newton from every start (with clipping & backtracking as in your code).
    - Records the BEST run per (quadrant, method) including its full trace.
    - Prints (by default) the traces for:
         * BC-LEFT (GD & Newton),
         * BC-RIGHT (GD & Newton),
         * BEST (GD & Newton)  <-- always shows the *best* per quadrant per method.
    - Finally prints the compact 'best per quadrant' summary lines as before.
    """
    # group starts by quadrant
    q_groups = {1: [], 2: [], 3: [], 4: []}
    for s in starts:
        q_groups[which_quadrant(s, box)].append(np.array(s, dtype=float))

    # containers for best records (store trace too)
    best_by_q_method = {
        (q, m): {"f": np.inf, "x": None, "iters": None, "start": None, "trace": None}
        for q in (1, 2, 3, 4)
        for m in ("GD", "Newton")
    }

    # optional per-quadrant BC traces
    lr_traces = {
        # keys like (q, "left", "GD") or (q, "right", "Newton") -> {"start":..., "trace":...}
    }

    for q in (1, 2, 3, 4):
        pts = q_groups[q]
        if not pts:
            continue

        # pick BC-LEFT / BC-RIGHT reps for this quadrant
        li, ri = left_right_indices_by_x(pts)
        left_idx = li if li is not None else None
        right_idx = ri if ri is not None else None

        if print_each_iter:
            print(f"\n======================= Quadrant {q} =======================")

        # iterate all starts in this quadrant
        for i, s in enumerate(pts):
            # ---- GD ----
            x_gd, it_gd, tr_gd = gd_run_trace(s, box)
            if print_each_iter: print_trace("GD    ", q, s, tr_gd)
            f_gd = float(f_xy(x_gd))
            if f_gd < best_by_q_method[(q, "GD")]["f"]:
                best_by_q_method[(q, "GD")] = {
                    "f": f_gd, "x": x_gd, "iters": it_gd, "start": s.copy(), "trace": tr_gd
                }
            # record BC-left/right traces if this is the representative
            if show_lr_traces and (left_idx is not None) and (i == left_idx):
                lr_traces[(q, "left", "GD")] = {"start": s.copy(), "trace": tr_gd}
            if show_lr_traces and (right_idx is not None) and (i == right_idx):
                lr_traces[(q, "right", "GD")] = {"start": s.copy(), "trace": tr_gd}

            # ---- Newton ----
            x_nt, it_nt, tr_nt = newton_run_trace(s, box)
            if print_each_iter: print_trace("Newton", q, s, tr_nt)
            f_nt = float(f_xy(x_nt))
            if f_nt < best_by_q_method[(q, "Newton")]["f"]:
                best_by_q_method[(q, "Newton")] = {
                    "f": f_nt, "x": x_nt, "iters": it_nt, "start": s.copy(), "trace": tr_nt
                }
            # record BC-left/right traces if this is the representative
            if show_lr_traces and (left_idx is not None) and (i == left_idx):
                lr_traces[(q, "left", "Newton")] = {"start": s.copy(), "trace": tr_nt}
            if show_lr_traces and (right_idx is not None) and (i == right_idx):
                lr_traces[(q, "right", "Newton")] = {"start": s.copy(), "trace": tr_nt}

        # ---- After processing this quadrant, print requested traces ----
        if show_lr_traces:
            # BC-LEFT
            for method in ("GD", "Newton"):
                key = (q, "left", method)
                if key in lr_traces:
                    rec = lr_traces[key]
                    print_trace(method, q, rec["start"], rec["trace"], tag="BC-LEFT")
            # BC-RIGHT
            for method in ("GD", "Newton"):
                key = (q, "right", method)
                if key in lr_traces:
                    rec = lr_traces[key]
                    print_trace(method, q, rec["start"], rec["trace"], tag="BC-RIGHT")

        if show_best_traces:
            for method in ("GD", "Newton"):
                rec = best_by_q_method[(q, method)]
                if rec["trace"] is not None:
                    print_trace(method, q, rec["start"], rec["trace"], tag="BEST")

    # final best-per-quadrant summary (for BOTH methods)
    print("\n===================== BEST PER QUADRANT =====================")
    for q in (1,2,3,4):
        for method in ("GD","Newton"):
            rec = best_by_q_method[(q, method)]
            if rec["x"] is None:
                print(f"[Q{q}] {method}: no starts")
                continue
            print(f"[Q{q}] {method:6s} | start {fmt_xy(rec['start'])} "
                  f"-> x* {fmt_xy(rec['x'])} | f* = {rec['f']:.12f} | iters = {rec['iters']}")

    return best_by_q_method
# ============================ RUN & PLOT ============================
def normalize_box(box, eps=1e-6):
    xmin, xmax, ymin, ymax = box
    if xmax <= xmin: xmax = xmin + eps
    if ymax <= ymin: ymax = ymin + eps
    return (xmin, xmax, ymin, ymax)

# use it once, before any runs/plots:
BOX = normalize_box((-29, -25, -75.0, -72.0))

# соберём старты по квадрантам (чуть разный seed, чтобы точки не совпадали)
starts = []
for q in (1, 2, 3, 4):
    starts += random_starts_quadrant(n=8, q=q, box=BOX, seed=42 + q)

# запуски с печатью трасс BC-LEFT/RIGHT и BEST
best_by_q_method = run_all_with_traces(
    starts, box=BOX,
    print_each_iter=False,   # не спамить все итерации для *каждой* стартовой точки
    show_lr_traces=True,     # печатать BC-LEFT / BC-RIGHT трассы
    show_best_traces=True    # печатать BEST трассы
)

# --------- визуализация: shaded-contour и метки лучших точек ---------
xmin, xmax, ymin, ymax = BOX
xs = np.linspace(xmin, xmax, 600)
ys = np.linspace(ymin, ymax, 600)
XX, YY = np.meshgrid(xs, ys)

# та же формула, что и в f_xy (без вызова внутри цикла)
ZZ = np.sin(XX + YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX + 27.0)**2 + (YY + 73.0)**2) / 25.0)

plt.figure(figsize=(7.8, 6.0))
ls = LightSource(azdeg=315, altdeg=45)
rgb = ls.shade(ZZ, cmap=plt.cm.viridis, vert_exag=0.6, blend_mode='soft')
plt.imshow(rgb, extent=[xmin, xmax, ymin, ymax], origin='lower', aspect='auto')
plt.contour(XX, YY, ZZ, levels=24, colors='white', linewidths=0.6, alpha=0.35)

# отметим лучшие по методу/квадранту
markers = {("GD", 1): 's', ("GD", 2): 's', ("GD", 3): 's', ("GD", 4): 's',
           ("Newton", 1): '^', ("Newton", 2): '^', ("Newton", 3): '^', ("Newton", 4): '^'}
colors  = {("GD", 1): 'orange', ("GD", 2): 'orange', ("GD", 3): 'orange', ("GD", 4): 'orange',
           ("Newton", 1): 'dodgerblue', ("Newton", 2): 'dodgerblue',
           ("Newton", 3): 'dodgerblue', ("Newton", 4): 'dodgerblue'}

for q in (1, 2, 3, 4):
    for method in ("GD", "Newton"):
        rec = best_by_q_method[(q, method)]
        if rec["x"] is None:
            continue
        plt.plot(rec["x"][0], rec["x"][1],
                 markers[(method, q)], ms=9, color=colors[(method, q)],
                 markeredgecolor='k', markeredgewidth=0.9,
                 label=f"{method} best Q{q}")

# дополнительно отметим сами BC-LEFT/RIGHT старты крестиками (для наглядности)
q_groups = {1: [], 2: [], 3: [], 4: []}
for s in starts:
    q_groups[which_quadrant(s, BOX)].append(np.array(s, dtype=float))

for q in (1, 2, 3, 4):
    pts = q_groups[q]
    if not pts:
        continue
    li, ri = left_right_indices_by_x(pts)
    if li is not None:
        sx, sy = pts[li]
        plt.plot(sx, sy, 'x', ms=7, mew=1.5, label=f"Q{q} BC-LEFT start")
    if ri is not None:
        sx, sy = pts[ri]
        plt.plot(sx, sy, 'x', ms=7, mew=1.5, label=f"Q{q} BC-RIGHT start")

# уберём дубликаты легенды
handles, labels = plt.gca().get_legend_handles_labels()
uniq = dict(zip(labels, handles))
plt.legend(uniq.values(), uniq.keys(), loc="upper left", fontsize=8, frameon=True)

plt.xlabel("x"); plt.ylabel("y"); plt.title("Best per quadrant (GD vs Newton) + BC starts")
plt.tight_layout()
plt.show()
