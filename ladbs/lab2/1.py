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

BOX_MIN, BOX_MAX = -5000.0, 5000.0

def backtr(x, p, g, t_ini=1.0, alpha=1e-4, beta=0.5, t_min=1e-30, max_backtracks=200):
    """Armijo with projection to the box; uses the *effective* step in the test."""
    t = t_ini
    fx = f_xy(x)
    for _ in range(max_backtracks):
        x_trial = x + t * p
        x_trial = np.clip(x_trial, BOX_MIN, BOX_MAX)
        p_eff = x_trial - x                      # actual step after projection
        if np.allclose(p_eff, 0):
            break
        if f_xy(x_trial) <= fx + alpha * np.dot(g, p_eff):
            return t, x_trial
        t *= beta
        if t < t_min:
            break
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

# ---------- run ----------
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

print(f"\nBEST: {best['method']} from start {best['start']} -> x*={best['x']}, f*={best['f']:.6f}, iters={best['iters']}")