import numpy as np

def f_xy(p):
    x, y = float(p[0]), float(p[1])
    return x**10 + y**2

def grad(p):
    x, y = float(p[0]), float(p[1])
    return np.array([10.0 * x**9, 2.0 * y], dtype=float)

def hessian(p):
    x, y = float(p[0]), float(p[1])
    return np.array([[90.0 * x**8, 0.0],
                     [0.0,          2.0]], dtype=float)

def backtr(point, delta_x, g, t_ini=1.0, alpha=1e-4, beta=0.5, t_min=1e-30, max_backtracks=300):
    """Armijo backtracking line search: returns (t, x_new); (0.0, point) on failure."""
    x = point.astype(float)
    fx = f_xy(x)
    gd = float(np.dot(g, delta_x))

    # ensure descent; fallback to steepest descent
    if gd >= 0:
        delta_x = -g
        gd = float(np.dot(g, delta_x))
        if gd >= 0: # already stationary
            return 0.0, x

    t = float(t_ini)
    for _ in range(max_backtracks):
        x_new = x + t * delta_x
        if f_xy(x_new) <= fx + alpha * t * gd:
            return t, x_new
        t *= beta
        if t < t_min:
            break
    return 0.0, x

def gd_step(x):
    g = grad(x)
    d = -g
    return backtr(x, d, g, t_ini=1.0, alpha=1e-4, beta=0.5)
def _newton_decrement_and_dir(x, damping=1e-12):

    g = grad(x)
    H = hessian(x)
    Hd = H + damping * np.eye(2)
    d = np.linalg.solve(Hd, -g)
    lam2 = -np.dot(g, d) # equals g^T H^{-1} g when damping=0
    lam  = np.sqrt(max(lam2, 0.0))
    return lam, d, g
def run_newton(x0, max_iters=100, tol=1e-8):

    x = np.array(x0, dtype=float)
    for k in range(1, max_iters + 1):
        lam, d, g = _newton_decrement_and_dir(x, damping=1e-12)

        # Lambda-based stopping (common convex optimization criterion)
        if 0.5 * (lam ** 2) <= tol:
            return x, k-1

        t, x_new = backtr(x, d, g, t_ini=1.0, alpha=1e-4, beta=0.5)
        if t == 1e-30:# backtracking failed
            return x, k-1
        x = x_new
    return x

def newton_step(x, damping=1e-8):
    g = grad(x)
    H = hessian(x)
    Hd = H + damping * np.eye(2)# keep invertible near x=0
    try:
        d = np.linalg.solve(Hd, -g)
    except np.linalg.LinAlgError:
        d = -g # fallback
    return backtr(x, d, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def run_gd(x0, max_iters=1000, tol=1e-10):
    x = np.array(x0, dtype=float)
    for k in range(1, max_iters + 1):
        g = grad(x)
        if np.linalg.norm(g, 2) < tol:
            return x, k - 1
        t, x_new = gd_step(x)
        if t == 0.1e-30:
            return x, k - 1
        x = x_new
    return x, max_iters

def run_newton(x0, max_iters=200, tol=1e-10):
    x = np.array(x0, dtype=float)
    for k in range(1, max_iters + 1):
        g = grad(x)
        if np.linalg.norm(g, 2) < tol:
            return x, k - 1
        t, x_new = newton_step(x)
        if t == 0.0:
            return x, k - 1
        x = x_new
    return x, max_iters

x0 = np.array([100.0, 100.0])
xmin_gd, it_gd = run_gd(x0)
xmin_nt, it_nt = run_newton(x0)

print("GD     -> iters =", it_gd, "x* =", xmin_gd, "f* =", f_xy(xmin_gd))
print("Newton -> iters =", it_nt, "x* =", xmin_nt, "f* =", f_xy(xmin_nt))
