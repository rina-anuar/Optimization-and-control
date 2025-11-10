import numpy as np

def f_xy(p):
    x, y = p
    return x**10 + y**2

def grad(p):
    x, y = p
    return np.array([10.0*x**9, 2.0*y], dtype=float)

def hessian(p):
    x, y = p
    return np.array([[90.0*x**8, 0.0],
                     [0.0,        2.0]], dtype=float)

def backtr(point, delta_x, g, t_ini=1.0, alpha=0.25, beta=0.5,t_min=1e-30, max_backtracks=300):
    x = point.astype(float)
    """if np.dot(g, delta_x) >= 0:
        delta_x = -g.copy()"""

    fx = f_xy(x)
    gd = np.dot(g, delta_x)#directional derivative at x along delta_x, shows dec or inc 
    t = t_ini

    x_new = x + t * delta_x
    if f_xy(x_new) <= fx + alpha * t * gd:#Armijo condition
        return t, x_new
    t *= beta
    if t < t_min:
        return 0.0, x#failed to find a step

def gd_step(x):
    g = grad(x)
    d = -g
    return backtr(x, d, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def newton_step(x, damping=1e-12):
    g = grad(x)
    H = hessian(x)
    Hd = H #+ damping * np.eye(2)
    d = np.linalg.solve(Hd, -g)  #solve H d = -g
    return backtr(x, d, g, t_ini=1.0, alpha=1e-4, beta=0.5)

def run_gd(x0, max_iters=65, tol=1e-8):
    x = np.array(x0, dtype=float)
    for k in range(1, max_iters+1):
        g = grad(x)
        if np.linalg.norm(g) < tol:#converged
            return x, k-1
        t, x_new = gd_step(x)
        if t == 0.0:# backtracking failed stop
            return x, k-1
        x = x_new
    return x

def run_newton(x0, max_iters=100, tol=1e-8):
    x = np.array(x0, dtype=float)
    for k in range(1, max_iters+1):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return x, k-1
        t, x_new = newton_step(x)
        if t == 0.0:
            return x, k-1
        x = x_new
    return x

x0 = np.array([200, 200])
xmin_gd = run_gd(x0)
xmin_nt = run_newton(x0)

print("GD   -> x* =", xmin_gd, "f* =", f_xy(xmin_gd))
print("Newton -> x* =", xmin_nt, "f* =", f_xy(xmin_nt))
