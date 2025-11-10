import numpy as np
import matplotlib.pyplot as plt

# Your existing functions (f_xy, grad, hession, backtracking, etc.) remain the same.

# Define the quadrants:
def get_quadrant(x, y):
    """Determine the quadrant of the point (x, y)."""
    if x >= 0 and y >= 0:
        return "q2"
    elif x >= 0 and y < 0:
        return "q3"
    elif x < 0 and y >= 0:
        return "q1"
    else:
        return "q4"

# Modify the run_all function to include quadrant checks
def run_all_by_quadrant(starts):
    results = []  # Store results for each quadrant and method
    best = {"x": None, "f": np.inf, "method": None, "iters": None, "start": None, "quadrant": None}

    # Create a dictionary to store results by quadrant
    quadrant_results = {"q1": [], "q2": [], "q3": [], "q4": []}

    for s in starts:
        # Determine the quadrant of the current start point
        quadrant = get_quadrant(s[0], s[1])
        
        # Run Gradient Descent
        x_gd, it_gd = gd_run(s, max_iter=2000, tol=1e-12)
        f_gd = f_xy(x_gd)
        quadrant_results[quadrant].append({"method": "GD", "start": s, "x": x_gd, "f": f_gd, "iters": it_gd})
        if f_gd < best["f"]:
            best = {"x": x_gd, "f": f_gd, "method": "GD", "iters": it_gd, "start": s, "quadrant": quadrant}
        
        # Run Newton's Method
        x_nt, it_nt = newton_run(s, max_iters=200, tol=1e-10)
        f_nt = f_xy(x_nt)
        quadrant_results[quadrant].append({"method": "Newton", "start": s, "x": x_nt, "f": f_nt, "iters": it_nt})
        if f_nt < best["f"]:
            best = {"x": x_nt, "f": f_nt, "method": "Newton", "iters": it_nt, "start": s, "quadrant": quadrant}
        
        # Print out results after each quadrant check
        print(f"Quadrant {quadrant}:")
        print(f"Start: {s}, Best Method: {best['method']} from start {best['start']} -> x*={best['x']}, f*={best['f']:.6f}, iters={best['iters']}")
        print("")

    return best, quadrant_results

# Running the modified function with random starts
np.random.seed(42)  # Set seed for reproducibility
starts = random_starts(40000, BOX_MIN, BOX_MAX, seed=42)

best, quadrant_results = run_all_by_quadrant(starts)

# Print the results per quadrant
for quadrant, res in quadrant_results.items():
    print(f"Results for Quadrant {quadrant}:")
    for r in res:
        print(f"{r['method']} -> x*={r['x']}, f*={r['f']:.6f}, iters={r['iters']}")
    print(f"Best in quadrant {quadrant}: {best['method']} from start {best['start']} -> x*={best['x']}, f*={best['f']:.6f}, iters={best['iters']}")
    print("")

# Optional: Plot the contours with minima marked
xs = np.linspace(-60, 10, 400)
ys = np.linspace(-90, -50, 400)
XX, YY = np.meshgrid(xs, ys)
ZZ = np.sin(XX + YY)**2 + 5.0 + np.cos(YY)**2 - np.exp(-((XX + 27)**2 + (YY + 73)**2) / 25.0)

plt.figure(figsize=(6, 5))
cs = plt.contour(XX, YY, ZZ, levels=30)
plt.clabel(cs, inline=True, fontsize=8)

# Plot the found minima (each point marked as 'o')
for quadrant in quadrant_results:
    for r in quadrant_results[quadrant]:
        plt.plot(r["x"][0], r["x"][1], 'o', ms=5, label=f"{r['method']} in {quadrant}")

plt.title("f(x, y) Contours with Found Minima by Method and Quadrant")
plt.xlabel("x")
plt.ylabel("y")
plt.tight_layout()
plt.legend()
plt.show()
