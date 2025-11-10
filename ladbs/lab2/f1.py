import numpy as np

def f_xy(point):
    x, y = point
    Q = (x + 27.0)**2 + (y + 73.0)**2
    E = np.exp(-Q / 25.0)
    return np.sin(x + y)**2 + 5.0 + np.cos(y)**2 - E

N = 100000000 
points = np.random.uniform(-5000, 5000, (N, 2))
x = points[:, 0]
y = points[:, 1]

f_values = np.sin(x + y)**2 + 5.0 + np.cos(y)**2 - np.exp(-((x + 27.0)**2 + (y + 73.0)**2) / 25.0)

min_f = np.min(f_values)
min_idx = np.argmin(f_values)
min_point = (x[min_idx], y[min_idx])

print(f"Minimum function value found: {min_f} at point {min_point}")

below_5_indices = np.where(f_values < 5)[0]
if len(below_5_indices) > 0:
    print(f"Found {len(below_5_indices)} points where f < 5.")
    first_below = below_5_indices[0]
    print(f"Example point: ({x[first_below]}, {y[first_below]}) with f = {f_values[first_below]}")
else:
    print("No points found below 5 in this run; try increasing N or running again.")