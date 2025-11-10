print(-4.00000001 < -4.00000002)
print(-4.00000001 < -4.00000002 + 0.000001)

import numpy as np

# Create a 1D array
arr_1d = np.array([1, 2, 3, 4, 5])
print(f"Original 1D array:\n{arr_1d}\nShape: {arr_1d.shape}")

# Reshape to a 2D array with one column
arr_2d_column = arr_1d.reshape(-1, 1)
print(f"\nReshaped 2D array (column vector):\n{arr_2d_column}\nShape: {arr_2d_column.shape}")