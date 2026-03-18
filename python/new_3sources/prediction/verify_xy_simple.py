"""
Verify XY mapping between grid and labels
"""
import numpy as np
import h5py
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Load data
data_path = os.path.join(CURRENT_DIR, "3_15_test_16dim_10k.h5")
with h5py.File(data_path, "r") as f:
    test_input = f["input"][7]
    test_label = f["label"][7]

# Grid parameters (same as generation code)
x_range = np.arange(-5000, 5000 + 200, 200)  # 51 points
y_range = np.arange(-5000, 5000 + 200, 200)  # 51 points

print("=" * 80)
print("XY Mapping Verification")
print("=" * 80)

# Extract true source positions
true_params = test_label[1:].reshape(3, 5)  # [3, 5] - X0,Y0,Z0,R,M
true_xy = true_params[:, :2]  # [3, 2] - X0, Y0

print("\nTrue source positions (from label):")
for i in range(3):
    print(f"  Source {i+1}: X0={true_xy[i,0]:.2f}m, Y0={true_xy[i,1]:.2f}m")

# Find magnetic field extrema
max_val = np.max(test_input)
min_val = np.min(test_input)
max_idx = np.unravel_index(np.argmax(test_input), test_input.shape)
min_idx = np.unravel_index(np.argmin(test_input), test_input.shape)

print(f"\nMagnetic field dimensions: {test_input.shape}")
print(f"Max field value: {max_val:.2f} nT at index (i={max_idx[0]}, j={max_idx[1]})")
print(f"Min field value: {min_val:.2f} nT at index (i={min_idx[0]}, j={min_idx[1]})")

print("\n" + "=" * 80)
print("Grid index to physical coordinate mapping:")
print("=" * 80)

# In numpy meshgrid with default indexing='xy':
# X[i,j] = x_range[j], Y[i,j] = y_range[i]
# So obs_data[i,j] corresponds to physical position (x_range[j], y_range[i])

print(f"\nMax field at index ({max_idx[0]}, {max_idx[1]}):")
print(f"  If obs_data[i,j] -> Y=y_range[i], X=x_range[j]:")
print(f"    Physical position: X={x_range[max_idx[1]]:.2f}m, Y={y_range[max_idx[0]]:.2f}m")
print(f"  If obs_data[i,j] -> X=x_range[i], Y=y_range[j]:")
print(f"    Physical position: X={x_range[max_idx[0]]:.2f}m, Y={y_range[max_idx[1]]:.2f}m")

print("\n" + "=" * 80)
print("Distance from field extrema to each source:")
print("=" * 80)

for i in range(3):
    x_src, y_src = true_xy[i]
    
    # Case 1: obs_data[i,j] -> Y=y_range[i], X=x_range[j]
    phys_x1, phys_y1 = x_range[max_idx[1]], y_range[max_idx[0]]
    dist1 = np.sqrt((x_src - phys_x1)**2 + (y_src - phys_y1)**2)
    
    # Case 2: obs_data[i,j] -> X=x_range[i], Y=y_range[j]  (swapped)
    phys_x2, phys_y2 = x_range[max_idx[0]], y_range[max_idx[1]]
    dist2 = np.sqrt((x_src - phys_x2)**2 + (y_src - phys_y2)**2)
    
    print(f"\nSource {i+1} at ({x_src:.2f}, {y_src:.2f}):")
    print(f"  Case 1 (standard): distance to max field = {dist1:.2f}m")
    print(f"  Case 2 (swapped):   distance to max field = {dist2:.2f}m")

print("\n" + "=" * 80)
print("Check min field position:")
print("=" * 80)

print(f"\nMin field at index ({min_idx[0]}, {min_idx[1]}):")
print(f"  Case 1: X={x_range[min_idx[1]]:.2f}m, Y={y_range[min_idx[0]]:.2f}m")
print(f"  Case 2: X={x_range[min_idx[0]]:.2f}m, Y={y_range[min_idx[1]]:.2f}m")

for i in range(3):
    x_src, y_src = true_xy[i]
    phys_x1, phys_y1 = x_range[min_idx[1]], y_range[min_idx[0]]
    dist1 = np.sqrt((x_src - phys_x1)**2 + (y_src - phys_y1)**2)
    phys_x2, phys_y2 = x_range[min_idx[0]], y_range[min_idx[1]]
    dist2 = np.sqrt((x_src - phys_x2)**2 + (y_src - phys_y2)**2)
    print(f"  Source {i+1}: Case1 dist={dist1:.2f}m, Case2 dist={dist2:.2f}m")

print("\n" + "=" * 80)
print("CONCLUSION:")
print("If Case 1 distances are smaller, XY mapping is CORRECT.")
print("If Case 2 distances are smaller, XY mapping is SWAPPED.")
print("=" * 80)
