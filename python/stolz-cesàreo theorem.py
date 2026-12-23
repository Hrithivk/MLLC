import matplotlib.pyplot as plt
import numpy as np

# 1. Define n and the two sequences
n = np.arange(1, 31)
a_n = np.cumsum(n**2)  # 1^2 + 2^2 + ... + n^2
b_n = n**3  # n^3

# 2. Compute original ratio and forward-difference ratio
original_ratio = a_n / b_n
diff_ratio = np.diff(a_n) / np.diff(b_n)  # Length is len(n) - 1

# 3. Plot both curves and the limit line
plt.figure(figsize=(9, 5))
plt.plot(n, original_ratio, marker='o', markersize=4, label=r'$\frac{a_n}{b_n}$ (Original Ratio)')
plt.plot(n[:-1], diff_ratio, marker='s', markersize=4, label=r'$\frac{a_{n+1} - a_n}{b_{n+1} - b_n}$ (Difference Ratio)')

# Reference line for the limit 1/3
plt.axhline(1 / 3, color='red', linestyle='--', linewidth=1.5, label=r'Limit = $\frac{1}{3}$')

plt.title('Stolz–Cesàro Theorem Visualization')
plt.xlabel('n')
plt.ylabel('Ratio Value')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()