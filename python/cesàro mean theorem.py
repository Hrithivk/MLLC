import numpy as np
import matplotlib.pyplot as plt

# Number of terms
N = 30
n = np.arange(1, N + 1)

# 1. Alternating sequence: 1, -1, 1, -1, ...
a_n = (-1) ** (n + 1)
b_n = np.cumsum(a_n) / n  # Cesaro mean of the sequence (converges to 0)

# 2. Grandi's series: 1 - 1 + 1 - 1 + ...
s_n = np.cumsum(a_n)      # Partial sums: 1, 0, 1, 0, ...
sigma_n = np.cumsum(s_n) / n  # Cesaro mean of partial sums (converges to 0.5)

# Print the first 6 values side by side
print("n | a_n | b_n (Seq Mean) | s_n (Partial Sum) | sigma_n (Series Mean)")
print("-" * 68)
for i in range(6):
    print(f"{n[i]:<2}| {a_n[i]:>3} | {b_n[i]:>14.3f} | {s_n[i]:>17} | {sigma_n[i]:>21.3f}")

# Plot both comparisons
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Left plot: Alternating Sequence
ax1.plot(n, a_n, 'o--', alpha=0.45, label='Original Sequence $a_n$')
ax1.plot(n, b_n, 's-', color='tab:blue', label='Cesàro Mean $b_n$')
ax1.axhline(0, color='red', linestyle=':', label='Cesàro Limit = 0')
ax1.set_title('Alternating Sequence ($1, -1, 1, -1, \dots$)')
ax1.set_xlabel('Term Index ($n$)')
ax1.set_ylabel('Value')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Right plot: Alternating Series (Grandi's Series)
ax2.plot(n, s_n, 'o--', alpha=0.45, label='Partial Sums $s_n$')
ax2.plot(n, sigma_n, 's-', color='tab:green', label='Cesàro Mean $\sigma_n$')
ax2.axhline(0.5, color='red', linestyle=':', label='Cesàro Sum = 0.5')
ax2.set_title("Grandi's Series ($1 - 1 + 1 - 1 + \dots$)")
ax2.set_xlabel('Term Index ($n$)')
ax2.set_ylabel('Value')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()