import math
import matplotlib.pyplot as plt
import numpy as np

xs = np.linspace(-2 * np.pi, 2 * np.pi, 500)
y_true = np.sin(xs)

plt.figure(figsize=(9, 4.8))
plt.plot(xs, y_true, color="black", lw=2.5, label="sin(x)")

for deg in [1, 3, 5, 9,11,13]:
  poly = np.zeros_like(xs)
  for k in range(deg + 1):
    if k % 2 == 1:
      sign = -1.0 if ((k - 1) // 2) % 2 else 1.0
      poly += sign * (xs**k) / math.factorial(k)
  plt.plot(xs, poly, lw=1.6, ls="--", label=f"P_{deg}(x)")

plt.ylim(-2.5, 2.5)
plt.axhline(0, color="gray", lw=0.7)
plt.axvline(0, color="gray", lw=0.7)
plt.title("Maclaurin Approximations of sin(x) Around a = 0")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()