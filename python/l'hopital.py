import matplotlib.pyplot as plt
import numpy as np

f = lambda x: np.sin(x)
g = lambda x: x
df = lambda x: np.cos(x)
dg = lambda x: np.ones_like(x)

xs = np.linspace(-1.5, 1.5, 400)
# Near x=0, compare f(x)/g(x) to exact limit 1
x_zoom = np.linspace(1e-4, 0.5, 300)
ratio = f(x_zoom) / g(x_zoom)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))

ax1.plot(xs, f(xs), label="f(x) = sin(x)")
ax1.plot(xs, g(xs), "--", label="g(x) = x")
ax1.scatter([0], [0], color="crimson", zorder=5)
ax1.set_title("Both hit 0 at x = 0 (0/0 form)")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(x_zoom, ratio, color="crimson", lw=2, label="sin(x)/x")
ax2.axhline(df(0.0) / dg(0.0), color="black", ls="--", label="f'(0)/g'(0) = 1")
ax2.set_title("Ratio locks onto derivative ratio")
ax2.set_xlabel("x -> 0+")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()