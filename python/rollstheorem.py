import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import sympy as sp

x_sym = sp.Symbol("x")
f_sym = x_sym**3 - 3 * x_sym  # f(-sqrt(3)) = f(sqrt(3)) = 0
df_sym = sp.diff(f_sym, x_sym)

f = sp.lambdify(x_sym, f_sym, "numpy")
df = sp.lambdify(x_sym, df_sym, "numpy")

a, b = -np.sqrt(3), 0
c_vals = [float(r) for r in sp.solve(df_sym, x_sym) if a < float(r) < b]

xs = np.linspace(a - 0.5, b + 0.5, 400)
cs_anim = np.linspace(a + 0.05, b - 0.05, 120)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(xs, f(xs), lw=2, label=r"$f(x) = x^3 - 3x$")
ax.scatter([a, b], [f(a), f(b)], color="black", zorder=5, label="Endpoints")
ax.axhline(f(a), color="gray", ls="--", lw=1, label="Equal endpoint height")

for c in c_vals:
  ax.scatter([c], [f(c)], color="crimson", s=60, zorder=6)
  ax.annotate(
      f"c ≈ {c:.2f}",
      (c, f(c)),
      textcoords="offset points",
      xytext=(0, 10),
      ha="center",
  )

(tangent_line,) = ax.plot([], [], color="crimson", lw=2, label="Tangent line")
(point_dot,) = ax.plot([], [], "o", color="crimson")

ax.set_xlim(xs[0], xs[-1])
ax.set_ylim(-5, 5)
ax.set_title("Rolle's Theorem: Guaranteed Horizontal Tangent")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)


roots_in_ab = [c for c in c_vals if a < c < b]
base_xs = np.linspace(a + 0.05, b - 0.05, 120)

schedule = []
pause_frames = 25
for x in base_xs:
  schedule.append(x)
  if any(abs(x - r) < 0.01 for r in roots_in_ab):
    schedule.extend([x] * pause_frames)
    roots_in_ab = [r for r in roots_in_ab if abs(x - r) >= 0.03]


def update(frame):
  x0 = schedule[frame]
  y0, m = float(f(x0)), float(df(x0))
  span = np.array([-0.8, 0.8])
  tangent_line.set_data(x0 + span, y0 + m * span)
  point_dot.set_data([x0], [y0])

  is_flat = abs(m) < 0.05
  ax.set_title(
      f"x = {x0:.2f} | slope f'(x) = {m:+.2f}"
      + ("  <-- SLOPE = 0" if is_flat else ""),
      color="crimson" if is_flat else "black",
      fontweight="bold" if is_flat else "normal",
  )
  return tangent_line, point_dot


anim = FuncAnimation(fig, update, frames=len(schedule), interval=50, blit=False)
# anim.save("exports/rolles_theorem.gif", writer="pillow", fps=24)
plt.show()