import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import sympy as sp

x_sym = sp.Symbol("x")
f_sym = x_sym**3 - 2 * x_sym + 1
df_sym = sp.diff(f_sym, x_sym)

f = sp.lambdify(x_sym, f_sym, "numpy")
df = sp.lambdify(x_sym, df_sym, "numpy")

a, b = -1.5, 2.0
fa, fb = float(f(a)), float(f(b))
m_sec = (fb - fa) / (b - a)

# Solve f'(c) = m_sec inside (a, b)
c_vals = [
    float(r.evalf())
    for r in sp.solve(sp.Eq(df_sym, m_sec), x_sym)
    if r.is_real and a < float(r.evalf()) < b
]

xs = np.linspace(a - 0.5, b + 0.5, 400)
base_xs = np.linspace(a + 0.05, b - 0.05, 140)

# Build a frame schedule that pauses at each valid c in (a, b)
schedule = []
pause_frames = 25
hit_roots = [False] * len(c_vals)

for x in base_xs:
  schedule.append(float(x))
  for i, r in enumerate(c_vals):
    if not hit_roots[i] and abs(x - r) <= (base_xs[1] - base_xs[0]):
      schedule.extend([float(r)] * pause_frames)
      hit_roots[i] = True

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(xs, f(xs), lw=2, label=r"$f(x) = x^3 - 2x + 1$")

# Secant line across [a, b]
ax.plot([a, b], [fa, fb], "--", color="navy", lw=1.8, label=f"Secant (slope = {m_sec:+.2f})")
ax.scatter([a, b], [fa, fb], color="navy", zorder=5, label="Endpoints")

for c in c_vals:
  ax.scatter([c], [float(f(c))], color="crimson", s=65, zorder=6)
  ax.annotate(
      f"c ≈ {c:.2f}",
      (c, float(f(c))),
      textcoords="offset points",
      xytext=(0, 12),
      ha="center",
      color="crimson",
      fontweight="bold",
  )

(tangent_line,) = ax.plot([], [], color="crimson", lw=2.2, label="Tangent line")
(point_dot,) = ax.plot([], [], "o", color="crimson", zorder=7)

ax.set_xlim(xs[0], xs[-1])
ax.set_ylim(min(f(xs)) - 1.5, max(f(xs)) + 1.5)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)


def update(frame):
  x0 = schedule[frame]
  y0 = float(f(x0))
  m_tan = float(df(x0))

  span = np.array([-0.75, 0.75])
  tangent_line.set_data(x0 + span, y0 + m_tan * span)
  point_dot.set_data([x0], [y0])

  is_parallel = abs(m_tan - m_sec) < 0.08
  ax.set_title(
      f"x = {x0:+.2f} | f'(x) = {m_tan:+.2f} | secant = {m_sec:+.2f}"
      + ("  <-- PARALLEL (SLOPE MATCH)" if is_parallel else ""),
      color="crimson" if is_parallel else "black",
      fontweight="bold" if is_parallel else "normal",
  )
  return tangent_line, point_dot


anim = FuncAnimation(fig, update, frames=len(schedule), interval=50, blit=False)
# anim.save("exports/lagrange_mvt.gif", writer="pillow", fps=24)
plt.show()