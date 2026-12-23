import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import sympy as sp


def animate_cauchy_mvt(save_path: str | None = None) -> None:
  t_sym = sp.Symbol("t")

  # Two functions f(t) and g(t) for the parametric curve (g(t), f(t))
  f_sym = t_sym**2 
  g_sym = (t_sym-1.2)**3 

  dg_sym = sp.diff(g_sym, t_sym)
  df_sym = sp.diff(f_sym, t_sym)

  g = sp.lambdify(t_sym, g_sym, "numpy")
  f = sp.lambdify(t_sym, f_sym, "numpy")
  dg = sp.lambdify(t_sym, dg_sym, "numpy")
  df = sp.lambdify(t_sym, df_sym, "numpy")

  a, b = 0.5, 2.0
  ga, fa = float(g(a)), float(f(a))
  gb, fb = float(g(b)), float(f(b))

  # Chord vector (dx, dy) and slope
  dx_chord = gb - ga
  dy_chord = fb - fa
  slope_chord = dy_chord / dx_chord

  # Solve f'(c)/g'(c) == (f(b)-f(a))/(g(b)-g(a)) inside (a, b)
  eq = sp.Eq(df_sym * dx_chord, dg_sym * dy_chord)
  c_vals = [
      float(r.evalf())
      for r in sp.solve(eq, t_sym)
      if r.is_real and a < float(r.evalf()) < b
  ]

  # Parametric curve points
  ts = np.linspace(a, b, 400)
  gs = g(ts)
  fs = f(ts)

  # Frame schedule that pauses at each valid c in (a, b)
  base_ts = np.linspace(a + 0.02, b - 0.02, 140)
  step = base_ts[1] - base_ts[0]
  schedule = []
  hit = [False] * len(c_vals)
  for t in base_ts:
    schedule.append(float(t))
    for i, c in enumerate(c_vals):
      if not hit[i] and abs(t - c) <= step:
        schedule.extend([float(c)] * 25)
        hit[i] = True

  fig, ax = plt.subplots(figsize=(8.5, 5.0))
  ax.plot(gs, fs, color="navy", lw=2.2, label=r"Parametric curve $(g(t), f(t))$")

  # Chord AB
  ax.plot(
      [ga, gb],
      [fa, fb],
      "--",
      color="slategray",
      lw=1.8,
      label=f"Chord AB (slope = {slope_chord:+.3f})",
  )
  ax.scatter([ga, gb], [fa, fb], color="slategray", s=60, zorder=5)
  ax.annotate("A", (ga, fa), textcoords="offset points", xytext=(-12, -10))
  ax.annotate("B", (gb, fb), textcoords="offset points", xytext=(8, 6))

  # Highlight exact CMVT point(s)
  for c in c_vals:
    ax.scatter(
        [float(g(c))],
        [float(f(c))],
        color="gold",
        edgecolor="black",
        s=75,
        zorder=7,
    )
    ax.annotate(
        f"c ≈ {c:.2f}",
        (float(g(c)), float(f(c))),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontweight="bold",
    )

  (tangent_line,) = ax.plot(
      [], [], color="crimson", lw=2.4, label="Tangent vector direction"
  )
  (point_dot,) = ax.plot([], [], "o", color="crimson", zorder=8)

  pad_x = 0.12 * (np.max(gs) - np.min(gs))
  pad_y = 0.15 * (np.max(fs) - np.min(fs))
  ax.set_xlim(np.min(gs) - pad_x, np.max(gs) + pad_x)
  ax.set_ylim(np.min(fs) - pad_y, np.max(fs) + pad_y)
  ax.set_xlabel(r"$g(t) = t^2 + 1$")
  ax.set_ylabel(r"$f(t) = t^3 - t$")
  ax.legend(loc="upper left")
  ax.grid(True, alpha=0.3)

  def update(frame: int):
    t0 = schedule[frame]
    x0, y0 = float(g(t0)), float(f(t0))
    gx, fy = float(dg(t0)), float(df(t0))

    # Draw a symmetric tangent segment through (x0, y0)
    norm = np.hypot(gx, fy)
    scale = 0.85
    ux, uy = (gx / norm, fy / norm) if norm > 0 else (1.0, 0.0)
    tangent_line.set_data(
        [x0 - scale * ux, x0 + scale * ux],
        [y0 - scale * uy, y0 + scale * uy],
    )
    point_dot.set_data([x0], [y0])

    # Parallel check via cross product (avoids division-by-zero if g'(t0) == 0)
    cross = abs(dy_chord * gx - dx_chord * fy)
    chord_norm = np.hypot(dx_chord, dy_chord)
    sin_angle = cross / (chord_norm * norm) if (chord_norm * norm) > 0 else 1.0
    is_parallel = sin_angle < 0.03

    ratio_str = f"{fy / gx:+.3f}" if abs(gx) > 1e-9 else "undef"
    ax.set_title(
        f"t = {t0:.2f} | f'(t)/g'(t) = {ratio_str} | chord = {slope_chord:+.3f}"
        + ("  <-- PARALLEL" if is_parallel else ""),
        color="crimson" if is_parallel else "black",
        fontweight="bold" if is_parallel else "normal",
    )
    return tangent_line, point_dot

  anim = FuncAnimation(fig, update, frames=len(schedule), interval=50, blit=False)
  plt.tight_layout()
  if save_path:
    anim.save(save_path, writer="pillow", fps=24)
  else:
    plt.show()


if __name__ == "__main__":
  animate_cauchy_mvt()