import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
import numpy as np


def animate_mvt_rectangle(save_path: str | None = None) -> None:
  a, b = 0.0, 0.5
  xs = np.linspace(a, b, 400)

  # Continuous f(x)
  f = lambda x: np.sin(np.pi * x) + 0.4 * x
  fx = f(xs)

  width = b - a
  I_target = np.trapezoid(fx, xs)
  f_bar = I_target / width  # required f(c)

  # Candidate c values where f(c) == f_bar
  diffs = fx - f_bar
  root_cs = []
  for i in range(len(xs) - 1):
    if diffs[i] == 0 or diffs[i] * diffs[i + 1] < 0:
      root_cs.append(0.5 * (xs[i] + xs[i + 1]))

  # Frame schedule: pause at each matching c so the area match reads clearly
  base_cs = np.linspace(a + 0.01, b - 0.01, 140)
  schedule = []
  hit = [False] * len(root_cs)
  step = base_cs[1] - base_cs[0]
  for c in base_cs:
    schedule.append(float(c))
    for i, r in enumerate(root_cs):
      if not hit[i] and abs(c - r) <= step:
        schedule.extend([float(r)] * 25)
        hit[i] = True

  fig, (ax_area, ax_err) = plt.subplots(
      1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]}
  )

  # Left: curve, shaded target integral, and moving rectangle of area f(c)*(b - a)
  ax_area.plot(xs, fx, color="navy", lw=2.2, label=r"$f(x)$")
  ax_area.fill_between(
      xs, 0, fx, color="navy", alpha=0.16, label=r"Target $\int_a^b f(x)\,dx$"
  )
  ax_area.axhline(0, color="black", lw=0.8)

  rect = Rectangle(
      (a, 0.0),
      width=width,
      height=0.0,
      facecolor="crimson",
      edgecolor="crimson",
      alpha=0.30,
      lw=1.5,
      label=r"Box $f(c)(b-a)$",
  )
  ax_area.add_patch(rect)

  (c_marker,) = ax_area.plot([], [], "o", color="crimson", zorder=6)
  c_vline = ax_area.axvline(a, color="crimson", ls=":", lw=1.2)

  for r in root_cs:
    ax_area.scatter(
        [r], [f(r)], color="gold", edgecolor="black", zorder=7, s=60
    )

  ax_area.set_xlim(a, b)
  y_pad = 0.18 * max(np.max(np.abs(fx)), abs(f_bar))
  ax_area.set_ylim(min(0.0, np.min(fx)) - y_pad, max(np.max(fx), f_bar) + y_pad)
  ax_area.set_xlabel("x")
  ax_area.set_ylabel("y")
  ax_area.legend(loc="upper left")
  ax_area.grid(True, alpha=0.3)

  # Right: mismatch f(c)*(b - a) - I_target vs c
  c_grid = np.linspace(a, b, 300)
  err_grid = f(c_grid) * width - I_target
  ax_err.plot(c_grid, err_grid, color="slategray", lw=1.8, label=r"$A(c) - I$")
  ax_err.axhline(0, color="black", lw=1.2, ls="--")
  (err_dot,) = ax_err.plot([], [], "o", color="crimson", zorder=6)
  ax_err.set_xlim(a, b)
  ax_err.set_xlabel("c")
  ax_err.set_ylabel(r"$f(c)(b-a) - \int_a^b f$")
  ax_err.set_title("Area Mismatch")
  ax_err.grid(True, alpha=0.3)

  def update(frame: int):
    c = schedule[frame]
    fc = float(f(c))
    area_c = fc * width
    err = area_c - I_target

    rect.set_height(fc)
    c_marker.set_data([c], [fc])
    c_vline.set_xdata([c, c])
    err_dot.set_data([c], [err])

    matched = abs(err) < 0.04 * max(1.0, abs(I_target))
    ax_area.set_title(
        f"c = {c:.2f} | f(c)(b-a) = {area_c:.3f} | Target = {I_target:.3f}"
        + ("  <-- AREA MATCH" if matched else ""),
        color="crimson" if matched else "black",
        fontweight="bold" if matched else "normal",
    )
    return rect, c_marker, c_vline, err_dot

  anim = FuncAnimation(fig, update, frames=len(schedule), interval=50, blit=False)
  plt.tight_layout()
  if save_path:
    anim.save(save_path, writer="pillow", fps=24)
  else:
    plt.show()


if __name__ == "__main__":
  animate_mvt_rectangle()