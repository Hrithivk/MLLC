import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def f(x):
  return 1.0 / x


def build_epsilon_chain(a, b, eps):
  """Greedily covers [a, b] with boxes of height `eps` where 1/x stays inside."""
  boxes = []
  x_left = a
  # For decreasing 1/x, the curve enters at (x_left, f(x_left))
  # and exits the bottom of a box of height `eps` at y_bottom = f(x_left) - eps.
  while x_left < b - 1e-9:
    y_top = f(x_left)
    y_bottom = max(y_top - eps, f(b) - 0.1 * eps)
    # Solve 1 / x_right = y_top - eps
    target_y = y_top - eps
    x_right = min(1.0 / target_y, b) if target_y > 0 else b
    boxes.append((x_left, x_right, y_bottom, y_top))
    x_left = x_right
  return boxes


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=120)

# --- Panel 1: Compact Domain [0.25, 1.0] (Heine-Cantor Holds) ---
eps_compact = 0.6
x1 = np.linspace(0.25, 1.0, 400)
ax1.plot(x1, f(x1), color="#1f77b4", lw=2.5, label=r"$f(x) = 1/x$ on $[0.25, 1]$")

boxes1 = build_epsilon_chain(0.25, 1.0, eps_compact)
widths1 = []

for i, (xl, xr, yb, yt) in enumerate(boxes1):
  w = xr - xl
  widths1.append(w)
  rect = patches.Rectangle(
      (xl, yb),
      w,
      yt - yb,
      linewidth=1.2,
      edgecolor="#2ca02c",
      facecolor="#2ca02c",
      alpha=0.22,
  )
  ax1.add_patch(rect)

min_delta = min(widths1)
ax1.set_title(
    f"Compact $[0.25, 1]$: Finite Cover ({len(boxes1)} boxes)\n"
    f"Positive Floor: $\\min(\\Delta x) = {min_delta:.3f} > 0$",
    fontsize=11,
    fontweight="bold",
)
ax1.set_xlabel("x (Closed & Bounded)")
ax1.set_ylabel("f(x)")
ax1.set_xlim(0.15, 1.1)
ax1.set_ylim(0.5, 4.5)
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(loc="upper right")

# --- Panel 2: Open Domain (0, 1] (Heine-Cantor Fails) ---
eps_open = 1.0
x2 = np.linspace(0.06, 1.0, 500)
ax2.plot(x2, f(x2), color="#d62728", lw=2.5, label=r"$f(x) = 1/x$ on $(0, 1]$")

# Show boxes stepping backwards from x = 1 toward x = 0 with fixed height eps = 1
x_right = 1.0
widths2 = []
for _ in range(8):
  y_bottom = f(x_right)
  y_top = y_bottom + eps_open
  x_left = 1.0 / y_top
  w = x_right - x_left
  widths2.append(w)

  rect = patches.Rectangle(
      (x_left, y_bottom),
      w,
      eps_open,
      linewidth=1.2,
      edgecolor="#ff7f0e",
      facecolor="#ff7f0e",
      alpha=0.22,
  )
  ax2.add_patch(rect)
  x_right = x_left

ax2.axvline(0, color="black", linestyle=":", lw=1.2, label="Asymptote at $x = 0$")
ax2.set_title(
    "Non-Compact $(0, 1]$: Infinite Boxes Needed\n"
    f"Collapsing Widths: $\\Delta x \\to 0$ (last shown: {widths2[-1]:.4f})",
    fontsize=11,
    fontweight="bold",
)
ax2.set_xlabel("x (Not Closed at 0)")
ax2.set_ylabel("f(x)")
ax2.set_xlim(-0.05, 1.1)
ax2.set_ylim(0, 10.5)
ax2.grid(True, linestyle="--", alpha=0.4)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.show()
