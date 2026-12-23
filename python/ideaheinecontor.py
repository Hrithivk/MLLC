import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# 1. Fetch 1-Year Daily Data for Vodafone Idea (IDEA.NS)
try:
  df = yf.download("IDEA.NS", period="6mo", interval="1d", progress=False)
  prices = df["Close"].dropna().values.flatten()
  dates = df.index
except Exception:
  # Fallback trajectory reflecting NSE: IDEA's 1-year range (₹8.13 - ₹15.79, close ₹11.05)
  dates = pd.date_range(end="2026-12-18", periods=len(prices), freq="B")


# 2. Heine-Cantor Adaptive ε-Box Discretization
def fit_epsilon_boxes(prices, eps=0.65):
  """
    Partitions a discrete price series into minimal boxes of vertical height `eps`.
    Each box spans from t_start until max(price) - min(price) > eps.
    """
  boxes = []
  n = len(prices)
  i = 0

  while i < n - 1:
    j = i + 1
    current_min = prices[i]
    current_max = prices[i]

    while j < n:
      next_min = min(current_min, prices[j])
      next_max = max(current_max, prices[j])
      if (next_max - next_min) > eps:
        break
      current_min, current_max = next_min, next_max
      j += 1

    # Center the ε-box vertically around the local price range
    mid_y = 0.5 * (current_min + current_max)
    y_bottom = mid_y - eps / 2.0
    width = max(j - i, 1)
    boxes.append({
        "start_idx": i,
        "end_idx": min(j, n - 1),
        "width_days": width,
        "y_bottom": y_bottom,
        "height": eps,
        "mean_price": np.mean(prices[i : min(j + 1, n)]),
    })
    i = j

  return boxes


EPSILON = 0.20  # ₹0.70 vertical tolerance per box
boxes = fit_epsilon_boxes(prices, eps=EPSILON)

# Classify boxes by slope intensity (narrow width = steep slope / high volatility)
widths = np.array([b["width_days"] for b in boxes])
steep_threshold = np.percentile(widths, 35)

# 3. Visualization
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
)

x_idx = np.arange(len(prices))
ax1.plot(
    x_idx,
    prices,
    color="#111827",
    lw=1.8,
    label="NSE: IDEA Close Price (INR)",
    zorder=3,
)

for b in boxes:
  is_steep = b["width_days"] <= steep_threshold
  color = "#ef4444" if is_steep else "#10b981"  # Red = Steep Slope, Green = Flat
  rect = patches.Rectangle(
      (b["start_idx"], b["y_bottom"]),
      b["width_days"],
      b["height"],
      linewidth=1.0,
      edgecolor=color,
      facecolor=color,
      alpha=0.25,
      zorder=2,
  )
  ax1.add_patch(rect)
  # Piecewise-constant step approximation (ML prediction inside each box)
  ax1.hlines(
      b["mean_price"],
      b["start_idx"],
      b["end_idx"],
      colors="#2563eb",
      linestyles="-",
      lw=1.5,
      zorder=4,
  )

ax1.set_title(
    f"NSE: IDEA — Adaptive ε-Box Slope Partitioning (ε = ₹{EPSILON:.2f},"
    f" {len(boxes)} Boxes)",
    fontsize=12,
    fontweight="bold",
)
ax1.set_ylabel("Price (₹ INR)")
ax1.grid(True, linestyle="--", alpha=0.4)

# Custom Legend
legend_handles = [
    plt.Line2D([0], [0], color="#111827", lw=1.8, label="Actual Price Path"),
    plt.Line2D(
        [0], [0], color="#2563eb", lw=1.8, label="Piecewise Step Approximation"
    ),
    patches.Patch(
        facecolor="#ef4444",
        edgecolor="#ef4444",
        alpha=0.3,
        label=f"Steep Slope / High Vol (≤ {int(steep_threshold)}d)",
    ),
    patches.Patch(
        facecolor="#10b981",
        edgecolor="#10b981",
        alpha=0.3,
        label="Flat Slope / Consolidation",
    ),
]
ax1.legend(handles=legend_handles, loc="upper left")

# Bottom Panel: Local δ (Box Width in Trading Days)
bar_colors = [
    "#ef4444" if b["width_days"] <= steep_threshold else "#10b981" for b in boxes
]
ax2.bar(
    [b["start_idx"] for b in boxes],
    [b["width_days"] for b in boxes],
    width=[b["width_days"] for b in boxes],
    align="edge",
    color=bar_colors,
    alpha=0.7,
    edgecolor="black",
    linewidth=0.5,
)
ax2.set_ylabel("Local δ (Days)")
ax2.set_xlabel("Trading Days (1-Year Window)")
ax2.set_title(
    "Local Step Size δ(t): Narrower Bars Indicate Volatility Spikes",
    fontsize=10,
)
ax2.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()



# ==============================================================================
# 4. NEXT ε-BOX PREDICTOR (Adaptive Volatility + Monte Carlo Simulation)
# ==============================================================================
def predict_next_box(prices, boxes, eps=0.70, n_sims=2000, max_horizon=40, seed=42):
    np.random.seed(seed)
    current_price = prices[-1]

    # A. Analyze the currently active (incomplete) box
    last_completed_end = boxes[-1]['end_idx']
    active_slice = prices[last_completed_end:] if last_completed_end < len(prices) else prices[-1:]
    active_min = np.min(active_slice)
    active_max = np.max(active_slice)

    # Exact thresholds that will close the current active box
    upper_trigger = active_min + eps
    lower_trigger = active_max - eps

    # B. Estimate Adaptive Drift & Volatility (EWMA over recent 20 days)
    log_returns = np.diff(np.log(prices))
    weights = np.exp(np.linspace(-1.5, 0, min(20, len(log_returns))))
    weights /= weights.sum()
    recent_returns = log_returns[-len(weights):]

    ewma_vol = np.sqrt(np.sum(weights * (recent_returns - np.mean(recent_returns))**2))
    # Dampened momentum drift from the last 3 completed boxes
    recent_box_slopes = [
        (prices[b['end_idx']] - prices[b['start_idx']]) / max(b['width_days'], 1)
        for b in boxes[-3:]
    ]
    drift_per_day = 0.25 * (np.mean(recent_box_slopes) / current_price)

    # C. Monte Carlo Simulation for the Next Box Breakout
    hit_days = []
    breakout_directions = []  # +1 for Upper Breakout, -1 for Lower Breakout
    simulated_paths = []

    for s in range(n_sims):
        path = [current_price]
        sim_min, sim_max = active_min, active_max
        direction = 0
        days_taken = max_horizon

        for day in range(1, max_horizon + 1):
            shock = np.random.normal(drift_per_day, ewma_vol)
            next_p = path[-1] * np.exp(shock)
            path.append(next_p)

            sim_min = min(sim_min, next_p)
            sim_max = max(sim_max, next_p)

            if (sim_max - sim_min) > eps:
                days_taken = day
                direction = 1 if next_p >= upper_trigger else -1
                break

        hit_days.append(days_taken)
        breakout_directions.append(direction)
        if s < 60:  # Store 60 sample paths for plotting
            simulated_paths.append(path)

    hit_days = np.array(hit_days)
    breakout_directions = np.array(breakout_directions)

    prob_up = np.mean(breakout_directions == 1) * 100
    prob_down = np.mean(breakout_directions == -1) * 100
    median_days = int(np.median(hit_days))
    iqr_low, iqr_high = int(np.percentile(hit_days, 25)), int(np.percentile(hit_days, 75))

    print("\n" + "="*62)
    print(f"NEXT ε-BOX FORECAST FOR NSE: IDEA (Current Close: ₹{current_price:.2f})")
    print("="*62)
    print(f"Active Box Range So Far : ₹{active_min:.2f} – ₹{active_max:.2f} (Span: ₹{active_max - active_min:.2f} / ₹{eps:.2f})")
    print(f"Upside Breakout Level   : ₹{upper_trigger:.2f}  ({prob_up:.1f}% probability)")
    print(f"Downside Breakout Level : ₹{lower_trigger:.2f}  ({prob_down:.1f}% probability)")
    print(f"Expected Box Width (δ)  : {median_days} trading days (Typical range: {iqr_low}–{iqr_high} days)")
    print(f"Adaptive Daily Vol (σ)  : {ewma_vol*100:.2f}% per day")
    print("="*62)

    return {
        'upper_trigger': upper_trigger,
        'lower_trigger': lower_trigger,
        'median_days': median_days,
        'prob_up': prob_up,
        'prob_down': prob_down,
        'simulated_paths': simulated_paths
    }

# Run the predictor on your existing data
forecast = predict_next_box(prices, boxes, eps=EPSILON)

# 5. Plot the Projected Next Box Alongside Your Historical Chart
fig_pred, ax = plt.subplots(figsize=(11, 5))

# Show last 35 trading days for zoom clarity
lookback = min(35, len(prices))
hist_x = np.arange(-lookback + 1, 1)
ax.plot(hist_x, prices[-lookback:], color='#111827', lw=2.2, label='Historical Close (Last 35d)')

# Plot Monte Carlo paths forward from Day 0
for path in forecast['simulated_paths']:
    ax.plot(np.arange(len(path)), path, color='#6366f1', alpha=0.12, lw=1)

# Draw the Predicted Next ε-Box
pred_rect = patches.Rectangle(
    (0, forecast['lower_trigger']),
    forecast['median_days'],
    forecast['upper_trigger'] - forecast['lower_trigger'],
    linewidth=1.8, edgecolor='#f59e0b', facecolor='#fef3c7',
    linestyle='--', alpha=0.45, label=f"Projected Next Box (δ ≈ {forecast['median_days']}d)"
)
ax.add_patch(pred_rect)

ax.axhline(forecast['upper_trigger'], color='#10b981', linestyle=':', lw=1.5,
           label=f"Upper Trigger: ₹{forecast['upper_trigger']:.2f} ({forecast['prob_up']:.0f}%)")
ax.axhline(forecast['lower_trigger'], color='#ef4444', linestyle=':', lw=1.5,
           label=f"Lower Trigger: ₹{forecast['lower_trigger']:.2f} ({forecast['prob_down']:.0f}%)")

ax.axvline(0, color='black', linestyle='-', alpha=0.3)
ax.set_title("NSE: IDEA — Forward ε-Box Projection & Volatility Cone", fontsize=12, fontweight='bold')
ax.set_xlabel("Trading Days Relative to Today (0 = Latest Close)")
ax.set_ylabel("Price (₹ INR)")
ax.grid(True, linestyle='--', alpha=0.4)
ax.legend(loc='upper left')
plt.tight_layout()
plt.show()

