import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

steps = [0, 100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 1900]
train_loss = [5.104, 3.448, 3.293, 3.232, 3.155, 3.132, 3.076, 3.020, 2.987, 3.009, 2.964, 3.036]
val_loss = [5.094, 3.487, 3.385, 3.340, 3.309, 3.302, 3.318, 3.270, 3.312, 3.331, 3.323, 3.282]
lrs = [0.0, 2.50e-5, 4.98e-5, 4.84e-5, 4.45e-5, 3.86e-5, 3.13e-5, 2.35e-5, 1.62e-5, 1.02e-5, 6.35e-6, 5.34e-6]

# Find best val point
best_idx = np.argmin(val_loss)
best_step, best_val = steps[best_idx], val_loss[best_idx]

# --- Figure setup ---
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 450,
    'savefig.bbox': 'tight',
})

fig, ax1 = plt.subplots(figsize=(8, 4.8))

# Color palette
blue = '#2E86AB'
orange = '#F18F01'
green = '#59A14F'
red = '#E63946'
grey = '#888888'

# --- Main axis: Loss ---
ax1.plot(steps, train_loss, color=blue, linewidth=1.6, marker='o', markersize=4, label='Train Loss')
ax1.plot(steps, val_loss, color=orange, linewidth=1.6, marker='s', markersize=4, label='Val Loss')
ax1.set_xlabel('Step')
ax1.set_ylabel('Loss')
ax1.set_ylim(2.8, 5.3)
ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
ax1.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))

# Best val annotation
ax1.annotate(f'Best: {best_val:.2f}',
             xy=(best_step, best_val), xytext=(best_step + 120, best_val + 0.15),
             arrowprops=dict(arrowstyle='->', color=red, lw=1.2),
             fontsize=10, color=red, fontweight='bold')

# Warmup boundary
ax1.axvline(x=200, color=grey, linestyle='--', linewidth=0.9, alpha=0.7)
ax1.text(205, 5.1, 'Warmup\nend', fontsize=9, color=grey)

# Overfitting region
ax1.axvspan(900, 1900, alpha=0.07, color=red)
ax1.text(1000, 2.85, 'Overfitting', fontsize=9, color=red, style='italic')

# --- Secondary axis: Learning Rate ---
ax2 = ax1.twinx()
ax2.plot(steps, [lr * 1e6 for lr in lrs], color=green, linewidth=1.2, linestyle='--', marker='D', markersize=3.5, label='LR')
ax2.set_ylabel(r'Learning Rate ($\times 10^{-6}$)')
ax2.set_ylim(-2, 55)
ax2.yaxis.set_major_locator(ticker.MultipleLocator(10))

# --- Combine legends ---
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', framealpha=0.9)

# --- Title ---
ax1.set_title('GPT-2 (124M) Fine-tuning on WikiText-2')

plt.tight_layout()
import os
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/training_curve.png')
plt.savefig('figures/training_curve.svg')
plt.savefig('figures/training_curve.pdf')
print('Saved to figures/training_curve.{png,svg,pdf}')
