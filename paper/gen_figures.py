"""
Generate figures for the Programmable Memory paper.
1. Architecture diagram (Old→New→Old relay)
2. Concept activation heatmap
3. Cross-model comparison bar chart
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = "/home/helgard/projects/spring-embed/zeropad/paper/"

# ════════════════════════════════════════
# Figure 1: Architecture diagram
# ════════════════════════════════════════
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.5)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('Old→New→Old Relay Architecture', fontsize=14, fontweight='bold', pad=10)

# Layers as boxes
layers = [
    (0.5, 'L0\nEmbed', '#e8e8e8'),
    (2.0, f'L17\nEntity\nRelay', '#ff9999'),
    (4.0, f'L19\nConcept\nPropag.', '#ffcc99'),
    (6.0, f'L21-22\nOutput\nRelay', '#99ccff'),
    (8.0, f'L23\nBypass\nFFN', '#99ff99'),
    (9.5, 'Output', '#e8e8e8'),
]

for x, label, color in layers:
    rect = mpatches.FancyBboxPatch((x-0.4, 1.5), 0.8, 2.5, 
        boxstyle="round,pad=0.1", facecolor=color, edgecolor='black', linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, 2.75, label, ha='center', va='center', fontsize=8, fontweight='bold')

# Arrows
arrow_style = dict(arrowstyle='->', color='black', lw=2)
for x1, x2 in [(0.9, 1.6), (2.4, 3.6), (4.4, 5.6), (6.4, 7.6), (8.4, 9.1)]:
    ax.annotate('', xy=(x2, 2.75), xytext=(x1, 2.75), arrowprops=arrow_style)

# Signal flow labels
ax.text(1.25, 3.3, 'old dims\n(residual)', fontsize=6, ha='center', color='#666')
ax.text(3.0, 3.8, 'Fisher LDA\nold→new', fontsize=7, ha='center', color='red', fontweight='bold')
ax.text(5.0, 3.8, 'new dims\n(concept)', fontsize=7, ha='center', color='orange', fontweight='bold')
ax.text(7.0, 3.8, 'new→old\n(output dir)', fontsize=7, ha='center', color='blue', fontweight='bold')
ax.text(8.0, 0.8, 'IF key→THEN\ntarget token', fontsize=6, ha='center', color='green')

# Example chain at bottom
ax.text(5.0, 0.4, 'Example: "A cat has" → cat detected (L17) → mammal concept (new dims) → fur output (L21)',
        fontsize=8, ha='center', style='italic', color='#333')

# Dimension bars
# Old dims bar
for x in [0.5, 2.0, 6.0, 8.0]:
    ax.add_patch(mpatches.Rectangle((x-0.35, 4.2), 0.7, 0.15, facecolor='#4444ff', alpha=0.3))
    ax.text(x, 4.5, 'old', fontsize=5, ha='center', color='#4444ff')

# New dims bar (only at relay layers)
for x in [2.0, 4.0, 6.0]:
    ax.add_patch(mpatches.Rectangle((x-0.35, 4.4), 0.7, 0.15, facecolor='#ff4444', alpha=0.3))
    ax.text(x, 4.7, 'new', fontsize=5, ha='center', color='#ff4444')

plt.tight_layout()
plt.savefig(OUT + 'fig1_architecture.pdf', bbox_inches='tight', dpi=150)
plt.savefig(OUT + 'fig1_architecture.png', bbox_inches='tight', dpi=150)
print("Fig 1: architecture saved")

# ════════════════════════════════════════
# Figure 2: Concept activation heatmap
# ════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

# Data from v26 diagnostic
entities = ['cat', 'dog', 'zorb', 'parrot', 'glimb', 'fish', 'threx', 'table']
concepts = ['mammal', 'bird', 'cold_bl']

# Medium data (v27)
data_medium = np.array([
    [77.1, 8.4, 4.8],   # cat
    [78.1, 4.5, 2.2],   # dog
    [80.6, 10.2, 5.0],  # zorb
    [6.5, 65.5, 5.3],   # parrot
    [17.5, 75.3, 6.0],  # glimb
    [2.7, 5.3, 77.4],   # fish
    [31.5, 13.0, 77.8], # threx
    [1.6, 3.5, 1.0],    # table
])

im = ax.imshow(data_medium, cmap='YlOrRd', aspect='auto', vmin=0, vmax=85)
ax.set_xticks(range(3)); ax.set_xticklabels(concepts, fontsize=11)
ax.set_yticks(range(8)); ax.set_yticklabels(entities, fontsize=11)
ax.set_xlabel('Concept activation (new dims)', fontsize=12)
ax.set_title('Concept Activation After Entity Relay (GPT-2 Medium)', fontsize=13, fontweight='bold')

# Add value annotations
for i in range(8):
    for j in range(3):
        val = data_medium[i, j]
        color = 'white' if val > 40 else 'black'
        ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=10, color=color, fontweight='bold')

# Mark novel entities
for i in [2, 4, 6]:  # zorb, glimb, threx
    ax.get_yticklabels()[i].set_color('red')
    ax.get_yticklabels()[i].set_fontweight('bold')

plt.colorbar(im, label='Activation norm')
plt.tight_layout()
plt.savefig(OUT + 'fig2_concept_heatmap.pdf', bbox_inches='tight', dpi=150)
plt.savefig(OUT + 'fig2_concept_heatmap.png', bbox_inches='tight', dpi=150)
print("Fig 2: heatmap saved")

# ════════════════════════════════════════
# Figure 3: Cross-model comparison
# ════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

models = ['GPT-2\nMedium\n(345M)', 'GPT-2\nLarge\n(774M)', 'Pythia\n410M']
colors = ['#4a90d9', '#e74c3c', '#2ecc71']

# Two-hop accuracy
ax = axes[0]
vals = [100, 100, 100]
bars = ax.bar(models, vals, color=colors, edgecolor='black', linewidth=1)
ax.set_ylim(0, 110); ax.set_ylabel('Accuracy (%)', fontsize=11)
ax.set_title('Two-Hop Reasoning', fontsize=12, fontweight='bold')
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 2, f'{v}%', ha='center', fontsize=11, fontweight='bold')

# Isolation
ax = axes[1]
vals = [100, 100, 100]
bars = ax.bar(models, vals, color=colors, edgecolor='black', linewidth=1)
ax.set_ylim(0, 110); ax.set_ylabel('Accuracy (%)', fontsize=11)
ax.set_title('Cross-Domain Isolation', fontsize=12, fontweight='bold')
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 2, f'{v}%', ha='center', fontsize=11, fontweight='bold')

# Fisher LDA margins
ax = axes[2]
vals = [3.82, 11.81, 22.94]
bars = ax.bar(models, vals, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Margin', fontsize=11)
ax.set_title('Fisher LDA Margin\n(higher = more selective)', fontsize=12, fontweight='bold')
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, f'{v:.1f}', ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(OUT + 'fig3_cross_model.pdf', bbox_inches='tight', dpi=150)
plt.savefig(OUT + 'fig3_cross_model.png', bbox_inches='tight', dpi=150)
print("Fig 3: cross-model saved")

# ════════════════════════════════════════
# Figure 4: Signal propagation (new dims die)
# ════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4))

layers_x = list(range(24))
# Without relay: new dims energy is 0 everywhere
no_relay = [0.0] * 24
# With relay: spike at L17, propagate to L21
with_relay = [0.0]*17 + [265.3, 265.3, 265.3, 265.3, 265.3, 265.3, 265.3]

ax.plot(layers_x, no_relay, 'r--', linewidth=2, label='Without relay (embedding tags)', marker='o', markersize=4)
ax.plot(layers_x, with_relay, 'b-', linewidth=2, label='With Old→New relay (L17)', marker='s', markersize=4)
ax.axvspan(16.5, 17.5, alpha=0.2, color='red', label='Entity relay')
ax.axvspan(20.5, 22.5, alpha=0.2, color='blue', label='Output relay')
ax.axvspan(22.5, 23.5, alpha=0.2, color='green', label='Bypass FFN')

ax.set_xlabel('Layer', fontsize=12)
ax.set_ylabel('New-dims energy (L2 norm)', fontsize=12)
ax.set_title('Key Discovery: New Dimensions Die in LayerNorm', fontsize=13, fontweight='bold')
ax.legend(fontsize=9, loc='upper left')
ax.set_xlim(-0.5, 23.5)
ax.set_ylim(-10, 300)

# Annotation
ax.annotate('LayerNorm kills\nembedding tags\n(Pre_new = 0.00)', xy=(10, 0), xytext=(5, 150),
            fontsize=9, ha='center', arrowprops=dict(arrowstyle='->', color='red'),
            color='red', fontweight='bold')
ax.annotate('Fresh relay write\n= 265 energy!', xy=(17, 265), xytext=(12, 250),
            fontsize=9, ha='center', arrowprops=dict(arrowstyle='->', color='blue'),
            color='blue', fontweight='bold')

plt.tight_layout()
plt.savefig(OUT + 'fig4_signal_propagation.pdf', bbox_inches='tight', dpi=150)
plt.savefig(OUT + 'fig4_signal_propagation.png', bbox_inches='tight', dpi=150)
print("Fig 4: signal propagation saved")

print("\nAll figures generated!")
