import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve

# Load all results
y_test = np.load('y_test.npy')

y_pred_classical = np.load('y_pred_classical.npy')
y_pred_angle = np.load('y_pred_angle.npy')
y_pred_amplitude = np.load('y_pred_amplitude.npy')
y_pred_iqp = np.load('y_pred_iqp.npy')

y_prob_classical = np.load('y_prob_classical.npy')
y_prob_angle = np.load('y_prob_angle.npy')
y_prob_amplitude = np.load('y_prob_amplitude.npy')
y_prob_iqp = np.load('y_prob_iqp.npy')

results_classical = np.load('results_classical.npy', allow_pickle=True).item()
results_angle = np.load('results_angle.npy', allow_pickle=True).item()
results_amplitude = np.load('results_amplitude.npy', allow_pickle=True).item()
results_iqp = np.load('results_iqp.npy', allow_pickle=True).item()

models = ['Classical SVM', 'QSVM Angle', 'QSVM Amplitude', 'QSVM IQP']
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
all_results = [results_classical, results_angle, results_amplitude, results_iqp]

# Blue shades for 4 models
blue_shades = ['#003f88', '#0077b6', '#48cae4', '#90e0ef']

# Blue shades for 5 metrics
metric_blues = ['#03045e', '#023e8a', '#0077b6', '#00b4d8', '#90e0ef']

# ============ GRAPH 1: Accuracy Comparison ============
accuracies = [r['accuracy'] for r in all_results]

fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.bar(models, accuracies, color=blue_shades, 
              edgecolor='white', width=0.5, linewidth=1.5)
ax.set_ylim(0, 1.15)
ax.set_ylabel('Accuracy Score', fontsize=14, fontweight='bold')
ax.set_title('Model Accuracy Comparison', fontsize=16, 
             fontweight='bold', pad=20)
ax.set_facecolor('#f0f8ff')
fig.patch.set_facecolor('#ffffff')
ax.tick_params(axis='x', labelsize=12)
ax.tick_params(axis='y', labelsize=11)
ax.yaxis.grid(True, linestyle='--', alpha=0.7, color='#d0e8f0')
ax.set_axisbelow(True)
for bar, acc in zip(bars, accuracies):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{acc:.4f}', ha='center', va='bottom', 
            fontsize=12, fontweight='bold', color='#003f88')
plt.tight_layout()
plt.savefig('graph1_accuracy_comparison.png', dpi=300, 
            bbox_inches='tight', facecolor='white')
plt.show()
print("Graph 1 saved!")

# ============ GRAPH 2: All Metrics Comparison ============
x = np.arange(len(models))
width = 0.15
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']

fig, ax = plt.subplots(figsize=(14, 8))
for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, metric_blues)):
    values = [r[metric] for r in all_results]
    bars = ax.bar(x + i * width, values, width, label=label, 
                  color=color, edgecolor='white', linewidth=1.2)

ax.set_ylim(0, 1.18)
ax.set_ylabel('Score', fontsize=14, fontweight='bold')
ax.set_title('All Metrics Comparison Across Models', fontsize=16, 
             fontweight='bold', pad=20)
ax.set_xticks(x + width * 2)
ax.set_xticklabels(models, fontsize=12)
ax.tick_params(axis='y', labelsize=11)
ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
ax.set_facecolor('#f0f8ff')
fig.patch.set_facecolor('#ffffff')
ax.yaxis.grid(True, linestyle='--', alpha=0.7, color='#d0e8f0')
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig('graph2_all_metrics.png', dpi=300, 
            bbox_inches='tight', facecolor='white')
plt.show()
print("Graph 2 saved!")

# ============ GRAPH 3: Confusion Matrices ============
y_preds = [y_pred_classical, y_pred_angle, y_pred_amplitude, y_pred_iqp]

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
axes = axes.flatten()

cmap = sns.color_palette("Blues", as_cmap=True)

for i, (model, y_pred) in enumerate(zip(models, y_preds)):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=axes[i],
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'],
                linewidths=2, linecolor='white',
                annot_kws={'size': 14, 'weight': 'bold'})
    axes[i].set_title(f'{model}', fontsize=13, fontweight='bold', pad=12)
    axes[i].set_ylabel('Actual', fontsize=11, fontweight='bold')
    axes[i].set_xlabel('Predicted', fontsize=11, fontweight='bold')
    axes[i].tick_params(labelsize=10)

fig.suptitle('Confusion Matrices for All Models', fontsize=16, 
             fontweight='bold', y=1.02)
fig.patch.set_facecolor('#ffffff')
plt.tight_layout()
plt.savefig('graph3_confusion_matrices.png', dpi=300, 
            bbox_inches='tight', facecolor='white')
plt.show()
print("Graph 3 saved!")

# ============ GRAPH 4: ROC Curves ============
y_probs = [y_prob_classical, y_prob_angle, y_prob_amplitude, y_prob_iqp]
auc_values = [r['roc_auc'] for r in all_results]

fig, ax = plt.subplots(figsize=(10, 8))

for model, y_prob, color, auc in zip(models, y_probs, blue_shades, auc_values):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax.plot(fpr, tpr, color=color, lw=2.5, 
            label=f'{model} (AUC = {auc:.4f})')

ax.plot([0, 1], [0, 1], color='#adb5bd', lw=1.5, 
        linestyle='--', label='Random Classifier')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=13, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
ax.set_title('ROC Curves for All Models', fontsize=16, 
             fontweight='bold', pad=20)
ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
ax.set_facecolor('#f0f8ff')
fig.patch.set_facecolor('#ffffff')
ax.yaxis.grid(True, linestyle='--', alpha=0.7, color='#d0e8f0')
ax.xaxis.grid(True, linestyle='--', alpha=0.7, color='#d0e8f0')
ax.set_axisbelow(True)
ax.tick_params(labelsize=11)
plt.tight_layout()
plt.savefig('graph4_roc_curves.png', dpi=300, 
            bbox_inches='tight', facecolor='white')
plt.show()
print("Graph 4 saved!")

# ============ GRAPH 5: Precision-Recall Curves ============
fig, ax = plt.subplots(figsize=(10, 8))

for model, y_prob, color in zip(models, y_probs, blue_shades):
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ax.plot(recall, precision, color=color, lw=2.5, label=model)

ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
ax.set_title('Precision-Recall Curves for All Models', fontsize=16, 
             fontweight='bold', pad=20)
ax.legend(loc='lower left', fontsize=11, framealpha=0.9)
ax.set_facecolor('#f0f8ff')
fig.patch.set_facecolor('#ffffff')
ax.yaxis.grid(True, linestyle='--', alpha=0.7, color='#d0e8f0')
ax.xaxis.grid(True, linestyle='--', alpha=0.7, color='#d0e8f0')
ax.set_axisbelow(True)
ax.tick_params(labelsize=11)
plt.tight_layout()
plt.savefig('graph5_precision_recall.png', dpi=300, 
            bbox_inches='tight', facecolor='white')
plt.show()
print("Graph 5 saved!")

# ============ RESULTS SUMMARY TABLE ============
print("\n" + "="*70)
print(f"{'Model':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10}")
print("="*70)
for model, result in zip(models, all_results):
    print(f"{model:<20} {result['accuracy']:>10.4f} {result['precision']:>10.4f} {result['recall']:>10.4f} {result['f1']:>10.4f} {result['roc_auc']:>10.4f}")
print("="*70)

print("\nAll graphs generated and saved!")