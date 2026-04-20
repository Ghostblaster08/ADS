"""
Experiment 5 — Deep SMOTE Analysis (t-SNE Edition)
====================================================
Visualizations:
  Fig 1  : Original class distribution (bar + t-SNE of training data)
  Fig 2  : Per-technique — Original vs Synthetic in t-SNE space (3 panels)
  Fig 3  : Per-technique — Synthetic count breakdown per class
  Fig 4  : Per-technique — KDE feature distribution (orig vs synthetic)
  Fig 5  : Summary dashboard (accuracy/F1 bars + per-class F1 heatmap + overlap combo chart)
  Fig 6  : Confusion matrices (row-normalised)
  Fig 7  : Overlap analysis table (exact dups + proximity + KDE overlap)

Overlap analysis (all three modes):
  a) Exact duplicate check  — SMOTE interpolates, so expect 0%
  b) Feature-space proximity — mean k-NN distance of synthetic → original
  c) KDE feature overlap     — Bhattacharyya coefficient per feature (avg)
"""

import pandas as pd
import numpy as np
import time
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from imblearn.over_sampling import SMOTE, BorderlineSMOTE, SVMSMOTE

warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH    = "/mnt/user-data/uploads/HAR_fused_normalized__1_.csv"
TARGET_COL   = "activity_id"
DROP_COLS    = ["window_index"]
RANDOM_STATE = 42
TEST_SIZE    = 0.30
N_ESTIMATORS = 50
PCA_DIM      = 50      # PCA pre-reduction before t-SNE
TSNE_DIM     = 2
N_KNN        = 5       # for proximity overlap
N_KDE_FEATS  = 5       # top features for KDE Bhattacharyya
OUTPUT_DIR   = "/mnt/user-data/outputs/"

import os; os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_COLORS = plt.cm.tab10(np.linspace(0, 1, 10))
PALETTE = {i+1: CLASS_COLORS[i] for i in range(10)}

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)
X = df.drop(columns=[TARGET_COL]).values
y = df[TARGET_COL].values
feature_names = df.drop(columns=[TARGET_COL]).columns.tolist()
classes = np.unique(y)
n_classes = len(classes)
print(f"  {X.shape[0]} rows × {X.shape[1]} features | {n_classes} classes")

# ── Train/Test Split ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── PCA → t-SNE on original training data (shared embedding) ─────────────────
print("\nComputing PCA (896→50) for t-SNE pre-reduction...")
pca50 = PCA(n_components=PCA_DIM, random_state=RANDOM_STATE)
X_train_pca50 = pca50.fit_transform(X_train)

print(f"Running t-SNE (50→2) on {len(X_train)} training points...")
t0 = time.time()
tsne = TSNE(n_components=TSNE_DIM, perplexity=40, max_iter=1000,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=1)
X_train_tsne = tsne.fit_transform(X_train_pca50)
print(f"  t-SNE done in {time.time()-t0:.1f}s")

# ── Helpers ───────────────────────────────────────────────────────────────────
def exact_duplicates(orig, synth):
    orig_set = set(map(tuple, np.round(orig, 6)))
    return sum(1 for r in synth if tuple(np.round(r, 6)) in orig_set)

def proximity_overlap(orig, synth, k=N_KNN):
    if len(synth) == 0: return np.nan
    nn = NearestNeighbors(n_neighbors=min(k, len(orig)), algorithm='ball_tree', n_jobs=-1)
    nn.fit(orig)
    dists, _ = nn.kneighbors(synth)
    return dists.mean()

def bhattacharyya_coeff(a, b, n_points=200):
    """
    Average Bhattacharyya coefficient across features.
    BC=1 → identical distributions, BC=0 → no overlap.
    """
    coeffs = []
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    if hi == lo: return 1.0
    grid = np.linspace(lo, hi, n_points)
    try:
        p = gaussian_kde(a)(grid); p /= p.sum()
        q = gaussian_kde(b)(grid); q /= q.sum()
        coeffs.append(float(np.sum(np.sqrt(p * q))))
    except Exception:
        pass
    return np.mean(coeffs) if coeffs else np.nan

def mean_kde_overlap(orig, synth, top_k=N_KDE_FEATS):
    """Pick top-k high-variance features in orig and compute avg Bhattacharyya."""
    var = orig.var(axis=0)
    idx = np.argsort(var)[-top_k:][::-1]
    bcs = [bhattacharyya_coeff(orig[:, i], synth[:, i]) for i in idx]
    return float(np.nanmean(bcs)), idx

# ── Techniques ────────────────────────────────────────────────────────────────
techniques = {
    'Original'       : None,
    'SMOTE'          : SMOTE(random_state=RANDOM_STATE),
    'BorderlineSMOTE': BorderlineSMOTE(random_state=RANDOM_STATE),
    'SVMSMOTE'       : SVMSMOTE(random_state=RANDOM_STATE),
}

results       = {}
overlap_stats = {}
model = RandomForestClassifier(n_estimators=N_ESTIMATORS,
                                random_state=RANDOM_STATE, n_jobs=-1)

# ── Fig 1: Original distribution ──────────────────────────────────────────────
print("\n[Fig 1] Original distribution...")
counts = pd.Series(y_train).value_counts().sort_index()

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("Original Training Set — Class Distribution", fontsize=14, fontweight='bold')

bar_colors = [PALETTE[c] for c in counts.index]
axes[0].bar([str(c) for c in counts.index], counts.values,
            color=bar_colors, edgecolor='black', linewidth=0.5)
axes[0].set_title("Sample Count per Activity Class")
axes[0].set_xlabel("Activity ID"); axes[0].set_ylabel("Count")
for i, (cls, cnt) in enumerate(zip(counts.index, counts.values)):
    axes[0].text(i, cnt + 4, str(cnt), ha='center', va='bottom', fontsize=9)
axes[0].axhline(counts.mean(), color='red', linestyle='--', linewidth=1.2, label=f'Mean = {counts.mean():.0f}')
axes[0].legend(fontsize=9)

for cls in classes:
    mask = y_train == cls
    axes[1].scatter(X_train_tsne[mask, 0], X_train_tsne[mask, 1],
                    c=[PALETTE[cls]], label=f"Act {cls}", alpha=0.55, s=14, edgecolors='none')
axes[1].set_title("t-SNE Projection of Original Training Data")
axes[1].set_xlabel("t-SNE dim 1"); axes[1].set_ylabel("t-SNE dim 2")
axes[1].legend(loc='upper right', fontsize=7, ncol=2)

plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}fig1_original_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig1_original_distribution.png")

# ── Main Loop ─────────────────────────────────────────────────────────────────
print("\n" + "="*65)
for name, sampler in techniques.items():
    print(f"\n>>> {name}")
    t0 = time.time()

    if sampler is None:
        X_res, y_res  = X_train.copy(), y_train.copy()
        X_synth, y_synth = np.empty((0, X_train.shape[1])), np.array([])
    else:
        try:
            X_res, y_res = sampler.fit_resample(X_train, y_train)
            X_synth = X_res[len(X_train):]
            y_synth = y_res[len(X_train):]
        except Exception as e:
            print(f"  FAILED: {e}")
            results[name] = None
            continue

    elapsed = time.time() - t0

    # Classify
    model.fit(X_res, y_res)
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1_w   = f1_score(y_test, y_pred, average='weighted')
    f1_pc  = f1_score(y_test, y_pred, average=None, labels=classes)
    cm     = confusion_matrix(y_test, y_pred, labels=classes)

    results[name] = dict(accuracy=acc, f1_weighted=f1_w,
                         f1_per_class=dict(zip(classes, f1_pc)),
                         time_s=elapsed, n_synthetic=len(X_synth), cm=cm)
    print(f"  +{len(X_synth)} synthetic | Acc: {acc:.4f} | F1: {f1_w:.4f} | t={elapsed:.1f}s")

    # ── Overlap ───────────────────────────────────────────────────────────
    if len(X_synth) > 0:
        dup_n    = exact_duplicates(X_train, X_synth)
        dup_pct  = dup_n / len(X_synth) * 100
        prox     = proximity_overlap(X_train, X_synth)
        bc_mean, bc_feat_idx = mean_kde_overlap(X_train, X_synth)
    else:
        dup_n = dup_pct = 0
        prox  = bc_mean = np.nan
        bc_feat_idx = []

    overlap_stats[name] = dict(n_synthetic=len(X_synth),
                                exact_dups=dup_n, dup_pct=dup_pct,
                                mean_nn_dist=prox, kde_bc=bc_mean)
    if len(X_synth) > 0:
        print(f"  Overlap → Exact dups: {dup_n} ({dup_pct:.3f}%) | "
              f"Mean NN dist: {prox:.4f} | KDE BC: {bc_mean:.4f}")

    # ── Fig 2: t-SNE scatter — orig vs synthetic ──────────────────────────
    if len(X_synth) > 0:
        print(f"  Computing t-SNE for synthetic points ({len(X_synth)})...")
        X_synth_pca50 = pca50.transform(X_synth)
        # Embed synthetic in same t-SNE space by appending to training set
        # Use PCA-space coordinates projected via saved mapping
        X_combined_pca = np.vstack([X_train_pca50, X_synth_pca50])
        t_start = time.time()
        tsne2 = TSNE(n_components=2, perplexity=40, max_iter=800,
                     random_state=RANDOM_STATE, n_jobs=-1)
        X_combined_tsne = tsne2.fit_transform(X_combined_pca)
        print(f"    t-SNE done in {time.time()-t_start:.1f}s")
        X_orig_tsne2   = X_combined_tsne[:len(X_train)]
        X_synth_tsne2  = X_combined_tsne[len(X_train):]

        fig, axes = plt.subplots(1, 3, figsize=(19, 6))
        fig.suptitle(f"{name} — Original vs Synthetic (t-SNE)", fontsize=13, fontweight='bold')

        # Panel A: original only
        for cls in classes:
            m = y_train == cls
            axes[0].scatter(X_orig_tsne2[m, 0], X_orig_tsne2[m, 1],
                            c=[PALETTE[cls]], alpha=0.5, s=12, edgecolors='none')
        axes[0].set_title(f"Original Points ({len(X_train)})")
        axes[0].set_xlabel("t-SNE 1"); axes[0].set_ylabel("t-SNE 2")

        # Panel B: synthetic only
        for cls in classes:
            m = y_synth == cls
            if m.sum() == 0: continue
            axes[1].scatter(X_synth_tsne2[m, 0], X_synth_tsne2[m, 1],
                            c=[PALETTE[cls]], alpha=0.6, s=16,
                            marker='^', edgecolors='none')
        axes[1].set_title(f"Synthetic Points ({len(X_synth)})")
        axes[1].set_xlabel("t-SNE 1"); axes[1].set_ylabel("t-SNE 2")

        # Panel C: overlay
        for cls in classes:
            m_o = y_train == cls
            m_s = y_synth == cls
            axes[2].scatter(X_orig_tsne2[m_o, 0], X_orig_tsne2[m_o, 1],
                            c=[PALETTE[cls]], alpha=0.3, s=10, edgecolors='none')
            if m_s.sum() > 0:
                axes[2].scatter(X_synth_tsne2[m_s, 0], X_synth_tsne2[m_s, 1],
                                c=[PALETTE[cls]], alpha=0.9, s=22,
                                marker='^', edgecolors='black', linewidths=0.3)
        axes[2].set_title("Overlay  (● = original  ▲ = synthetic)")
        axes[2].set_xlabel("t-SNE 1"); axes[2].set_ylabel("t-SNE 2")

        legend_els = (
            [Line2D([0],[0], marker='o', color='w', markerfacecolor='gray', markersize=9, label='Original'),
             Line2D([0],[0], marker='^', color='w', markerfacecolor='gray',
                    markeredgecolor='black', markersize=9, label='Synthetic')] +
            [Line2D([0],[0], marker='o', color='w', markerfacecolor=PALETTE[c],
                    markersize=8, label=f"Act {c}") for c in classes]
        )
        fig.legend(handles=legend_els, loc='center right',
                   bbox_to_anchor=(1.01, 0.5), fontsize=7.5, ncol=1)
        plt.tight_layout(rect=[0, 0, 0.93, 1])
        out = f"{OUTPUT_DIR}fig2_{name.lower().replace(' ','_')}_orig_vs_synth.png"
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved {out.split('/')[-1]}")

    # ── Fig 3: Per-class counts (orig / synthetic / total) ────────────────
    if len(X_synth) > 0:
        orig_cnt  = pd.Series(y_train).value_counts().sort_index()
        synth_cnt = pd.Series(y_synth).value_counts().sort_index().reindex(classes, fill_value=0)
        total_cnt = pd.Series(y_res).value_counts().sort_index()

        x = np.arange(n_classes); w = 0.28
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.bar(x - w, orig_cnt.values,  w, label='Original',  color='steelblue', edgecolor='black', lw=0.4)
        ax.bar(x,     synth_cnt.values, w, label='Synthetic', color='salmon',    edgecolor='black', lw=0.4)
        ax.bar(x + w, total_cnt.values, w, label='Total',     color='mediumpurple', edgecolor='black', lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Act {c}" for c in classes], rotation=30)
        ax.set_ylabel("Sample Count")
        ax.set_title(f"{name} — Original / Synthetic / Total per Class")
        ax.legend()
        for i, v in enumerate(synth_cnt.values):
            if v > 0:
                ax.text(i, v + 4, f"+{v}", ha='center', va='bottom', fontsize=8, color='firebrick', fontweight='bold')
        plt.tight_layout()
        out = f"{OUTPUT_DIR}fig3_{name.lower().replace(' ','_')}_class_breakdown.png"
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved {out.split('/')[-1]}")

    # ── Fig 4: KDE feature distributions ──────────────────────────────────
    if len(X_synth) > 0:
        # Top-5 highest-variance features across training set
        top5 = np.argsort(X_train.var(axis=0))[-5:][::-1]

        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        fig.suptitle(f"{name} — Feature KDE: Original vs Synthetic (top-5 variance features)",
                     fontsize=11, fontweight='bold')
        for ax, fi in zip(axes, top5):
            fn = feature_names[fi]
            sns.kdeplot(X_train[:, fi], ax=ax, label='Original',
                        color='steelblue', fill=True, alpha=0.4, linewidth=1.5)
            sns.kdeplot(X_synth[:, fi], ax=ax, label='Synthetic',
                        color='salmon', fill=True, alpha=0.4, linewidth=1.5)
            bc = bhattacharyya_coeff(X_train[:, fi], X_synth[:, fi])
            ax.set_title(f"{fn}\nBC={bc:.3f}", fontsize=8)
            ax.set_xlabel("Value", fontsize=8)
            ax.legend(fontsize=7)
        plt.tight_layout()
        out = f"{OUTPUT_DIR}fig4_{name.lower().replace(' ','_')}_kde_features.png"
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved {out.split('/')[-1]}")


# ── Fig 5: Summary dashboard ──────────────────────────────────────────────────
print("\n[Fig 5] Summary dashboard...")
valid = {k: v for k, v in results.items() if v is not None}
tnames = list(valid.keys())
accs  = [valid[t]['accuracy']    for t in tnames]
f1s   = [valid[t]['f1_weighted'] for t in tnames]
times = [valid[t]['time_s']      for t in tnames]

fig = plt.figure(figsize=(20, 10))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
fig.suptitle("SMOTE Technique Comparison — Summary Dashboard", fontsize=15, fontweight='bold')

# 5-A Accuracy + F1
ax1 = fig.add_subplot(gs[0, 0])
x = np.arange(len(tnames)); w = 0.35
bars_a = ax1.bar(x - w/2, accs, w, label='Accuracy',
                  color=['#2196F3' if t=='Original' else '#FF5722' for t in tnames],
                  edgecolor='black', linewidth=0.5)
bars_f = ax1.bar(x + w/2, f1s,  w, label='F1 (weighted)',
                  color=['#2196F3' if t=='Original' else '#FF5722' for t in tnames],
                  edgecolor='black', linewidth=0.5, alpha=0.55, hatch='//')
for i,(a,f) in enumerate(zip(accs,f1s)):
    ax1.text(i-w/2, a+0.004, f"{a:.3f}", ha='center', fontsize=8)
    ax1.text(i+w/2, f+0.004, f"{f:.3f}", ha='center', fontsize=8)
ax1.set_ylim(0.70, 1.00); ax1.set_xticks(x)
ax1.set_xticklabels(tnames, rotation=20, fontsize=9)
ax1.set_title("Accuracy & Weighted F1")
ax1.legend(fontsize=8)

# 5-B Per-class F1 heatmap
ax2 = fig.add_subplot(gs[0, 1:])
f1_mat = np.array([[valid[t]['f1_per_class'].get(c,0) for c in classes] for t in tnames])
im = ax2.imshow(f1_mat, aspect='auto', cmap='RdYlGn', vmin=0.4, vmax=1.0)
ax2.set_xticks(range(n_classes))
ax2.set_xticklabels([f"Act {c}" for c in classes], rotation=30, fontsize=9)
ax2.set_yticks(range(len(tnames)))
ax2.set_yticklabels(tnames, fontsize=9)
ax2.set_title("Per-Class F1 Score  (green=high, red=low)")
plt.colorbar(im, ax=ax2, shrink=0.85)
for i in range(len(tnames)):
    for j in range(n_classes):
        v = f1_mat[i,j]
        ax2.text(j, i, f"{v:.2f}", ha='center', va='center',
                 fontsize=7.5, color='black' if v>0.65 else 'white')

# 5-C Overlap: # synthetic + mean NN distance
olap = {k: overlap_stats[k] for k in tnames if k != 'Original' and k in overlap_stats}
ol_names = list(olap.keys())

ax3 = fig.add_subplot(gs[1, 0])
ax3b = ax3.twinx()
ax3.bar(ol_names, [olap[t]['n_synthetic']  for t in ol_names],
        color='thistle', edgecolor='black', linewidth=0.5, label='# Synthetic')
ax3b.plot(ol_names, [olap[t]['mean_nn_dist'] for t in ol_names],
          'o-', color='darkorange', linewidth=2, markersize=8, label='Mean NN dist')
ax3.set_ylabel("# Synthetic Points", color='purple', fontsize=9)
ax3b.set_ylabel("Mean NN Dist (↓=closer)", color='darkorange', fontsize=9)
ax3.tick_params(axis='y', labelcolor='purple')
ax3b.tick_params(axis='y', labelcolor='darkorange')
ax3.set_title("Synthetic Count & Proximity to Original")
lines1,lbl1 = ax3.get_legend_handles_labels()
lines2,lbl2 = ax3b.get_legend_handles_labels()
ax3.legend(lines1+lines2, lbl1+lbl2, fontsize=7, loc='upper left')

# 5-D Exact dup % + KDE BC
ax4 = fig.add_subplot(gs[1, 1])
x4 = np.arange(len(ol_names)); w4=0.35
ax4.bar(x4 - w4/2, [olap[t]['dup_pct'] for t in ol_names], w4,
        label='Exact Dup %', color='tomato', edgecolor='black', lw=0.5)
ax4b = ax4.twinx()
ax4b.bar(x4 + w4/2, [olap[t]['kde_bc'] for t in ol_names], w4,
         label='KDE BC (↑=more overlap)', color='mediumseagreen', edgecolor='black', lw=0.5, alpha=0.8)
ax4.set_xticks(x4); ax4.set_xticklabels(ol_names, rotation=15, fontsize=9)
ax4.set_ylabel("Exact Dup %", color='tomato', fontsize=9)
ax4b.set_ylabel("KDE Bhattacharyya Coeff", color='mediumseagreen', fontsize=9)
ax4.tick_params(axis='y', labelcolor='tomato')
ax4b.tick_params(axis='y', labelcolor='mediumseagreen')
ax4.set_title("Exact Duplicates & Distribution Overlap (KDE)")
lines1,lbl1 = ax4.get_legend_handles_labels()
lines2,lbl2 = ax4b.get_legend_handles_labels()
ax4.legend(lines1+lines2, lbl1+lbl2, fontsize=7, loc='upper right')

# 5-E Time comparison
ax5 = fig.add_subplot(gs[1, 2])
ax5.barh(tnames, times, color=['#2196F3']+['#FF5722']*(len(tnames)-1),
         edgecolor='black', linewidth=0.5)
for i, t in enumerate(times):
    ax5.text(t + 0.2, i, f"{t:.2f}s", va='center', fontsize=9)
ax5.set_xlabel("Time (seconds)")
ax5.set_title("Execution Time per Technique")

plt.savefig(f"{OUTPUT_DIR}fig5_summary_dashboard.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig5_summary_dashboard.png")

# ── Fig 6: Confusion matrices ─────────────────────────────────────────────────
print("[Fig 6] Confusion matrices...")
n_v = len(valid)
fig, axes = plt.subplots(1, n_v, figsize=(5.5*n_v, 5.5))
if n_v == 1: axes = [axes]
fig.suptitle("Confusion Matrices (Row-Normalised)", fontsize=13, fontweight='bold')
for ax, (name, res) in zip(axes, valid.items()):
    cm_n = res['cm'].astype(float) / res['cm'].sum(axis=1, keepdims=True)
    im = ax.imshow(cm_n, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(n_classes)); ax.set_yticks(range(n_classes))
    ax.set_xticklabels([str(c) for c in classes], fontsize=7)
    ax.set_yticklabels([str(c) for c in classes], fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{name}\nAcc: {res['accuracy']:.3f}", fontsize=9)
    for i in range(n_classes):
        for j in range(n_classes):
            v = cm_n[i,j]
            ax.text(j, i, f"{v:.2f}", ha='center', va='center',
                    fontsize=6, color='white' if v>0.6 else 'black')
plt.colorbar(im, ax=axes[-1], shrink=0.8)
plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}fig6_confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig6_confusion_matrices.png")

# ── Fig 7: Overlap table ──────────────────────────────────────────────────────
print("[Fig 7] Overlap analysis table...")
rows = []
for t in tnames:
    if t not in overlap_stats: continue
    s = overlap_stats[t]
    rows.append([
        t,
        str(s['n_synthetic']),
        str(s['exact_dups']),
        f"{s['dup_pct']:.4f}%",
        f"{s['mean_nn_dist']:.4f}" if not np.isnan(s['mean_nn_dist']) else "—",
        f"{s['kde_bc']:.4f}"       if not np.isnan(s['kde_bc'])       else "—",
    ])

fig, ax = plt.subplots(figsize=(14, 3.5))
ax.axis('off')
col_labels = ["Technique", "# Synthetic", "Exact Dups",
              "Dup %", "Mean NN Dist ↓=closer", "KDE Bhattacharyya ↑=more overlap"]
table = ax.table(cellText=rows, colLabels=col_labels, loc='center', cellLoc='center')
table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1.2, 2.0)
for j in range(len(col_labels)):
    table[0,j].set_facecolor('#1a237e')
    table[0,j].set_text_props(color='white', fontweight='bold')
for i, _ in enumerate(rows):
    clr = '#e8eaf6' if i%2==0 else '#ffffff'
    for j in range(len(col_labels)):
        table[i+1,j].set_facecolor(clr)
ax.set_title("Overlap Analysis: How Similar are Synthetic Points to Originals?",
             fontsize=12, fontweight='bold', pad=20)
plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}fig7_overlap_table.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig7_overlap_table.png")

# ── Final Summary ─────────────────────────────────────────────────────────────
print("\n" + "="*65)
print(f"{'Technique':<20} {'Acc':>8} {'F1(w)':>8} {'#Synth':>8} {'NN Dist':>9} {'KDE BC':>9}")
print("-"*65)
for t in tnames:
    r = valid[t]; o = overlap_stats.get(t, {})
    nd = f"{o.get('mean_nn_dist',float('nan')):.4f}" if not np.isnan(o.get('mean_nn_dist',float('nan'))) else "  —   "
    bc = f"{o.get('kde_bc',float('nan')):.4f}"       if not np.isnan(o.get('kde_bc',float('nan')))       else "  —   "
    print(f"{t:<20} {r['accuracy']:>8.4f} {r['f1_weighted']:>8.4f} {r['n_synthetic']:>8} {nd:>9} {bc:>9}")
print("="*65)
print("\nAll outputs saved to /mnt/user-data/outputs/")
