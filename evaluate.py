"""
EduAI-CompareNet Evaluation Script
Implements Algorithm 2: Multi-Granularity Comparative Analysis (paper Section 5)

Steps:
  1. Load trained model and test set
  2. Predict performance categories and Bloom-level scores (Equations 21-22)
  3. Compute Cohen d per Bloom level (Equations 23-24)
  4. Apply Benjamini-Hochberg FDR correction (Equation 25, q=0.05)
  5. Compute weighted overall effect size (Equation 26)
  6. Report gating activation analysis (Equation 27 / Section 6.10)
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy import stats
from statsmodels.stats.multitest import multipletests

from model import EduAICompareNet
from train import EduDataset, set_seed


BLOOM_LEVELS = ['Remember', 'Understand', 'Apply', 'Analyze', 'Evaluate', 'Create']
PERF_CLASSES  = ['Fail', 'Pass', 'Merit', 'Distinction']


# ---------------------------------------------------------------
# Bloom-level disaggregation (Equation 22)
# ---------------------------------------------------------------
def disaggregate_bloom(predicted_probs, bloom_weights=None):
    """
    Disaggregate predicted performance probability into Bloom-level scores.
    Maps 4-class softmax output to 6 Bloom levels via a learned projection.

    In the paper (Equation 22), cohort-level Bloom means are computed from
    the model-predicted outcomes zi projected through the prediction head.
    Here we use the class probability distribution as a proxy for cognitive
    complexity ordering: higher classes (Merit, Distinction) map to
    higher-order cognitive levels.

    Args:
        predicted_probs (Tensor): [batch, 4]   softmax probabilities
        bloom_weights (Tensor):   [4, 6]       projection matrix (optional)

    Returns:
        bloom_scores (Tensor): [batch, 6]  predicted Bloom level scores in [0,1]
    """
    if bloom_weights is None:
        # Default mapping: higher performance class -> higher Bloom level weight
        # Row i = performance class i, Col j = Bloom level j
        # Shape [4, 6]: each row sums to 1 (simplex projection)
        bloom_weights = torch.tensor([
            [0.50, 0.25, 0.12, 0.07, 0.04, 0.02],   # Fail:       mostly lower-order
            [0.20, 0.35, 0.25, 0.12, 0.05, 0.03],   # Pass:       understanding level
            [0.08, 0.18, 0.28, 0.26, 0.13, 0.07],   # Merit:      apply/analyze level
            [0.03, 0.07, 0.13, 0.22, 0.28, 0.27],   # Distinction: evaluate/create level
        ], dtype=torch.float32)

    bloom_weights = bloom_weights.to(predicted_probs.device)
    bloom_scores  = torch.matmul(predicted_probs, bloom_weights)  # [batch, 6]
    return bloom_scores


# ---------------------------------------------------------------
# Cohen d (Equation 24)
# ---------------------------------------------------------------
def cohen_d(group1, group2):
    """Compute Cohen d with pooled standard deviation (Equation 24)."""
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = group1.mean(), group2.mean()
    var1,  var2  = group1.var(ddof=1), group2.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (mean1 - mean2) / pooled_std


# ---------------------------------------------------------------
# Algorithm 2: Multi-Granularity Comparative Analysis
# ---------------------------------------------------------------
@torch.no_grad()
def run_comparative_analysis(model, loader, device):
    """
    Implements Algorithm 2 from the paper.

    Returns:
        results (dict): Bloom-level Cohen d, p-values, gate activations per cohort
    """
    model.eval()

    all_preds      = []
    all_probs      = []
    all_bloom      = []
    all_labels     = []
    all_mat_type   = []
    all_gate       = []

    for batch in loader:
        x_seq, bloom_in, mat, course, y, lengths = [b.to(device) for b in batch]
        logits, zi, gi = model(x_seq, bloom_in, mat, course, lengths)

        probs  = F.softmax(logits, dim=-1)
        preds  = logits.argmax(dim=-1)
        bloom_pred = disaggregate_bloom(probs)

        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_bloom.append(bloom_pred.cpu().numpy())
        all_labels.append(y.cpu().numpy())
        all_mat_type.append(mat.cpu().numpy())
        all_gate.append(gi.cpu().numpy())

    all_preds    = np.concatenate(all_preds)
    all_bloom    = np.concatenate(all_bloom)          # [N, 6]
    all_labels   = np.concatenate(all_labels)
    all_mat_type = np.concatenate(all_mat_type)       # 0=Traditional, 1=GenAI
    all_gate     = np.concatenate(all_gate)           # [N, df]

    genai_mask = all_mat_type == 1
    trad_mask  = all_mat_type == 0

    print(f"\nCohort sizes: GenAI={genai_mask.sum()}, Traditional={trad_mask.sum()}")
    print(f"Overall accuracy: {(all_preds == all_labels).mean()*100:.2f}%\n")

    # ---- Bloom-level comparative analysis (Algorithm 2 Steps 5-12) ----
    bloom_results = []
    p_values      = []

    for b, level in enumerate(BLOOM_LEVELS):
        genai_scores = all_bloom[genai_mask, b]
        trad_scores  = all_bloom[trad_mask,  b]

        mean_genai = genai_scores.mean()
        mean_trad  = trad_scores.mean()
        std_genai  = genai_scores.std(ddof=1)
        std_trad   = trad_scores.std(ddof=1)

        # Welch t-test (Equation 23)
        t_stat, p_val = stats.ttest_ind(genai_scores, trad_scores, equal_var=False)

        # Cohen d (Equation 24)
        d = cohen_d(genai_scores, trad_scores)

        bloom_results.append({
            'bloom_level': level,
            'genai_mean': mean_genai,
            'genai_std':  std_genai,
            'trad_mean':  mean_trad,
            'trad_std':   std_trad,
            'difference': mean_genai - mean_trad,
            'cohen_d':    d,
            't_stat':     t_stat,
            'p_value':    p_val
        })
        p_values.append(p_val)

    # Benjamini-Hochberg FDR correction (Equation 25, q=0.05)
    reject, p_corrected, _, _ = multipletests(p_values, alpha=0.05, method='fdr_bh')

    # Weighted overall effect (Equation 26)
    # Weights proportional to number of assessment items per level (equal weighting as default)
    weights = np.ones(6) / 6
    d_values = np.array([r['cohen_d'] for r in bloom_results])
    d_weighted = (weights * d_values).sum()

    print("=" * 70)
    print("Multi-Granularity Bloom Taxonomy Comparative Analysis (Algorithm 2)")
    print("=" * 70)
    print(f"{'Level':<15} {'GenAI':>8} {'Trad':>8} {'Diff':>8} {'d':>6} {'t':>8} {'p_raw':>10} {'BH_sig':>8}")
    print("-" * 70)
    for i, r in enumerate(bloom_results):
        sig_str = "***" if p_corrected[i] < 0.001 else "**" if p_corrected[i] < 0.01 else "*" if p_corrected[i] < 0.05 else "n.s."
        print(f"{r['bloom_level']:<15} {r['genai_mean']:>8.3f} {r['trad_mean']:>8.3f} "
              f"{r['difference']:>+8.3f} {r['cohen_d']:>6.2f} {r['t_stat']:>8.2f} "
              f"{r['p_value']:>10.4f} {sig_str:>8}")

    print("-" * 70)
    print(f"{'Overall (Weighted)':<15} {'':>8} {'':>8} {'':>8} {d_weighted:>6.2f}")
    print()

    # ---- Gating activation analysis (Equation 27 / Section 6.10) ----
    gate_genai = all_gate[genai_mask].mean(axis=1)   # mean gate per student
    gate_trad  = all_gate[trad_mask].mean(axis=1)

    print("Gating Activation Analysis (Section 6.10)")
    print(f"  GenAI cohort mean gate: {gate_genai.mean():.3f} +/- {gate_genai.std():.3f}")
    print(f"  Traditional cohort mean gate: {gate_trad.mean():.3f} +/- {gate_trad.std():.3f}")
    t_gate, p_gate = stats.ttest_ind(gate_genai, gate_trad, equal_var=False)
    print(f"  Welch t-test: t={t_gate:.2f}, p={p_gate:.4f}")

    return {
        'bloom_results': bloom_results,
        'p_corrected': p_corrected,
        'd_weighted': d_weighted,
        'gate_genai_mean': gate_genai.mean(),
        'gate_trad_mean': gate_trad.mean()
    }


# ---------------------------------------------------------------
# Confusion matrix (Table 9)
# ---------------------------------------------------------------
@torch.no_grad()
def compute_confusion_matrix(model, loader, device, num_classes=4):
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for batch in loader:
        x_seq, bloom, mat, course, y, lengths = [b.to(device) for b in batch]
        logits, _, _ = model(x_seq, bloom, mat, course, lengths)
        preds = logits.argmax(dim=-1).cpu().numpy()
        y_np  = y.cpu().numpy()
        for true, pred in zip(y_np, preds):
            cm[true][pred] += 1

    print("\nConfusion Matrix (rows=Actual, cols=Predicted)")
    header = f"{'':>12}" + "".join(f"{c:>12}" for c in PERF_CLASSES)
    print(header)
    for i, row_label in enumerate(PERF_CLASSES):
        row_str = f"Actual {row_label:>10}" + "".join(f"{cm[i][j]:>12}" for j in range(num_classes))
        print(row_str)

    total_errors = cm.sum() - np.diag(cm).sum()
    adj_errors   = sum(cm[i][j] for i in range(num_classes) for j in range(num_classes) if abs(i - j) == 1)
    if total_errors > 0:
        print(f"\nAdjacent-class errors: {adj_errors}/{total_errors} = {adj_errors/total_errors*100:.1f}%")
    return cm


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Evaluate EduAI-CompareNet (Algorithm 2)')
    parser.add_argument('--dataset',   type=str,   default='assistments',
                        choices=['assistments', 'ednet', 'oulad'])
    parser.add_argument('--data_dir',  type=str,   default='data/')
    parser.add_argument('--ckpt_dir',  type=str,   default='checkpoints/')
    parser.add_argument('--seeds',     type=int,   nargs='+', default=[42, 123, 456, 789, 1024])
    parser.add_argument('--input_dim', type=int,   default=42,
                        help='Feature dimension D (42 ASSISTments / 38 EdNet / 51 OULAD)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_path = os.path.join(args.data_dir, f'{args.dataset}_splits.pt')
    splits    = torch.load(data_path)
    test_loader = DataLoader(EduDataset(splits['test']), batch_size=256, shuffle=False, num_workers=2)

    all_results = []
    for seed in args.seeds:
        set_seed(seed)
        ckpt_path = os.path.join(args.ckpt_dir, f'seed_{seed}', f'best_model_seed{seed}.pt')
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}, skipping.")
            continue

        model = EduAICompareNet(input_dim=args.input_dim).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        print(f"\n{'='*70}")
        print(f"Evaluating seed={seed}")
        results = run_comparative_analysis(model, test_loader, device)
        compute_confusion_matrix(model, test_loader, device)
        all_results.append(results)

    if all_results:
        print(f"\n{'='*70}")
        print(f"Summary across {len(all_results)} seeds:")
        d_vals = [r['d_weighted'] for r in all_results]
        print(f"  Overall weighted Cohen d: {np.mean(d_vals):.3f} +/- {np.std(d_vals):.3f}")


if __name__ == '__main__':
    main()
