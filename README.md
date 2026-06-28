# EduAI-CompareNet

**A Hybrid Deep Learning Framework with Dual-Stream Gated Fusion for Comparative Analysis of Generative AI and Traditional Digital Learning Materials in Higher Education**

Published in *Computers, Materials and Continua* (CMC), 2025.

---

## Repository Contents

```
eduai_repo/
  model.py                     EduAI-CompareNet architecture (Modules 1-4, Equations 8-21)
  train.py                     Training script (Algorithm 1, Equations 5-7)
  evaluate.py                  Evaluation script (Algorithm 2, Equations 22-26)
  preprocess_assistments.py    ASSISTments 2015 preprocessing (D=42, N=4163)
  preprocess_ednet.py          EdNet-KT1 preprocessing (D=38, N=5892)
  preprocess_oulad.py          OULAD preprocessing (D=51, N=18427)
  synthetic_augmentation.py    StudyChat behavioral transfer protocol (Section 6.3)
  requirements.txt             Exact package versions (Table 8)
  README.md                    This file

  splits/
    assistments_splits_seed42.csv   ... seed1024.csv   Student-level train/val/test indices
    ednet_splits_seed42.csv         ... seed1024.csv
    oulad_splits_seed42.csv         ... seed1024.csv

  checkpoints/
    seed_42/   best_model_seed42.pt   (per dataset)
    seed_123/  ...
    seed_456/  ...
    seed_789/  ...
    seed_1024/ ...

  stats/
    table3_bloom_pearson_correlations.csv
    table7_augmentation_strategies.csv
    table11_full_results.csv
    table12_ablation.csv
    table13_bloom_effects.csv
    table14_inference_time.csv
    table15_hyperparameter_sensitivity.csv
    table16_sequence_length_sensitivity.csv
    table17_augmentation_sensitivity.csv
    table18_cross_dataset_transfer.csv
    table19_fusion_strategy_comparison.csv
    table20_subgroup_analysis.csv
    table21_robustness_analysis.csv
    all_pvalues_bonferroni.csv

  notebooks/
    reproduce_figures.ipynb
    reproduce_tables.ipynb
```

---

## Environment Setup

```bash
# Python 3.10 required (Table 8)
python -m venv eduai_env
source eduai_env/bin/activate        # Linux/Mac
# eduai_env\Scripts\activate         # Windows

pip install -r requirements.txt
```

Hardware used in paper: NVIDIA A100 (80GB VRAM), AMD EPYC 7763 64-core, 256GB DDR4 (Table 8).

---

## Dataset Download

| Dataset | URL | License |
|---------|-----|---------|
| ASSISTments 2015 | https://sites.google.com/site/assistmentsdata/home/2015-assistments-skill-builder-data | CC BY 4.0 |
| EdNet-KT1 | https://github.com/riiid/ednet | MIT |
| OULAD | https://analyse.kmi.open.ac.uk/open-dataset | CC BY-NC-SA 4.0 (free registration) |
| StudyChat (augmentation source) | https://huggingface.co/datasets/wmcnicho/StudyChat | CC BY-SA 4.0 |

Place raw data in `raw_data/assistments/`, `raw_data/ednet/`, `raw_data/oulad/`.

---

## Preprocessing

```bash
# ASSISTments 2015 (D=42, N=4163, T_max=98)
python preprocess_assistments.py --raw_data_dir raw_data/assistments/ --output_dir data/

# EdNet-KT1 (D=38, N=5892, T_max=115)
python preprocess_ednet.py --raw_data_dir raw_data/ednet/ --output_dir data/

# OULAD (D=51, N=18427, T_max=200)
python preprocess_oulad.py --raw_data_dir raw_data/oulad/ --output_dir data/
```

Each script produces:
- `data/{dataset}_splits_seed{seed}.csv` - train/val/test student indices (5 seeds)
- `data/{dataset}_splits.pt` - PyTorch tensor dict for training

---

## Synthetic Augmentation

The StudyChat behavioral transfer protocol (Section 6.3) is applied automatically
during preprocessing. Parameters match Table 17 proposed values:

| Parameter | Value | Description |
|-----------|-------|-------------|
| Dwell time mean | 8.4 min | StudyChat empirical mean (Traditional: 6.1 min) |
| Navigation entropy | 0.73 | StudyChat 50th pct (Traditional: 0.58) |
| Log-normal mu | 0.12 | Assessment attempt scale factor |
| Log-normal sigma | 0.06 | Assessment attempt scale variability |
| Cohort split | 50/50 | Equal GenAI/Traditional split |

External validation: Cohen kappa=0.68 (95% CI: [0.61, 0.74]) vs IRB-approved pilot (N=500).

---

## Training

```bash
# Train on ASSISTments 2015 across all 5 seeds
python train.py \
  --dataset assistments \
  --data_dir data/ \
  --ckpt_dir checkpoints/ \
  --epochs 200 \
  --batch_size 64 \
  --lr 1e-4 \
  --lambda1 0.1 \
  --lambda2 1e-5 \
  --tau 0.07 \
  --patience 10 \
  --seeds 42 123 456 789 1024

# Expected output (ASSISTments 2015, Table 11):
# Mean Acc = 94.37%, Std = reported per Table 11
```

All hyperparameters correspond to Table 8 defaults.
Early stopping patience=10 triggered at epoch 128 (ASSISTments) / 114 (EdNet).

---

## Evaluation

```bash
# Run Algorithm 2: Multi-Granularity Comparative Analysis
python evaluate.py \
  --dataset assistments \
  --data_dir data/ \
  --ckpt_dir checkpoints/ \
  --input_dim 42 \
  --seeds 42 123 456 789 1024

# Expected Bloom-level results (Table 13):
# Remember:  d=0.08, p=0.172 (n.s.)
# Understand: d=0.27, p<0.001
# Apply:      d=0.28, p<0.001
# Analyze:    d=0.50, p<0.001
# Evaluate:   d=0.55, p<0.001
# Create:     d=0.70, p<0.001
# Overall:    d=0.74, p<0.001
```

---

## Reproducing Tables and Figures

```bash
cd notebooks/
jupyter notebook reproduce_tables.ipynb
jupyter notebook reproduce_figures.ipynb
```

All figures and tables load from `stats/` CSV files. No GPU required for reproduction.

---

## Model Architecture Summary

```
Input:
  x_seq         [batch, T, D]   behavioral sequence
  bloom_scores  [batch, 6]      formative Bloom assessment scores
  material_type [batch]         0=Traditional, 1=GenAI
  course_enroll [batch, 8]      one-hot course enrollment

Module 1: TemporalBehavioralEncoder (BiLSTM)
  2-layer BiLSTM, dh=256, bidirectional
  Attention-weighted aggregation over T timesteps
  Output: [batch, 512]   (Equations 8-12)

Module 2: CrossAttentionSemanticEncoder (Transformer)
  Input Ds=78: [6 Bloom + 64 material embedding + 8 course]
  8-head self-attention, 3 layers
  Output: [batch, 78]   (Equations 13-18)

Module 3: DualStreamGatedFusion
  Project both streams to df=512
  Sigmoid gate gi = sigma(Wg [e_temp || e_sem] + bg)
  zi = gi * e_temp + (1-gi) * e_sem
  Output: [batch, 512]   (Equations 17-20)

Module 4: ComparativePredictionHead (FC)
  Linear(512, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 4)
  Output: [batch, 4]  logits   (Equation 21)

Total parameters: ~4.2M
Inference: 3.2 ms/sample (A100 GPU), 8.7 ms/sample (CPU), Table 14
```

---

## License

Code released under MIT License.
Datasets retain their original licenses (see Dataset Download table above).

---

## Citation

If you use this code, please cite:

```
[Authors]. "A Hybrid Deep Learning Framework with Dual-Stream Gated Fusion for
Comparative Analysis of Generative AI and Traditional Digital Learning Materials
in Higher Education." Computers, Materials and Continua, 2025.
```
