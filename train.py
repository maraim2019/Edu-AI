"""
EduAI-CompareNet Training Script
Implements Algorithm 1 from the paper.

Loss: L = L_pred + lambda1 * L_comp + lambda2 * ||theta||_2^2   (Equations 5-7)
Optimizer: AdamW with cosine annealing (Table 8)
Seeds: {42, 123, 456, 789, 1024} (Table 8)
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import EduAICompareNet


# ---------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------
class EduDataset(Dataset):
    """
    Minimal dataset wrapper. Expects pre-processed tensors saved by
    preprocess_assistments.py / preprocess_ednet.py / preprocess_oulad.py.

    Expected keys in data dict:
        x_seq:          [N, T, D]   behavioral sequences
        bloom_scores:   [N, 6]      formative Bloom scores
        material_type:  [N]         0=Traditional, 1=GenAI
        course_enroll:  [N, 8]      one-hot course enrollment
        labels:         [N]         0=Fail,1=Pass,2=Merit,3=Distinction
        lengths:        [N]         actual sequence lengths (before padding)
    """

    def __init__(self, data):
        self.x_seq         = data['x_seq']
        self.bloom_scores  = data['bloom_scores']
        self.material_type = data['material_type']
        self.course_enroll = data['course_enroll']
        self.labels        = data['labels']
        self.lengths       = data['lengths']

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.x_seq[idx],
            self.bloom_scores[idx],
            self.material_type[idx],
            self.course_enroll[idx],
            self.labels[idx],
            self.lengths[idx]
        )


# ---------------------------------------------------------------
# Contrastive comparative loss  (Equation 7)
# ---------------------------------------------------------------
def contrastive_loss(zi, labels, material_type, tau=0.07):
    """
    Supervised contrastive loss with positive pair definition:
      Positive pairs P: same material type AND |yi - yj| <= 1 (paper Section 3.4)
    Temperature tau = 0.07 (Table 8).

    Args:
        zi (Tensor):           [batch, df]  fused representations
        labels (Tensor):       [batch]      performance category {0,1,2,3}
        material_type (Tensor):[batch]      cohort {0,1}
        tau (float):           temperature parameter

    Returns:
        loss (Tensor): scalar contrastive loss
    """
    batch_size = zi.size(0)
    zi_norm = F.normalize(zi, dim=-1)                         # unit-norm embeddings

    # Cosine similarity matrix [batch, batch]
    sim_matrix = torch.matmul(zi_norm, zi_norm.T) / tau

    # Positive pair mask: same material type AND adjacent performance category
    mat_match  = (material_type.unsqueeze(0) == material_type.unsqueeze(1))   # [B,B]
    perf_adj   = (labels.unsqueeze(0) - labels.unsqueeze(1)).abs() <= 1       # [B,B]
    pos_mask   = (mat_match & perf_adj).float()
    # Remove diagonal (self-pairs)
    pos_mask.fill_diagonal_(0)

    # Numerical stability
    sim_max, _ = sim_matrix.max(dim=1, keepdim=True)
    sim_matrix = sim_matrix - sim_max.detach()

    exp_sim = torch.exp(sim_matrix)
    # Exclude self from denominator
    self_mask = torch.eye(batch_size, device=zi.device).bool()
    exp_sim = exp_sim.masked_fill(self_mask, 0)

    log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

    num_pos = pos_mask.sum(dim=1)
    # Only compute loss for anchors that have at least one positive
    valid = num_pos > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=zi.device, requires_grad=True)

    loss = -(pos_mask * log_prob).sum(dim=1) / (num_pos + 1e-8)
    return loss[valid].mean()


# ---------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for batch in loader:
        x_seq, bloom, mat, course, y, lengths = [b.to(device) for b in batch]
        logits, _, _ = model(x_seq, bloom, mat, course, lengths)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total   += y.size(0)
    return correct / total


# ---------------------------------------------------------------
# Training loop: Algorithm 1
# ---------------------------------------------------------------
def train(args, seed, train_data, val_data, test_data, input_dim, checkpoint_dir):
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader = DataLoader(EduDataset(train_data), batch_size=args.batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(EduDataset(val_data),   batch_size=256,             shuffle=False, num_workers=2)
    test_loader  = DataLoader(EduDataset(test_data),  batch_size=256,             shuffle=False, num_workers=2)

    model = EduAICompareNet(
        input_dim=input_dim,
        bilstm_hidden=256,          # dh (Table 8)
        bilstm_layers=2,            # Table 8
        transformer_heads=8,        # H (Table 8)
        transformer_layers=3,       # Table 8
        fusion_dim=512,             # df (Table 8)
        pred_hidden=256,            # dp (Table 8)
        num_classes=4,              # L (Fail/Pass/Merit/Distinction)
        dropout=0.3                 # pdrop (Table 8)
    ).to(device)

    # AdamW optimizer with beta1=0.9, beta2=0.999 (Table 8)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.0           # L2 handled manually below
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    ce_loss = nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    patience_counter = 0
    best_ckpt_path = os.path.join(checkpoint_dir, f'best_model_seed{seed}.pt')

    print(f"  Training seed={seed} on device={device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            x_seq, bloom, mat, course, y, lengths = [b.to(device) for b in batch]
            optimizer.zero_grad()

            logits, zi, _ = model(x_seq, bloom, mat, course, lengths)

            # L_pred: cross-entropy prediction loss (Equation 6)
            L_pred = ce_loss(logits, y)

            # L_comp: contrastive comparative loss (Equation 7)
            L_comp = contrastive_loss(zi, y, mat, tau=args.tau)

            # L2 regularization (Equation 5)
            L2 = sum(p.pow(2).sum() for p in model.parameters())

            # Composite loss (Equation 5)
            loss = L_pred + args.lambda1 * L_comp + args.lambda2 * L2

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x_seq, bloom, mat, course, y, lengths = [b.to(device) for b in batch]
                logits, zi, _ = model(x_seq, bloom, mat, course, lengths)
                L_pred = ce_loss(logits, y)
                L_comp = contrastive_loss(zi, y, mat, tau=args.tau)
                L2 = sum(p.pow(2).sum() for p in model.parameters())
                val_loss += (L_pred + args.lambda1 * L_comp + args.lambda2 * L2).item()

        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            val_acc = evaluate(model, val_loader, device)
            print(f"  Epoch {epoch:3d} | train_loss={epoch_loss/len(train_loader):.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

        if patience_counter >= args.patience:
            print(f"  Early stopping at epoch {epoch} (patience={args.patience})")
            break

    # Load best checkpoint and evaluate on test set
    model.load_state_dict(torch.load(best_ckpt_path))
    test_acc = evaluate(model, test_loader, device)
    print(f"  Seed={seed} | Test Acc={test_acc:.4f}")
    return test_acc


# ---------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Train EduAI-CompareNet')
    parser.add_argument('--dataset',    type=str,   default='assistments',
                        choices=['assistments', 'ednet', 'oulad'],
                        help='Dataset to train on')
    parser.add_argument('--data_dir',   type=str,   default='data/',
                        help='Directory containing preprocessed .pt files')
    parser.add_argument('--ckpt_dir',   type=str,   default='checkpoints/',
                        help='Directory to save model checkpoints')
    parser.add_argument('--epochs',     type=int,   default=200,     help='Max training epochs (Table 8)')
    parser.add_argument('--batch_size', type=int,   default=64,      help='Batch size (Table 8)')
    parser.add_argument('--lr',         type=float, default=1e-4,    help='Learning rate (Table 8)')
    parser.add_argument('--lambda1',    type=float, default=0.1,     help='Contrastive loss weight (Table 8)')
    parser.add_argument('--lambda2',    type=float, default=1e-5,    help='L2 regularization weight (Table 8)')
    parser.add_argument('--tau',        type=float, default=0.07,    help='Contrastive temperature (Table 8)')
    parser.add_argument('--patience',   type=int,   default=10,      help='Early stopping patience (Table 8)')
    parser.add_argument('--seeds',      type=int,   nargs='+',
                        default=[42, 123, 456, 789, 1024],           help='Random seeds (Table 8)')
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)

    # Load preprocessed data splits
    data_path = os.path.join(args.data_dir, f'{args.dataset}_splits.pt')
    splits = torch.load(data_path)

    # Dataset feature dimensions per paper
    input_dims = {'assistments': 42, 'ednet': 38, 'oulad': 51}
    input_dim = input_dims[args.dataset]

    test_accs = []
    for seed in args.seeds:
        ckpt_dir_seed = os.path.join(args.ckpt_dir, f'seed_{seed}')
        os.makedirs(ckpt_dir_seed, exist_ok=True)
        acc = train(
            args, seed,
            splits['train'], splits['val'], splits['test'],
            input_dim, ckpt_dir_seed
        )
        test_accs.append(acc)

    print(f"\nFinal results across {len(args.seeds)} seeds:")
    print(f"  Mean Acc = {np.mean(test_accs)*100:.2f}%")
    print(f"  Std  Acc = {np.std(test_accs)*100:.2f}%")


if __name__ == '__main__':
    main()
