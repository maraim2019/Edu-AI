"""
EduAI-CompareNet: Hybrid Deep Learning Framework
Dual-Stream Gated Fusion for Comparative Analysis of GenAI vs Traditional Learning Materials

Architecture:
  Module 1: Temporal Behavioral Encoder (BiLSTM)       - Equations 8-12
  Module 2: Cross-Attention Semantic Encoder (MHA)     - Equations 13-18
  Module 3: Dual-Stream Gated Feature Fusion           - Equations 19-20
  Module 4: Comparative Prediction Head (FC)           - Equation 21

Training loss:
  L = L_pred + lambda1 * L_comp + lambda2 * ||theta||_2^2  - Equations 5-7
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TemporalBehavioralEncoder(nn.Module):
    """
    Module 1: BiLSTM temporal encoder with attention-weighted aggregation.
    Equations 8-12 in paper.

    Args:
        input_dim (int):  Feature dimensionality D (42 ASSISTments / 38 EdNet / 51 OULAD)
        hidden_dim (int): Hidden state dimension dh = 256 (Table 8)
        num_layers (int): BiLSTM layers = 2 (Table 8)
        dropout (float):  Dropout probability = 0.3 (Table 8)
    """

    def __init__(self, input_dim, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Two-layer BiLSTM (Equations 8-10)
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Attention parameters Wa and wa (Equation 12)
        da = hidden_dim  # attention dimensionality
        self.Wa = nn.Linear(2 * hidden_dim, da, bias=False)
        self.wa = nn.Linear(da, 1, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lengths=None):
        """
        Args:
            x (Tensor): [batch, T, D] interaction sequence
            lengths (Tensor): actual sequence lengths for packing

        Returns:
            e_temp (Tensor): [batch, 2*hidden_dim] temporal embedding
        """
        if lengths is not None:
            x_packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            h_packed, _ = self.bilstm(x_packed)
            # h_bi: [batch, T, 2*dh]  Equation 11
            h_bi, _ = nn.utils.rnn.pad_packed_sequence(h_packed, batch_first=True)
        else:
            h_bi, _ = self.bilstm(x)

        h_bi = self.dropout(h_bi)

        # Attention-weighted aggregation over time steps (Equation 12)
        # alpha_t = softmax(wa^T tanh(Wa h_t^bi) / tau)
        score = self.wa(torch.tanh(self.Wa(h_bi)))          # [batch, T, 1]
        alpha = F.softmax(score, dim=1)                     # [batch, T, 1]
        e_temp = (alpha * h_bi).sum(dim=1)                  # [batch, 2*dh]

        return e_temp


class CrossAttentionSemanticEncoder(nn.Module):
    """
    Module 2: Multi-head cross-attention transformer encoder.
    Equations 13-18 in paper.

    Input dimensionality Ds = 6 (Bloom) + 64 (material type embedding) + 8 (course) = 78
    (Equation 13 and surrounding text)

    Args:
        bloom_dim (int):     6 Bloom taxonomy assessment scores (Equation 3)
        material_dim (int):  64-dim material type embedding e_ck
        course_dim (int):    8-dim one-hot course enrollment vector di
        num_heads (int):     H = 8 attention heads (Table 8)
        num_layers (int):    3 transformer layers (Table 8)
        dropout (float):     0.3 (Table 8)
        num_material_types (int): number of material type tokens (2: GenAI=1, Traditional=0)
    """

    def __init__(
        self,
        bloom_dim=6,
        material_dim=64,
        course_dim=8,
        num_heads=8,
        num_layers=3,
        dropout=0.3,
        num_material_types=2
    ):
        super().__init__()
        self.Ds = bloom_dim + material_dim + course_dim   # = 78

        # Learned material type embedding e_ck in R^64 (Equation 13)
        self.material_embedding = nn.Embedding(num_material_types, material_dim)

        # Input projection to Ds (aligns Bloom + embedding + course into one vector)
        # No separate projection needed: Si is already Ds-dimensional by construction.

        # Multi-head self-attention transformer blocks (Equations 14-18)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.Ds,
            nhead=num_heads,
            dim_feedforward=4 * self.Ds,
            dropout=dropout,
            activation='relu',
            batch_first=True,
            norm_first=False         # post-norm (LayerNorm after residual, Equation 16)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)

    def forward(self, bloom_scores, material_type, course_enrollment):
        """
        Args:
            bloom_scores (Tensor):     [batch, 6]  Ai from Equation 3
            material_type (Tensor):    [batch]     ck in {0,1}
            course_enrollment (Tensor):[batch, 8]  one-hot di

        Returns:
            e_sem (Tensor): [batch, Ds] semantic embedding
        """
        e_ck = self.material_embedding(material_type)         # [batch, 64]
        # Si = Ai (+) e_ck (+) di  (Equation 13, Ds=78)
        Si = torch.cat([bloom_scores, e_ck, course_enrollment], dim=-1)   # [batch, 78]

        # Transformer expects [batch, seq_len, Ds]; treat single vector as seq_len=1
        Si_seq = Si.unsqueeze(1)                               # [batch, 1, 78]
        out = self.transformer(Si_seq)                         # [batch, 1, 78]
        e_sem = out.squeeze(1)                                 # [batch, 78]
        e_sem = self.dropout(e_sem)

        return e_sem


class DualStreamGatedFusion(nn.Module):
    """
    Module 3: Learnable gated dual-stream feature fusion.
    Equations 17-20 in paper.

    Args:
        temp_dim (int): Input dim of temporal stream = 2*dh = 512
        sem_dim (int):  Input dim of semantic stream = Ds = 78
        fusion_dim (int): Common projection dimension df = 512 (Table 8)
        dropout (float): 0.3
    """

    def __init__(self, temp_dim=512, sem_dim=78, fusion_dim=512, dropout=0.3):
        super().__init__()
        self.fusion_dim = fusion_dim

        # Projection layers (Equations 17-18)
        self.proj_temp = nn.Sequential(
            nn.Linear(temp_dim, fusion_dim),
            nn.ReLU()
        )
        self.proj_sem = nn.Sequential(
            nn.Linear(sem_dim, fusion_dim),
            nn.ReLU()
        )

        # Gate network Wg in R^{df x 2df} and bg in R^{df} (Equation 19)
        self.gate = nn.Sequential(
            nn.Linear(2 * fusion_dim, fusion_dim),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, e_temp_raw, e_sem_raw):
        """
        Args:
            e_temp_raw (Tensor): [batch, 2*dh]  raw temporal embedding
            e_sem_raw (Tensor):  [batch, Ds]    raw semantic embedding

        Returns:
            zi (Tensor): [batch, df]  fused student representation
            gi (Tensor): [batch, df]  gate vector for interpretability
        """
        # Project to common dimensionality df (Equations 17-18)
        e_temp = self.proj_temp(e_temp_raw)     # [batch, df]
        e_sem  = self.proj_sem(e_sem_raw)       # [batch, df]

        # Compute gate vector gi (Equation 19)
        # gi = sigma(Wg [e_temp' (+) e_sem'] + bg)
        concat = torch.cat([e_temp, e_sem], dim=-1)    # [batch, 2*df]
        gi = self.gate(concat)                          # [batch, df] in (0,1)

        # Fused representation zi (Equation 20)
        # zi = gi * e_temp' + (1 - gi) * e_sem'
        zi = gi * e_temp + (1 - gi) * e_sem            # [batch, df]
        zi = self.dropout(zi)

        return zi, gi


class ComparativePredictionHead(nn.Module):
    """
    Module 4: Two-layer FC classification head with dropout.
    Equation 21 in paper.

    Args:
        fusion_dim (int):   Input dim df = 512
        hidden_dim (int):   dp = 256 (Table 8)
        num_classes (int):  L = 4 (Fail, Pass, Merit, Distinction)
        dropout (float):    0.3
    """

    def __init__(self, fusion_dim=512, hidden_dim=256, num_classes=4, dropout=0.3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, zi):
        """
        Returns:
            logits (Tensor): [batch, L]  raw class scores
        """
        return self.fc(zi)


class EduAICompareNet(nn.Module):
    """
    Full EduAI-CompareNet model.
    Combines all four modules for joint prediction and comparative analysis.

    Default hyperparameters match Table 8 of the paper.

    Args:
        input_dim (int):        D feature dimensionality (42/38/51 per dataset)
        bloom_dim (int):        6 Bloom taxonomy levels
        course_dim (int):       8 course enrollment dimensions
        bilstm_hidden (int):    dh = 256
        bilstm_layers (int):    2
        transformer_heads (int):H = 8
        transformer_layers (int):3
        fusion_dim (int):       df = 512
        pred_hidden (int):      dp = 256
        num_classes (int):      L = 4
        dropout (float):        pdrop = 0.3
    """

    def __init__(
        self,
        input_dim=42,
        bloom_dim=6,
        course_dim=8,
        bilstm_hidden=256,
        bilstm_layers=2,
        transformer_heads=8,
        transformer_layers=3,
        fusion_dim=512,
        pred_hidden=256,
        num_classes=4,
        dropout=0.3
    ):
        super().__init__()

        # Module 1
        self.temporal_encoder = TemporalBehavioralEncoder(
            input_dim=input_dim,
            hidden_dim=bilstm_hidden,
            num_layers=bilstm_layers,
            dropout=dropout
        )

        # Module 2
        self.semantic_encoder = CrossAttentionSemanticEncoder(
            bloom_dim=bloom_dim,
            material_dim=64,
            course_dim=course_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout
        )

        # Module 3
        self.gated_fusion = DualStreamGatedFusion(
            temp_dim=2 * bilstm_hidden,       # 512
            sem_dim=bloom_dim + 64 + course_dim,  # 78
            fusion_dim=fusion_dim,
            dropout=dropout
        )

        # Module 4
        self.prediction_head = ComparativePredictionHead(
            fusion_dim=fusion_dim,
            hidden_dim=pred_hidden,
            num_classes=num_classes,
            dropout=dropout
        )

    def forward(self, x_seq, bloom_scores, material_type, course_enrollment, lengths=None):
        """
        Forward pass implementing Equations 8-21.

        Args:
            x_seq (Tensor):          [batch, T, D]  behavioral sequence Bi (Equation 1)
            bloom_scores (Tensor):   [batch, 6]     formative Bloom scores Ai (Equation 3)
            material_type (Tensor):  [batch]        material type indicator ck in {0,1}
            course_enrollment (Tensor):[batch,8]    course one-hot di
            lengths (Tensor):        [batch]        actual sequence lengths (optional)

        Returns:
            logits (Tensor): [batch, L]   prediction logits for Equation 21
            zi (Tensor):     [batch, df]  fused representation for contrastive loss
            gi (Tensor):     [batch, df]  gate activations for behavioral analysis
        """
        # Module 1: temporal encoding (Equations 8-12)
        e_temp = self.temporal_encoder(x_seq, lengths)       # [batch, 2*dh]

        # Module 2: semantic encoding (Equations 13-18)
        e_sem = self.semantic_encoder(bloom_scores, material_type, course_enrollment)  # [batch, Ds]

        # Module 3: gated fusion (Equations 17-20)
        zi, gi = self.gated_fusion(e_temp, e_sem)            # [batch, df], [batch, df]

        # Module 4: prediction (Equation 21)
        logits = self.prediction_head(zi)                    # [batch, L]

        return logits, zi, gi

    def predict(self, x_seq, bloom_scores, material_type, course_enrollment, lengths=None):
        """Inference-only forward pass returning predicted class indices."""
        with torch.no_grad():
            logits, zi, gi = self.forward(
                x_seq, bloom_scores, material_type, course_enrollment, lengths
            )
        return logits.argmax(dim=-1), zi, gi
