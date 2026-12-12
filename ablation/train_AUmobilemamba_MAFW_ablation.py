"""
Temporal Action Unit Anchor: CLASS-BALANCED TRAINING FOR MINORITY CLASSES
Complete solution for MAFW dataset with severe class imbalance
"""

import os
import sys
import json
import time
import math
import random
import argparse
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import cv2
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, precision_score, recall_score

def confusion_matrix(y_true, y_pred, num_classes=None):
    """Pure-numpy confusion matrix — avoids the sklearn/scipy NumPy-2.0 copy bug."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    n = num_classes or int(max(y_true.max(), y_pred.max()) + 1)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm

from torchvision import models
from einops import rearrange
import albumentations as A
from albumentations.pytorch import ToTensorV2

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    print("Warning: timm not installed. Install with: pip install timm")


# Canonical MAFW single-expression label order (11 classes)
MAFW_SINGLE_EMOTIONS = [
    'anger', 'disgust', 'fear', 'happiness', 'neutral',
    'sadness', 'surprise', 'contempt', 'anxiety', 'helplessness', 'disappointment'
]

# Stable minority classes for MAFW single-expression setup
# disgust=1, fear=2, contempt=7, anxiety=8, helplessness=9, disappointment=10
MAFW_MINORITY_INDICES = [1, 2, 7, 8, 9, 10]

# AU columns: [AU1,AU2,AU4,AU5,AU6,AU7,AU9,AU10,AU12,AU15,AU17,AU20,AU23,AU24,AU25,AU26,AU27]
# For classes without reliable AU priors in this implementation, we use neutral (all zeros)
MAFW_AU_KNOWLEDGE_11 = torch.tensor([
    [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0],  # anger
    [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # disgust
    [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0],  # fear
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # happiness
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # neutral
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # sadness
    [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # surprise
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # contempt (AU23+AU24)
    [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # anxiety (AU1+AU2+AU4)
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],  # helplessness (AU1+AU4+AU15)
    [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # disappointment (AU1+AU4+AU15+AU17)
], dtype=torch.float32)


# ===================== FOCAL LOSS FOR CLASS IMBALANCE =====================

class FocalLoss(nn.Module):
    """
    Focal Loss: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    Focuses learning on hard minority classes
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean', label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha  # Class weights
        self.gamma = gamma  # Focusing parameter (higher = more focus on hard examples)
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs, targets):
        num_classes = inputs.size(-1)
        
        # Calculate cross-entropy loss per sample
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # Calculate pt (probability of true class)
        pt = torch.exp(-ce_loss)
        
        # Apply focal term: (1 - pt)^gamma
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply focal loss
        focal_loss = focal_weight * ce_loss
        
        # Apply class weights (alpha)
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            with torch.no_grad():
                smooth_loss = F.cross_entropy(
                    inputs, 
                    targets, 
                    reduction='none',
                    label_smoothing=self.label_smoothing
                )
            focal_loss = 0.9 * focal_loss + 0.1 * smooth_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class ClassBalancedFocalLoss(nn.Module):
    """
    Class-Balanced Focal Loss combining:
    1. Effective Number of Samples (CB Loss)
    2. Focal modulation for hard examples
    """
    def __init__(self, samples_per_class, num_classes, beta=0.9999, gamma=2.0):
        super().__init__()
        # Calculate effective number of samples
        effective_num = 1.0 - np.power(beta, samples_per_class)
        weights = (1.0 - beta) / np.array(effective_num)
        weights = weights / weights.sum() * num_classes
        
        self.register_buffer('weights', torch.FloatTensor(weights))
        self.gamma = gamma
        self.num_classes = num_classes
    
    def forward(self, inputs, targets):
        # Cross-entropy with class weights
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weights, reduction='none')
        
        # Focal modulation
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        return focal_loss.mean()


# ===================== LORA LAYERS =====================

class LoRALinear(nn.Module):
    """
    LoRA (Low-Rank Adaptation) wrapper for Linear layers.
    W = W0 + (α/r) * B @ A
    Only B and A are trainable, W0 is frozen.
    """
    def __init__(self, linear_layer: nn.Linear, r: int = 8, alpha: int = 32, dropout: float = 0.0):
        super().__init__()
        self.linear = linear_layer
        self.r = r
        self.alpha = alpha
        
        # Freeze original weights
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False
        
        # LoRA matrices
        self.lora_A = nn.Parameter(torch.zeros(r, linear_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear_layer.out_features, r))
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # Initialize A with Kaiming uniform, B with zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
    
    def forward(self, x):
        # Original linear transformation (frozen)
        result = self.linear(x)
        
        # LoRA adaptation: (α/r) * x @ A^T @ B^T
        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        result = result + lora_out * self.scaling
        
        return result


def apply_lora_to_backbone(model, backbone_name: str, r: int = 8, alpha: int = 32, target_modules=None):
    """
    Inject LoRA adapters into backbone Linear layers.
    For ViT: targets Q, K, V projections in attention + MLP layers
    For CNN: targets all Linear layers
    
    Args:
        model: The Temporal Action Unit Anchor model
        backbone_name: Name of backbone architecture
        r: LoRA rank
        alpha: LoRA scaling factor
        target_modules: List of module name patterns to target (None = auto-detect)
    """
    if target_modules is None:
        # Auto-detect target modules based on architecture
        if 'vit' in backbone_name.lower():
            # For ViT: target attention Q,K,V and MLP layers
            target_modules = ['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']
        else:
            # For CNN: target all Linear layers
            target_modules = ['']
    
    lora_count = 0
    
    def apply_lora_recursive(module, prefix=''):
        nonlocal lora_count
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            
            # Check if this module should be converted
            if isinstance(child, nn.Linear):
                should_convert = any(pattern in full_name for pattern in target_modules)
                if should_convert:
                    # Replace Linear with LoRALinear
                    lora_layer = LoRALinear(child, r=r, alpha=alpha)
                    setattr(module, name, lora_layer)
                    lora_count += 1
            else:
                # Recursively apply to children
                apply_lora_recursive(child, full_name)
    
    # Apply LoRA to backbone only
    apply_lora_recursive(model.backbone, 'backbone')
    
    print(f"Applied LoRA (r={r}, alpha={alpha}) to {lora_count} layers in {backbone_name}")
    
    # Freeze all backbone parameters except LoRA
    frozen_params = 0
    trainable_lora_params = 0
    for name, param in model.backbone.named_parameters():
        if 'lora_' in name:
            param.requires_grad = True
            trainable_lora_params += param.numel()
        else:
            param.requires_grad = False
            frozen_params += param.numel()
    
    print(f"   Frozen backbone params: {frozen_params:,}")
    print(f"   Trainable LoRA params: {trainable_lora_params:,} ({trainable_lora_params/frozen_params*100:.2f}% of backbone)")
    
    return lora_count


# ===================== MAMBA SSM BLOCKS =====================

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except Exception:
    HAS_MAMBA = False


class SelectiveSSM(nn.Module):
    """Simple, stable selective SSM fallback."""
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.A = nn.Parameter(torch.full((self.d_inner, d_state), -1.0))
        self.B = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.05)
        self.C = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.05)
        self.D = nn.Parameter(torch.ones(self.d_inner) * 0.1)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.xavier_uniform_(self.in_proj.weight, gain=0.1)
        nn.init.xavier_uniform_(self.dt_proj.weight, gain=0.1)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.1)

    def forward(self, x):
        B, T, _ = x.shape
        xz = self.in_proj(x)
        x_gate, z = xz.chunk(2, dim=-1)
        x_gate = torch.tanh(x_gate)
        dt = torch.sigmoid(self.dt_proj(x_gate)) * 0.1
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            h = h * torch.exp(-dt[:, t].unsqueeze(-1) * torch.abs(self.A)) + \
                self.B.unsqueeze(0) * x_gate[:, t].unsqueeze(-1)
            y = torch.sum(h * self.C.unsqueeze(0), dim=-1) + self.D.unsqueeze(0) * x_gate[:, t]
            outs.append(y)
        y = torch.stack(outs, dim=1)
        y = y * torch.tanh(z)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        if HAS_MAMBA:
            self.block = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=4,
                expand=expand,
            )
        else:
            self.block = SelectiveSSM(d_model, d_state=d_state, expand=expand)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.block(x)
        x = self.dropout(x)
        return x + residual


class AsymmetricTemporalFusion(nn.Module):
    """
    Asymmetric temporal aggregation (inspired by CLAIP-EMO):
    - Visual features: Mamba SSM (models frame-to-frame dynamics)
    - Anchor features: Transformer (models prototype evolution)
    
    This design recognizes that:
    - Visual features are dense temporal sequences → need sequential modeling
    - Anchor prototypes are sparse semantic representations → benefit from attention
    """
    def __init__(self, d_model: int, num_heads: int = 8, ssm_layers: int = 3, 
                 transformer_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        
        # Visual branch: Mamba SSM for sequential temporal modeling
        self.visual_blocks = nn.ModuleList([
            MambaBlock(d_model, d_state=16, expand=2, dropout=dropout)
            for _ in range(ssm_layers)
        ])
        self.visual_norm = nn.LayerNorm(d_model)
        
        # Anchor branch: Transformer for relational prototype modeling
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.anchor_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # Fusion gate: learns to balance visual vs anchor representations
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.output_norm = nn.LayerNorm(d_model)
    
    def forward(self, feats, return_anchor_feats=False):
        """
        Args:
            feats: [B, T, d_model] frame features
            return_anchor_feats: If True, return separate anchor features for anchor head
        Returns:
            fused_feats: [B, T, d_model] fused temporal features
            anchor_feats: [B, T, d_model] anchor-refined features (if return_anchor_feats=True)
        """
        B, T, D = feats.shape
        
        # Visual branch: Mamba for frame dynamics
        visual_feats = feats
        for block in self.visual_blocks:
            visual_feats = block(visual_feats)
        visual_feats = self.visual_norm(visual_feats)
        
        # Anchor branch: Transformer for prototype evolution
        anchor_feats = self.anchor_transformer(feats)
        
        # Adaptive fusion with learned gate
        concat_feats = torch.cat([visual_feats, anchor_feats], dim=-1)  # [B, T, 2*D]
        gate = self.fusion_gate(concat_feats)  # [B, T, D]
        
        # Gated combination: balance visual dynamics and anchor semantics
        fused_feats = gate * visual_feats + (1 - gate) * anchor_feats
        fused_feats = self.output_norm(fused_feats)
        
        if return_anchor_feats:
            return fused_feats, anchor_feats
        return fused_feats


class TemporalActionUnitAnchorEvolution(nn.Module):
    """
    Action Unit-guided temporal anchor evolution.
    Improvements implemented from run2prompt:
      1) Multi-prototype anchors (K per class)
      2) LogSumExp logits over prototypes
      3) Prototype diversity loss
      4) Dual temporal pooling (mean + apex fusion)
      5) AU-structured geometry and AU-prior regularization
    """
    def __init__(
        self,
        num_classes: int,
        d_model: int,
        momentum: float = 0.05,
        temp: float = 0.07,
        num_prototypes: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.momentum = momentum
        self.K = num_prototypes
        self.cos = nn.CosineSimilarity(dim=-1)

        if num_classes > len(MAFW_SINGLE_EMOTIONS):
            raise ValueError(
                f"num_classes={num_classes} exceeds MAFW single-label classes ({len(MAFW_SINGLE_EMOTIONS)})."
            )
        au_knowledge = MAFW_AU_KNOWLEDGE_11[:num_classes].clone()
        self.num_aus = au_knowledge.shape[1]
        self.register_buffer('au_knowledge', au_knowledge)

        # AU basis vectors and class-specific composition
        self.au_basis = nn.Parameter(torch.randn(self.num_aus, d_model))
        nn.init.xavier_uniform_(self.au_basis)
        self.au_composition = nn.Parameter(au_knowledge + 0.1)

        # K residual prototypes per class: [C, K, D]
        self.anchor_residual = nn.Parameter(torch.randn(num_classes, self.K, d_model) * 0.01)

        # EMA prototype tracking for stability: [C, K, D]
        self.register_buffer('ema_anchors', torch.zeros(num_classes, self.K, d_model))

        # Per-class learnable temperature (minority-friendly)
        self.log_temp = nn.Parameter(torch.zeros(num_classes) + math.log(temp))

        # Apex attention and dual-pool fusion
        self.apex_attention = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1)
        )
        self.dual_pool_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self._precompute_au_geometry()

    def _precompute_au_geometry(self):
        au_k = self.au_knowledge
        intersection = au_k @ au_k.t()
        union = au_k.sum(1, keepdim=True) + au_k.sum(1, keepdim=True).t() - intersection
        jaccard = intersection / (union + 1e-8)
        self.register_buffer('target_geometry', jaccard)

    def get_anchors(self):
        # AU base anchor per class
        au_weights = F.softmax(self.au_composition, dim=-1)      # [C, A]
        composed = au_weights @ self.au_basis                    # [C, D]

        # Expand to K prototypes and add residual
        composed_k = composed.unsqueeze(1).expand(-1, self.K, -1)  # [C, K, D]
        protos = composed_k + self.anchor_residual                  # [C, K, D]
        return F.normalize(protos, dim=-1)

    def get_dual_temporal_features(self, feats):
        mean_feat = feats.mean(dim=1)
        scores = self.apex_attention(feats).squeeze(-1)
        apex_weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        apex_feat = (feats * apex_weights).sum(dim=1)

        fused = torch.cat([mean_feat, apex_feat], dim=-1)
        global_feat = self.dual_pool_proj(fused)
        return global_feat, apex_weights.squeeze(-1)

    def forward(self, feats, labels):
        B, T, D = feats.shape
        protos = self.get_anchors()  # [C, K, D]

        # Dual temporal pooling
        global_feat, apex_weights = self.get_dual_temporal_features(feats)
        global_feat_norm = F.normalize(global_feat, dim=-1)

        # Logits with LogSumExp over K prototypes
        per_class_temp = torch.exp(self.log_temp).clamp(0.03, 0.30)     # [C]
        protos_flat = protos.view(-1, D)                                 # [C*K, D]
        sims = global_feat_norm @ protos_flat.t()                        # [B, C*K]
        sims = sims.view(B, self.num_classes, self.K)                    # [B, C, K]
        sims_scaled = sims / per_class_temp.unsqueeze(0).unsqueeze(-1)   # [B, C, K]
        logits_anchor = torch.logsumexp(sims_scaled, dim=-1)             # [B, C]

        if labels is None:
            return logits_anchor, {}

        # Alignment: pull each sample to best prototype of true class
        pos_sims = sims[torch.arange(B, device=feats.device), labels, :]  # [B, K]
        best_proto_sim, _ = pos_sims.max(dim=-1)
        align_loss = (1 - best_proto_sim).mean()

        # Temporal smoothness
        if T > 1:
            f1 = F.normalize(feats[:, :-1], dim=-1)
            f2 = F.normalize(feats[:, 1:], dim=-1)
            temp_smooth = (1 - self.cos(f1, f2)).mean()
        else:
            temp_smooth = torch.tensor(0.0, device=feats.device, dtype=feats.dtype)

        # Geometry loss applied individually to each of the K prototypes
        eye = torch.eye(self.num_classes, device=feats.device, dtype=feats.dtype)
        off_diag = 1 - eye
        geometry_loss = torch.tensor(0.0, device=feats.device, dtype=feats.dtype)
        for k in range(self.K):
            protos_k = protos[:, k, :]          # [C, D] already F.normalize'd
            sim_k = protos_k @ protos_k.t()     # [C, C]
            geometry_loss = geometry_loss + F.mse_loss(
                sim_k * off_diag, self.target_geometry * off_diag
            )
        geometry_loss = geometry_loss / self.K

        # AU prior consistency
        au_row_has_signal = (self.au_knowledge.sum(dim=-1) > 0)  # [C]
        if au_row_has_signal.any():
            au_weights_sig = F.softmax(self.au_composition[au_row_has_signal], dim=-1)
            au_prior_sig = F.normalize(self.au_knowledge[au_row_has_signal] + 1e-8, p=1, dim=-1)
            au_reg_loss = F.kl_div((au_weights_sig + 1e-8).log(), au_prior_sig, reduction='batchmean')
        else:
            au_reg_loss = torch.tensor(0.0, device=feats.device, dtype=feats.dtype)

        # Apex entropy (lower is more peaked)
        apex_entropy = -(apex_weights * (apex_weights + 1e-8).log()).sum(-1).mean()

        # Prototype diversity: discourage same-class prototype collapse
        diversity_loss = torch.tensor(0.0, device=feats.device, dtype=feats.dtype)
        eye_k = torch.eye(self.K, device=feats.device, dtype=feats.dtype)
        for c in range(self.num_classes):
            p = protos[c]                # [K, D]
            sim_pp = p @ p.t()           # [K, K]
            off = sim_pp * (1 - eye_k)
            diversity_loss = diversity_loss + off.clamp(min=0).mean()
        diversity_loss = diversity_loss / self.num_classes

        # EMA updates for class prototypes using temporal phase chunks
        with torch.no_grad():
            class_present = torch.zeros(self.num_classes, device=feats.device, dtype=torch.bool)
            batch_proto_updates = torch.zeros_like(self.ema_anchors)  # [C, K, D]

            for c in range(self.num_classes):
                mask = (labels == c)
                if not mask.any():
                    continue
                class_present[c] = True
                class_feats = feats[mask]  # [Nc, T, D]

                # phase-based prototype targets: onset / mid / apex-like chunks
                for k in range(self.K):
                    start = int(round(k * T / self.K))
                    end = int(round((k + 1) * T / self.K))
                    if end <= start:
                        end = min(T, start + 1)
                    chunk = class_feats[:, start:end, :]  # [Nc, tk, D]
                    if chunk.numel() == 0:
                        chunk_feat = class_feats.mean(dim=(0, 1))
                    else:
                        chunk_feat = chunk.mean(dim=(0, 1))
                    batch_proto_updates[c, k] = chunk_feat

            if class_present.any():
                norm_updates = F.normalize(batch_proto_updates[class_present] + 1e-8, dim=-1)
                self.ema_anchors[class_present] = (
                    (1 - self.momentum) * self.ema_anchors[class_present]
                    + self.momentum * norm_updates
                )

                # Stabilize residual prototypes in unnormalized space.
                # Compute unnormalized protos to stay consistent with anchor_residual.
                au_w = F.softmax(self.au_composition, dim=-1)               # [C, A]
                composed = (au_w @ self.au_basis).unsqueeze(1).expand(-1, self.K, -1).clone()  # [C, K, D]
                unnorm_protos = composed + self.anchor_residual             # [C, K, D]
                unnorm_present = unnorm_protos[class_present]               # [n, K, D]
                # Scale unit-norm EMA vectors to match current prototype magnitude
                proto_mag = unnorm_present.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                ema_scaled = self.ema_anchors[class_present] * proto_mag    # [n, K, D]
                delta = 0.10 * (ema_scaled - unnorm_present)
                self.anchor_residual.data[class_present].add_(delta)

        losses = {
            "align": align_loss,
            "temp_smooth": temp_smooth,
            "geometry": geometry_loss,
            "au_reg": au_reg_loss,
            "apex_entropy": apex_entropy,
            "diversity": diversity_loss,
        }
        return logits_anchor, losses


class TemporalActionUnitAnchor(nn.Module):
    """
    Temporal Action Unit Anchor with Mamba SSM backbone.
    
    Week 1 Enhancements:
    - LoRA adaptation for parameter-efficient backbone fine-tuning
    - Asymmetric temporal fusion for visual vs anchor features
    """
    def __init__(
        self,
        num_classes: int = 11,
        num_frames: int = 16,
        d_model: int = 512,
        ssm_layers: int = 3,
        backbone: str = "efficientnetv2_s",
        dropout: float = 0.3,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 32,
        use_asymmetric_temporal: bool = False,
        transformer_layers: int = 2,
        num_prototypes: int = 3,
        use_mamba: bool = True,
        use_au: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_frames = num_frames
        self.backbone_name = backbone
        self.use_lora = use_lora
        self.use_asymmetric_temporal = use_asymmetric_temporal
        self.use_mamba = use_mamba
        self.use_au = use_au

        # Backbone selection - PREFER EfficientNetV2-s for better minority class performance
        if backbone == "efficientnetv2_s":
            self.backbone = models.efficientnet_v2_s(weights="DEFAULT")
            feat_dim = 1280
            self.backbone.classifier = nn.Identity()
        elif backbone == "efficientnetv2_m":
            self.backbone = models.efficientnet_v2_m(weights="DEFAULT")
            feat_dim = 1280
            self.backbone.classifier = nn.Identity()
        elif backbone == "convnext_tiny":
            if not HAS_TIMM:
                raise ImportError("timm library required. Install: pip install timm")
            self.backbone = timm.create_model('convnext_tiny', pretrained=True, num_classes=0)
            feat_dim = 768
        elif backbone == "convnext_small":
            if not HAS_TIMM:
                raise ImportError("timm library required. Install: pip install timm")
            self.backbone = timm.create_model('convnext_small', pretrained=True, num_classes=0)
            feat_dim = 768
        elif backbone == "vit_base_patch16_224":
            if not HAS_TIMM:
                raise ImportError("timm library required. Install: pip install timm")
            # ViT-B/16: 768-dim features, good balance of performance and efficiency
            self.backbone = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0)
            feat_dim = 768
        elif backbone == "vit_base_patch16_clip":
            if not HAS_TIMM:
                raise ImportError("timm library required. Install: pip install timm")
            # CLIP pre-trained ViT-B/16 (good semantic features, faster than ViT-L)
            self.backbone = timm.create_model('vit_base_patch16_clip_224.openai', pretrained=True, num_classes=0)
            feat_dim = 768
        elif backbone == "vit_large_patch14_224":
            if not HAS_TIMM:
                raise ImportError("timm library required. Install: pip install timm")
            # ViT-L/14: 1024-dim features, excellent for LoRA adaptation
            self.backbone = timm.create_model('vit_large_patch14_clip_224', pretrained=True, num_classes=0)
            feat_dim = 1024
        elif backbone == "vit_large_patch14_clip":
            if not HAS_TIMM:
                raise ImportError("timm library required. Install: pip install timm")
            # CLIP pre-trained ViT-L/14 (better semantic understanding)
            self.backbone = timm.create_model('vit_large_patch14_clip_224.openai', pretrained=True, num_classes=0)
            feat_dim = 1024
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Feature projection
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout * 0.5)
        )
        
        # Temporal modeling: Asymmetric vs Symmetric vs Disabled (ablation)
        if not use_mamba:
            self.temporal_blocks = nn.Identity()
            self.temporal_norm = nn.Identity()
            self.temporal_fusion = None
        elif use_asymmetric_temporal:
            print(f">> Using Asymmetric Temporal Fusion (Mamba + Transformer)")
            self.temporal_fusion = AsymmetricTemporalFusion(
                d_model=d_model,
                num_heads=8,
                ssm_layers=ssm_layers,
                transformer_layers=transformer_layers,
                dropout=dropout
            )
            self.temporal_norm = nn.Identity()  # Norm already in AsymmetricTemporalFusion
        else:
            # Original symmetric Mamba blocks
            self.temporal_blocks = nn.ModuleList([
                MambaBlock(d_model, d_state=16, expand=2, dropout=dropout) for _ in range(ssm_layers)
            ])
            self.temporal_norm = nn.LayerNorm(d_model)
            self.temporal_fusion = None

        # Anchor-based temporal head (optional — disabled for noAU ablation)
        if use_au:
            self.anchor_head = TemporalActionUnitAnchorEvolution(
                num_classes, d_model, momentum=0.05, temp=0.07, num_prototypes=num_prototypes
            )
        else:
            self.anchor_head = None

        # Classification head with stronger dropout
        self.cls_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Apply LoRA to backbone if requested
        if use_lora:
            apply_lora_to_backbone(self, backbone, r=lora_r, alpha=lora_alpha)

    def extract_frame_features(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        
        if self.backbone_name.startswith("efficientnet"):
            feats = self.backbone.features(x)
            feats = F.adaptive_avg_pool2d(feats, 1).flatten(1)
        elif self.backbone_name.startswith("convnext"):
            feats = self.backbone(x)
        elif self.backbone_name.startswith("vit"):
            # ViT forward: returns [B*T, feat_dim] class tokens
            feats = self.backbone(x)
        else:
            raise ValueError(f"Unknown backbone: {self.backbone_name}")
        
        feats = self.feat_proj(feats)
        feats = feats.view(B, T, -1)
        return feats

    def forward(self, videos, labels=None):
        feats = self.extract_frame_features(videos)
        B = feats.shape[0]

        # Temporal modeling
        if not self.use_mamba:
            anchor_feats = feats
        elif self.use_asymmetric_temporal:
            feats, anchor_feats = self.temporal_fusion(feats, return_anchor_feats=True)
        else:
            for blk in self.temporal_blocks:
                feats = blk(feats)
            feats = self.temporal_norm(feats)
            anchor_feats = feats

        if self.use_au and self.anchor_head is not None:
            logits_anchor, loss_extra = self.anchor_head(anchor_feats, labels)
        else:
            logits_anchor = torch.zeros(B, self.num_classes, device=feats.device, dtype=feats.dtype)
            loss_extra = {}

        pooled = feats.mean(dim=1)
        logits_linear = self.cls_head(pooled)

        logits = logits_linear + logits_anchor
        return logits, loss_extra
    
    # ---- Two-phase training helpers ----------------------------------------

    def freeze_mamba(self):
        """Phase 1: freeze Mamba temporal blocks so AU prototype bank trains first."""
        frozen = 0
        for mod in [getattr(self, 'temporal_blocks', None),
                    getattr(self, 'temporal_norm', None),
                    getattr(self, 'temporal_fusion', None)]:
            if mod is not None and not isinstance(mod, torch.nn.Identity):
                for p in mod.parameters():
                    p.requires_grad_(False)
                    frozen += p.numel()
        return frozen

    def unfreeze_mamba(self):
        """Unfreeze Mamba temporal blocks for Phase 2 / joint fine-tune."""
        unfrozen = 0
        for mod in [getattr(self, 'temporal_blocks', None),
                    getattr(self, 'temporal_norm', None),
                    getattr(self, 'temporal_fusion', None)]:
            if mod is not None and not isinstance(mod, torch.nn.Identity):
                for p in mod.parameters():
                    p.requires_grad_(True)
                    unfrozen += p.numel()
        return unfrozen

    def freeze_au_head(self):
        """Phase 2: freeze AU prototype bank so Mamba can converge independently."""
        frozen = 0
        if self.anchor_head is not None:
            for p in self.anchor_head.parameters():
                p.requires_grad_(False)
                frozen += p.numel()
        return frozen

    def unfreeze_au_head(self):
        """Unfreeze AU prototype bank for Phase 3 joint fine-tuning."""
        unfrozen = 0
        if self.anchor_head is not None:
            for p in self.anchor_head.parameters():
                p.requires_grad_(True)
                unfrozen += p.numel()
        return unfrozen

    # -----------------------------------------------------------------------

    def get_param_groups(self, base_lr, lora_lr_multiplier=1.0, other_lr_multiplier=1.0):
        """
        Create parameter groups for optimized learning:
        - Frozen backbone (0 lr)
        - LoRA params (base_lr * lora_lr_multiplier)
        - Other trainable params (base_lr * other_lr_multiplier)
        """
        if not self.use_lora:
            # Standard: all params same lr
            return [{'params': self.parameters(), 'lr': base_lr}]
        
        # LoRA mode: separate parameter groups
        lora_params = []
        other_params = []
        frozen_params = []
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                frozen_params.append(param)
            elif 'lora_' in name:
                lora_params.append(param)
            else:
                other_params.append(param)
        
        param_groups = [
            {'params': lora_params, 'lr': base_lr * lora_lr_multiplier, 'name': 'lora'},
            {'params': other_params, 'lr': base_lr * other_lr_multiplier, 'name': 'other'},
        ]
        
        print(f"\n>> Parameter Groups:")
        print(f"   Frozen (backbone): {sum(p.numel() for p in frozen_params):,} params")
        print(f"   LoRA: {sum(p.numel() for p in lora_params):,} params (lr={base_lr * lora_lr_multiplier:.2e})")
        print(f"   Other: {sum(p.numel() for p in other_params):,} params (lr={base_lr * other_lr_multiplier:.2e})")
        
        return param_groups


# ===================== DATASET WITH CLASS BALANCING =====================

class MAFWDataset(Dataset):
    def __init__(self, split_file, video_dir, emotion_names, num_frames=16, image_size=224, transform=None):
        self.video_dir = video_dir
        self.num_frames = num_frames
        self.image_size = image_size
        self.transform = transform
        self.emotion_names = [e.lower() for e in emotion_names]
        self.emotion_to_idx = {e: i for i, e in enumerate(self.emotion_names)}

        # MAFW split format:
        # no_caption:  "00025.mp4 anger"
        # with_caption: "00025.mp4\tanger\t..."
        self.video_names = []
        self.labels = []
        self._cache = {}

        with open(split_file, 'r', encoding='utf-8', errors='ignore') as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split('\t') if '\t' in line else line.split()
                if len(parts) < 2:
                    continue
                video_name = parts[0].strip()
                emotion = parts[1].strip().lower()
                if emotion in self.emotion_to_idx:
                    self.video_names.append(video_name)
                    self.labels.append(self.emotion_to_idx[emotion])

        print(f"Loaded {len(self.video_names)} samples from {split_file}")
        
        # Print class distribution
        unique, counts = np.unique(self.labels, return_counts=True)
        print("\n>> Class Distribution:")
        print("="*60)
        for cls, count in zip(unique, counts):
            status = "[OK]" if count > 500 else "[!]" if count > 200 else "[X]"  
            print(f"  {status} {self.emotion_names[cls]:12s}: {count:4d} samples ({count/len(self.labels)*100:5.1f}%)")
        print("="*60)

        # Pre-build video index to avoid per-worker lazy full tree scan on first miss
        self._video_index = {}
        for root, _, files in os.walk(self.video_dir):
            for file_name in files:
                if file_name.lower().endswith(('.mp4', '.avi')):
                    self._video_index[file_name] = os.path.join(root, file_name)
        print(f"   Video index built: {len(self._video_index)} clips found under {self.video_dir}")

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        name = str(self.video_names[idx])
        label = int(self.labels[idx])
        frames = self._load_video(name)
        if self.transform:
            frames = torch.stack([self.transform(image=f)['image'] for f in frames])
        else:
            frames = torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2).float() / 255.0
        return frames, label

    def _find_video(self, name):
        if name in self._cache:
            return self._cache[name]

        base = str(name).strip()
        if '.' in base:
            stem = os.path.splitext(base)[0]
            candidates = [base, f"{stem}.mp4", f"{stem}.avi"]
        else:
            candidates = [f"{base}.mp4", f"{base}.avi", base]

        for candidate in candidates:
            path = os.path.join(self.video_dir, candidate)
            if os.path.exists(path):
                self._cache[name] = path
                return path

        # Fallback: indexed lookup (for nested extracted folders)
        for candidate in candidates:
            file_name = os.path.basename(candidate)
            if file_name in self._video_index:
                self._cache[name] = self._video_index[file_name]
                return self._cache[name]

        return None

    def _load_video(self, name):
        path = self._find_video(name)
        empty = [np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)] * self.num_frames
        if not path or not os.path.exists(path):
            return empty
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return empty
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return empty
        if total >= self.num_frames:
            indices = np.linspace(0, total - 1, self.num_frames, dtype=int)
        else:
            indices = list(range(total)) + [total - 1] * (self.num_frames - total)
        frames = []
        for idx in indices[:self.num_frames]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.image_size, self.image_size))
                frames.append(frame)
            elif frames:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
        cap.release()
        return frames[:self.num_frames]


def get_train_transform(strong_aug=True):
    """Enhanced augmentation for minority classes"""
    if strong_aug:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=20, p=0.5, border_mode=cv2.BORDER_CONSTANT),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
                A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=15, p=1.0),
            ], p=0.5),
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=5, p=1.0),
            ], p=0.3),
            A.CoarseDropout(max_holes=6, max_height=40, max_width=40, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.3, border_mode=cv2.BORDER_CONSTANT),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


def get_val_transform():
    return A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def create_balanced_sampler(dataset, num_classes, minority_oversample_factor=10, minority_class_indices=None):
    """
    Create sampler with aggressive oversampling for selected minority classes.
    """
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels, minlength=num_classes)
    minority_class_indices = set(minority_class_indices or [])
    
    weights = np.ones(len(labels), dtype=np.float64)
    
    for class_idx in range(num_classes):
        class_mask = (labels == class_idx)
        if class_counts[class_idx] == 0:
            continue
        boost_factor = minority_oversample_factor if class_idx in minority_class_indices else 1.0
        weights[class_mask] = boost_factor / class_counts[class_idx]
    
    # Normalize weights
    weights = weights / weights.sum()
    
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True
    )
    
    return sampler


def get_class_counts(dataset, num_classes):
    """Get sample count per class"""
    labels = np.array(dataset.labels)
    return np.bincount(labels, minlength=num_classes)


def create_mafw_dataloaders(data_dir, fold=1, split_variant='no_caption', batch_size=8, num_workers=4, num_frames=16,
                           image_size=224, strong_aug=True, use_balanced_sampling=True,
                           minority_oversample_factor=5, num_classes=11, video_dir_override=None):
    train_txt = os.path.join(data_dir, 'Train & Test Set', 'single', split_variant, f'set_{fold}', 'train.txt')
    val_txt = os.path.join(data_dir, 'Train & Test Set', 'single', split_variant, f'set_{fold}', 'test.txt')

    if not os.path.exists(train_txt):
        raise FileNotFoundError(f"Train split not found: {train_txt}")
    if not os.path.exists(val_txt):
        raise FileNotFoundError(f"Validation split not found: {val_txt}")

    video_presence_cache = {}

    def has_any_video(folder):
        if not folder or not os.path.exists(folder):
            return False
        if folder in video_presence_cache:
            return video_presence_cache[folder]

        # Fast path: immediate files
        try:
            with os.scandir(folder) as it:
                for entry in it:
                    if entry.is_file() and entry.name.lower().endswith(('.mp4', '.avi')):
                        video_presence_cache[folder] = True
                        return True
        except OSError:
            video_presence_cache[folder] = False
            return False

        # Fallback: recursive search with early exit
        for _, _, files in os.walk(folder):
            if any(f.lower().endswith(('.mp4', '.avi')) for f in files):
                video_presence_cache[folder] = True
                return True
        video_presence_cache[folder] = False
        return False

    video_dir = None

    # 1) User override has highest priority
    if video_dir_override:
        if not os.path.exists(video_dir_override):
            raise FileNotFoundError(f"--video_dir does not exist: {video_dir_override}")
        if has_any_video(video_dir_override):
            video_dir = video_dir_override
        else:
            raise FileNotFoundError(
                f"--video_dir exists but no .mp4/.avi found under: {video_dir_override}"
            )

    # 2) Auto-detect common clip folders that actually contain videos
    if video_dir is None:
        candidates = [
            os.path.join(data_dir, 'data', 'clips'),
            os.path.join(data_dir, 'clips'),
            os.path.join(data_dir, 'data', 'clip'),
            os.path.join(data_dir, 'clip'),
        ]
        for vd in candidates:
            if has_any_video(vd):
                video_dir = vd
                break

    # 3) Fallback: scan whole dataset root for first folder containing videos
    if video_dir is None:
        for root, _, files in os.walk(data_dir):
            if any(f.lower().endswith(('.mp4', '.avi')) for f in files):
                video_dir = root
                break

    if video_dir is None:
        raise FileNotFoundError(
            f"No extracted .mp4/.avi files found under dataset root: {data_dir}. "
            f"Detected split files are present, but clips appear not extracted. "
            f"You may extract clips first or pass --video_dir to the extracted clips folder."
        )

    emotion_names = MAFW_SINGLE_EMOTIONS[:num_classes]
    train_ds = MAFWDataset(train_txt, video_dir, emotion_names, num_frames, image_size, get_train_transform(strong_aug))
    val_ds = MAFWDataset(val_txt, video_dir, emotion_names, num_frames, image_size, get_val_transform())
    class_counts = get_class_counts(train_ds, num_classes)
    tracked_minority_indices = [
        i for i in MAFW_MINORITY_INDICES
        if i < num_classes and class_counts[i] > 0
    ]
    
    # Create balanced sampler for training
    if use_balanced_sampling:
        train_sampler = create_balanced_sampler(
            train_ds,
            num_classes=num_classes,
            minority_oversample_factor=minority_oversample_factor,
            minority_class_indices=tracked_minority_indices,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler, 
                                 num_workers=num_workers, pin_memory=True, drop_last=True, 
                                 persistent_workers=num_workers > 0)
        tracked_names = [emotion_names[i] for i in tracked_minority_indices]
        print(f"\n>> Using balanced sampling with {minority_oversample_factor}x boost for: {tracked_names}")
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                                 num_workers=num_workers, pin_memory=True, drop_last=True, 
                                 persistent_workers=num_workers > 0)
        print(f"\n[WARNING] Using standard random sampling (NOT recommended)")
    
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, 
                           pin_memory=True, persistent_workers=num_workers > 0)

    return train_loader, val_loader, class_counts, emotion_names, tracked_minority_indices


# ===================== EMA =====================

class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.model = model
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self):
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                if not torch.isnan(v).any():
                    self.shadow[k].mul_(self.decay).add_(v, alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=False)


# ===================== UTILS =====================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cosine_warmup_scheduler(optimizer, warmup, total_epochs, min_lr, base_lr):
    def lr_lambda(epoch):
        if epoch < warmup:
            return float(epoch + 1) / float(max(1, warmup))
        progress = (epoch - warmup) / float(max(1, total_epochs - warmup))
        return min_lr / base_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (1 - min_lr / base_lr)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def calculate_metrics(all_preds, all_labels, num_classes):
    war = (all_preds == all_labels).mean()
    
    class_correct = np.zeros(num_classes)
    class_total = np.zeros(num_classes)
    
    for i in range(num_classes):
        mask = all_labels == i
        if mask.sum() > 0:
            class_correct[i] = (all_preds[mask] == i).sum()
            class_total[i] = mask.sum()
    
    class_recall = np.divide(class_correct, class_total, out=np.zeros_like(class_correct), where=class_total != 0)
    uar = class_recall.mean()
    
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    
    return {
        'war': war,
        'uar': uar,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'class_recall': class_recall
    }


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    return obj


# ===================== TRAINING =====================

def train_one_epoch(model, ema_model, loader, optimizer, scaler, device, epoch,
                    lambda_align, lambda_temp,
                    lambda_geometry, lambda_au_reg, lambda_apex, lambda_diversity,
                    grad_clip, mixed_precision, ce_loss_fn, num_classes):
    model.train()
    total_loss = 0.0
    total_geometry_loss = 0.0
    total_align_loss = 0.0
    n_batches = 0
    pbar = tqdm(loader, desc=f"Train Epoch {epoch}")

    all_preds = []
    all_labels = []

    for videos, labels in pbar:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=mixed_precision):
            logits, extra = model(videos, labels)
            ce_loss = ce_loss_fn(logits, labels)
            loss = (
                ce_loss
                + lambda_align * extra.get("align", 0.0)
                + lambda_temp * extra.get("temp_smooth", 0.0)
                + lambda_geometry * extra.get("geometry", 0.0)
                + lambda_au_reg * extra.get("au_reg", 0.0)
                + lambda_apex * extra.get("apex_entropy", 0.0)
                + lambda_diversity * extra.get("diversity", 0.0)
            )

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: NaN/Inf loss detected, skipping batch")
            continue

        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        ema_model.update()
        total_loss += loss.item()
        g = extra.get("geometry", 0.0)
        a = extra.get("align", 0.0)
        total_geometry_loss += (g.item() if hasattr(g, 'item') else float(g))
        total_align_loss += (a.item() if hasattr(a, 'item') else float(a))
        n_batches += 1

        _, preds = logits.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix(loss=f"{total_loss / (pbar.n + 1):.4f}")

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    metrics = calculate_metrics(all_preds, all_labels, num_classes)
    metrics['loss'] = total_loss / max(1, len(loader))
    metrics['geometry_loss'] = total_geometry_loss / max(1, n_batches)
    metrics['align_loss'] = total_align_loss / max(1, n_batches)
    metrics['preds'] = all_preds
    metrics['labels'] = all_labels

    return metrics


@torch.no_grad()
def evaluate(model, loader, device, mixed_precision, ce_loss_fn, num_classes):
    model.eval()
    total_loss = 0.0
    preds, gts = [], []
    
    for videos, labels in tqdm(loader, desc="Val"):
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=mixed_precision):
            logits, _ = model(videos, labels=None)
            loss = ce_loss_fn(logits, labels)
        total_loss += loss.item()
        preds.append(torch.argmax(logits, dim=1).cpu())
        gts.append(labels.cpu())
    
    preds = torch.cat(preds).numpy()
    gts = torch.cat(gts).numpy()
    
    metrics = calculate_metrics(preds, gts, num_classes)
    metrics['loss'] = total_loss / max(1, len(loader))
    metrics['preds'] = preds
    metrics['labels'] = gts
    
    return metrics


# ===================== VISUALIZATION =====================

def plot_training_curves(history, save_path, epoch):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Training Progress (Epoch {epoch})', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(epochs, history['train_uar'], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, history['val_uar'], 'r-', label='Val', linewidth=2)
    axes[0, 1].axhline(y=max(history['val_uar']), color='g', linestyle='--', alpha=0.5, label=f'Best: {max(history["val_uar"]):.4f}')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('UAR')
    axes[0, 1].set_title('UAR (Unweighted Average Recall)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(epochs, history['train_war'], 'b-', label='Train', linewidth=2)
    axes[1, 0].plot(epochs, history['val_war'], 'r-', label='Val', linewidth=2)
    axes[1, 0].axhline(y=max(history['val_war']), color='g', linestyle='--', alpha=0.5, label=f'Best: {max(history["val_war"]):.4f}')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('WAR')
    axes[1, 0].set_title('WAR (Weighted Average Recall)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(epochs, history['lr'], 'g-', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, emotion_dict, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)

    n = len(emotion_dict)
    fig_size = max(12, n * 1.2)
    plt.figure(figsize=(fig_size, fig_size * 0.9))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
               xticklabels=[emotion_dict[i] for i in range(len(emotion_dict))],
               yticklabels=[emotion_dict[i] for i in range(len(emotion_dict))],
               cbar_kws={'label': 'Normalized Count'},
               square=True, linewidths=0.5)
    
    plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_class_performance(class_recalls, emotion_dict, save_path, minority_indices=None):
    """Plot per-class recall with optional highlighting for minority indices."""
    n = len(emotion_dict)
    fig_width = max(12, n * 1.3)
    plt.figure(figsize=(fig_width, 7))
    emotions = [emotion_dict[i] for i in range(len(emotion_dict))]
    minority_indices = set(minority_indices or [])
    
    # Color code: Green > 50%, Orange 30-50%, Red < 30%
    colors = []
    for i, r in enumerate(class_recalls):
        if i in minority_indices:
            colors.append('#e74c3c' if r < 0.3 else '#f39c12' if r < 0.5 else '#2ecc71')
        else:
            colors.append('#3498db')
    
    bars = plt.bar(emotions, class_recalls, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    plt.axhline(y=class_recalls.mean(), color='purple', linestyle='--', linewidth=2.5, label=f'Mean UAR: {class_recalls.mean():.4f}')
    
    # Add value labels
    for bar, recall in zip(bars, class_recalls):
        height = bar.get_height()
        label = f'{recall:.3f}'
        color = 'red' if recall < 0.3 else 'orange' if recall < 0.5 else 'green'
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                label,
                ha='center', va='bottom', fontsize=11, fontweight='bold', color=color)
    
    plt.xlabel('Emotion Class', fontsize=13, fontweight='bold')
    plt.ylabel('Recall', fontsize=13, fontweight='bold')
    if minority_indices:
        plt.title('Per-Class Recall Performance (Minority classes highlighted)', fontsize=14, fontweight='bold')
    else:
        plt.title('Per-Class Recall Performance', fontsize=14, fontweight='bold')
    plt.ylim(0, 1.1)
    plt.legend(fontsize=11)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ===================== MAIN =====================

def main():
    parser = argparse.ArgumentParser(description='Temporal Action Unit Anchor with CLASS-BALANCED training for MAFW')
    
    # Dataset
    parser.add_argument('--data_root', type=str, 
                       default=f'{os.environ.get("FER_ROOT", ".")}/dataset/Dynamic/MAFW',
                       help='Path to MAFW dataset')
    parser.add_argument('--output_dir', type=str, default=f'{os.environ.get("FER_ROOT", ".")}/OUTPUT_MAFW_ABLATION',
                       help='Output directory')
    parser.add_argument('--fold', type=int, default=4, help='Cross-validation fold (1-5)')
    parser.add_argument('--split_variant', type=str, default='no_caption', choices=['no_caption', 'with_caption'],
                       help='MAFW split variant under Train & Test Set/single')
    parser.add_argument('--video_dir', type=str, default=None,
                       help='Optional override path to extracted clip folder')
    parser.add_argument('--all_folds', action='store_true', default=False,
                       help='Run all 5 folds sequentially in one command')
    
    # Model architecture - RECOMMEND EfficientNetV2-s or ViT-L/14 with LoRA
    parser.add_argument('--backbone', type=str, default='efficientnetv2_s',
                       choices=['efficientnetv2_s', 'efficientnetv2_m', 'convnext_tiny', 'convnext_small',
                               'vit_base_patch16_224', 'vit_base_patch16_clip',
                               'vit_large_patch14_224', 'vit_large_patch14_clip'],
                       help='Backbone architecture (ViT works best with LoRA)')
    parser.add_argument('--num_classes', type=int, default=11,
                       help='Number of MAFW single-expression classes to use (default: 11)')
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--ssm_layers', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.35)  # Increased dropout
    
    # Week 1 Enhancements
    parser.add_argument('--use_lora', action='store_true', default=False,
                       help='Enable LoRA adaptation for backbone (4%% trainable params)')
    parser.add_argument('--lora_r', type=int, default=8,
                       help='LoRA rank (lower = fewer params, 8 is optimal)')
    parser.add_argument('--lora_alpha', type=int, default=32,
                       help='LoRA scaling factor (typically 4*r)')
    parser.add_argument('--use_asymmetric_temporal', action='store_true', default=False,
                       help='Enable asymmetric temporal fusion (Mamba+Transformer)')
    parser.add_argument('--transformer_layers', type=int, default=2,
                       help='Number of transformer layers in asymmetric fusion')
    parser.add_argument('--num_prototypes', type=int, default=3,
                       help='Number of AU-guided prototypes per class (K)')
    
    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    
    # Loss configuration
    parser.add_argument('--loss_type', type=str, default='ce', choices=['ce', 'focal', 'cb'],
                       help='Loss function: ce (CrossEntropy), focal (Focal Loss), or cb (Class-Balanced)')
    parser.add_argument('--focal_gamma', type=float, default=2.0, help='Focal loss gamma (2.0 = balanced, 2.5 = aggressive)')
    parser.add_argument('--cb_beta', type=float, default=0.9999, help='Class-balanced loss beta')
    
    # Loss weights
    parser.add_argument('--lambda_align', type=float, default=1.5)
    parser.add_argument('--lambda_temp', type=float, default=0.5)
    parser.add_argument('--lambda_geometry', type=float, default=0.5,
                       help='Weight for AU geometry loss')
    parser.add_argument('--lambda_au_reg', type=float, default=0.3,
                       help='Weight for AU prior KL loss')
    parser.add_argument('--lambda_apex', type=float, default=0.2,
                       help='Weight for apex entropy loss')
    parser.add_argument('--lambda_diversity', type=float, default=0.1,
                       help='Weight for prototype diversity loss')

    # Class balancing (DISABLED by default - causes overfitting to minority classes)
    parser.add_argument('--balanced_sampling', action='store_true', default=False,
                       help='Use weighted random sampling for class balance (NOT recommended)')
    parser.add_argument('--minority_oversample', type=int, default=5,
                       help='Oversample factor for tracked minority classes (5x = balanced, 10x+ = aggressive)')
    
    # Regularization
    parser.add_argument('--ema_decay', type=float, default=0.9995)
    parser.add_argument('--strong_aug', action='store_true', default=True)
    parser.add_argument('--early_stopping_patience', type=int, default=15)
    parser.add_argument('--early_stop_with_minority', action='store_true', default=False,
                       help='Also reset early stopping patience when tracked minority mean recall improves')

    # Two-phase training (AU warmup → Mamba convergence → joint fine-tune)
    parser.add_argument('--two_phase', action='store_true', default=False,
                       help='Enable two-phase training: Phase1=AU warmup (Mamba frozen), '
                            'Phase2=Mamba convergence (AU frozen), Phase3=joint fine-tune')
    parser.add_argument('--phase1_epochs', type=int, default=15,
                       help='Max epochs for Phase 1 (AU warmup). Early exit when geometry_loss plateaus.')
    parser.add_argument('--phase1_patience', type=int, default=5,
                       help='Phase 1 stops early if geometry_loss does not improve for this many epochs')
    parser.add_argument('--phase2_epochs', type=int, default=20,
                       help='Max epochs for Phase 2 (Mamba convergence, AU frozen)')
    parser.add_argument('--phase2_patience', type=int, default=7,
                       help='Phase 2 stops early if val_UAR does not improve for this many epochs')

    # System
    parser.add_argument('--mixed_precision', action='store_true', default=True)
    parser.add_argument('--seed', type=int, default=42)

    # ── Ablation switches ─────────────────────────────────────────────────────
    parser.add_argument('--no_lora', dest='ablate_lora', action='store_true', default=False,
                       help='[ABLATION] Disable LoRA adapters (noLoRA variant)')
    parser.add_argument('--no_au', dest='ablate_au', action='store_true', default=False,
                       help='[ABLATION] Disable AU prototype bank (noAU variant)')
    parser.add_argument('--no_mamba', dest='ablate_mamba', action='store_true', default=False,
                       help='[ABLATION] Disable Mamba temporal blocks (noMamba variant)')
    parser.add_argument('--AU', dest='ablate_au_legacy', action='store_true', default=False,
                       help='[DEPRECATED] Use --no_au instead')
    parser.add_argument('--mamba', dest='ablate_mamba_legacy', action='store_true', default=False,
                       help='[DEPRECATED] Use --no_mamba instead')

    args = parser.parse_args()

    if getattr(args, 'ablate_au_legacy', False):
        print("[DEPRECATION WARNING] --AU is deprecated. Use --no_au. Treating as --no_au.")
        args.ablate_au = True
    if getattr(args, 'ablate_mamba_legacy', False):
        print("[DEPRECATION WARNING] --mamba is deprecated. Use --no_mamba. Treating as --no_mamba.")
        args.ablate_mamba = True

    # Convenience mode: run all folds (1-5) in one command
    if args.all_folds:
        script_path = os.path.abspath(__file__)
        original_args = sys.argv[1:]

        # Remove --all_folds and any user-provided --fold from child commands
        passthrough_args = []
        i = 0
        while i < len(original_args):
            token = original_args[i]
            if token == '--all_folds':
                i += 1
                continue
            if token == '--fold':
                i += 2
                continue
            passthrough_args.append(token)
            i += 1

        print("=" * 80)
        print("RUNNING ALL 5 FOLDS SEQUENTIALLY")
        print("=" * 80)

        fold_return_codes = {}
        for fold in range(1, 6):
            cmd = [sys.executable, script_path, '--fold', str(fold)] + passthrough_args
            print(f"\n[ALL_FOLDS] Starting fold {fold}: {' '.join(cmd)}")
            result = subprocess.run(cmd)
            fold_return_codes[fold] = result.returncode
            if result.returncode == 0:
                print(f"[ALL_FOLDS] Fold {fold} finished successfully.")
            else:
                print(f"[ALL_FOLDS] Fold {fold} failed with exit code {result.returncode}.")

        print("\n" + "=" * 80)
        print("ALL_FOLDS SUMMARY")
        print("=" * 80)
        for fold in range(1, 6):
            status = "OK" if fold_return_codes[fold] == 0 else f"FAIL ({fold_return_codes[fold]})"
            print(f"Fold {fold}: {status}")

        failed = [f for f, rc in fold_return_codes.items() if rc != 0]
        if failed:
            raise SystemExit(1)
        return
    
    # Effective component switches after applying ablation flags
    enable_lora  = args.use_lora and (not args.ablate_lora)
    enable_mamba = not args.ablate_mamba
    enable_au    = not args.ablate_au

    if not enable_au:
        args.lambda_align = 0.0
        args.lambda_temp = 0.0
        args.lambda_geometry = 0.0
        args.lambda_au_reg = 0.0
        args.lambda_apex = 0.0
        args.lambda_diversity = 0.0

    use_two_phase = args.two_phase and enable_mamba and enable_au

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    timestamp = datetime.now().strftime('%d%m%Y_%H%M%S')

    # Output directory with ablation flags
    enhancements = []
    if enable_lora:
        enhancements.append(f'lora_r{args.lora_r}')
    if args.use_asymmetric_temporal:
        enhancements.append('asymm')
    if args.ablate_lora:
        enhancements.append('noLoRA')
    if args.ablate_mamba:
        enhancements.append('noMamba')
    if args.ablate_au:
        enhancements.append('noAU')
    enhancement_str = '_' + '_'.join(enhancements) if enhancements else ''

    output_dir = os.path.join(args.output_dir,
                             f'{args.backbone}_{args.loss_type}_minboost{args.minority_oversample}x{enhancement_str}_fold{args.fold}_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir, 'training_log.txt')

    def log(message):
        print(message)
        with open(log_file, 'a') as f:
            f.write(message + '\n')

    log("="*80)
    log("AU-MambaFER ABLATION STUDY — MAFW")
    log("="*80)
    log(f"Backbone: {args.backbone.upper()}")
    log(f"Loss Function: {args.loss_type.upper()}")
    log(f"Minority Oversample: {args.minority_oversample}x")
    log(f"Focal Gamma: {args.focal_gamma}")
    log(f"Prototypes per class (K): {args.num_prototypes}")
    log(f"Lambda - align/temp/geometry/au_reg/apex/diversity: "
        f"{args.lambda_align}/{args.lambda_temp}/{args.lambda_geometry}/{args.lambda_au_reg}/"
        f"{args.lambda_apex}/{args.lambda_diversity}")
    if enable_lora:
        log(f"[LORA] ENABLED (r={args.lora_r}, alpha={args.lora_alpha})")
    elif args.use_lora and args.ablate_lora:
        log("[ABLATION] LoRA disabled with --no_lora")
    if args.ablate_mamba:
        log("[ABLATION] Mamba temporal blocks disabled with --no_mamba")
    if args.ablate_au:
        log("[ABLATION] AU prototype bank disabled with --no_au")
    if args.use_asymmetric_temporal:
        log(f"[ASYMM] Asymmetric Temporal ENABLED ({args.transformer_layers} transformer layers)")
    if use_two_phase:
        log(f"[TWO-PHASE] Phase1={args.phase1_epochs}ep(patience={args.phase1_patience}) "
            f"→ Phase2={args.phase2_epochs}ep(patience={args.phase2_patience}) → Phase3=joint")
    log("="*80)
    log(f"\nOutput: {output_dir}")
    log(f"Device: {device}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data with balanced sampling
    log("\n" + "="*80)
    log("LOADING DATA WITH CLASS BALANCING")
    log("="*80)
    train_loader, val_loader, class_counts, emotion_names, tracked_minority_indices = create_mafw_dataloaders(
        args.data_root,
        fold=args.fold,
        split_variant=args.split_variant,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_frames=args.num_frames,
        image_size=args.image_size,
        strong_aug=args.strong_aug,
        use_balanced_sampling=args.balanced_sampling,
        minority_oversample_factor=args.minority_oversample,
        num_classes=args.num_classes,
        video_dir_override=args.video_dir,
    )

    # Keep model/head/output dimensions aligned with effective dataset classes
    effective_num_classes = len(emotion_names)
    emotion_dict = {i: name.capitalize() for i, name in enumerate(emotion_names)}
    
    log(f"\n>> Original class counts: {class_counts}")
    if tracked_minority_indices:
        tracked_msg = ', '.join(
            f"{emotion_names[i]}: {class_counts[i]}" for i in tracked_minority_indices
        )
        log(f"[!] Tracked minority classes: {tracked_msg}")

    # Create model
    log("\n" + "="*80)
    log("CREATING MODEL")
    log("="*80)
    model = TemporalActionUnitAnchor(
        num_classes=effective_num_classes,
        num_frames=args.num_frames,
        d_model=args.d_model,
        ssm_layers=args.ssm_layers,
        backbone=args.backbone,
        dropout=args.dropout,
        use_lora=enable_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_asymmetric_temporal=args.use_asymmetric_temporal,
        transformer_layers=args.transformer_layers,
        num_prototypes=args.num_prototypes,
        use_mamba=enable_mamba,
        use_au=enable_au,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    log(f"Total parameters: {total_params:,}")
    log(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    if enable_lora:
        log(f"Frozen parameters: {frozen_params:,} ({frozen_params/total_params*100:.1f}%)")
        lora_params = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n and p.requires_grad)
        log(f"LoRA parameters: {lora_params:,} ({lora_params/trainable_params*100:.1f}% of trainable)")

    # EMA
    ema_helper = EMAModel(model, decay=args.ema_decay)

    # Optimizer with parameter groups (LoRA-aware)
    if enable_lora:
        param_groups = model.get_param_groups(args.learning_rate, lora_lr_multiplier=1.0, other_lr_multiplier=1.0)
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999),
        )
    
    scheduler = cosine_warmup_scheduler(
        optimizer,
        warmup=args.warmup_epochs,
        total_epochs=args.epochs,
        min_lr=args.min_lr,
        base_lr=args.learning_rate,
    )
    
    # Loss function
    log("\n" + "="*80)
    log("LOSS FUNCTION CONFIGURATION")
    log("="*80)
    
    if args.loss_type == 'ce':
        # Standard Cross-Entropy Loss (RECOMMENDED - works best!)
        log("Standard Cross-Entropy Loss (no class weighting)")
        ce_loss_fn = nn.CrossEntropyLoss()
    elif args.loss_type == 'focal':
        # Focal Loss with effective number-based class weights
        effective_num = 1.0 - np.power(0.9999, class_counts)
        effective_num = np.where(class_counts > 0, effective_num, 1.0)
        alpha = (1.0 - 0.9999) / effective_num
        alpha[class_counts == 0] = 0.0
        if alpha.sum() <= 0:
            alpha = np.ones_like(alpha, dtype=np.float64)
        alpha = alpha / alpha.sum() * effective_num_classes
        
        # Extra boost for dynamically tracked minority classes
        for idx in tracked_minority_indices:
            alpha[idx] *= 1.5
        alpha = alpha / alpha.sum() * effective_num_classes
        
        log(f"Focal Loss Configuration:")
        log(f"  Gamma: {args.focal_gamma} (higher = more focus on hard examples)")
        log(f"  Class weights (alpha):")
        for i, (name, weight) in enumerate(zip(emotion_names, alpha)):
            status = "[*]" if i in tracked_minority_indices else "   "
            log(f"    {status} {name:10s}: {weight:.4f}")
        
        ce_loss_fn = FocalLoss(
            alpha=torch.FloatTensor(alpha).to(device),
            gamma=args.focal_gamma,
            label_smoothing=0.0  # No label smoothing with focal loss
        )
    else:
        # Class-Balanced Loss
        log(f"Class-Balanced Loss - Beta: {args.cb_beta}, Gamma: {args.focal_gamma}")
        ce_loss_fn = ClassBalancedFocalLoss(
            samples_per_class=class_counts,
            num_classes=effective_num_classes,
            beta=args.cb_beta,
            gamma=args.focal_gamma
        )
    
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision)

    # Multi-metric early stopping: stop when selected metrics all plateau
    es_min_delta = 0.0005
    es_no_improve_epochs = 0
    es_best_uar = -float('inf')
    es_best_war = -float('inf')
    es_best_minority = -float('inf')

    if tracked_minority_indices:
        tracked_minority_names = [emotion_names[i] for i in tracked_minority_indices]
    else:
        tracked_minority_indices = []
        tracked_minority_names = []
        log("[WARNING] No tracked minority classes found with samples in this fold. Minority tracking disabled for this fold.")

    # Best-by-UAR tracker
    best_uar = 0.0
    best_uar_epoch = 0
    best_uar_war = 0.0
    best_uar_minority_recalls = []

    # Best-by-WAR tracker
    best_war = 0.0
    best_war_epoch = 0
    best_war_uar = 0.0
    best_war_minority_recalls = []
    
    history: Dict[str, Any] = {
        "train_loss": [], "val_loss": [],
        "train_uar": [], "val_uar": [],
        "train_war": [], "val_war": [],
        "lr": [],
        "minority_recalls": [],
        "minority_mean_recall": [],
        # — extended fields for remake_plots.py —
        "val_class_recall": [],
        "train_class_recall": [],
        "geometry_loss": [],
        "align_loss": [],
        "epoch_phase": [],
    }

    # Capture confusion matrix at best-UAR and best-WAR epochs
    best_uar_confusion_matrix: list = []
    best_uar_class_recall: list = []
    best_war_confusion_matrix: list = []
    best_war_class_recall: list = []

    log("\n" + "="*80)
    if tracked_minority_names:
        log(f"STARTING TRAINING - WATCH MINORITY RECALLS: {', '.join([n.upper() for n in tracked_minority_names])}!")
    else:
        log("STARTING TRAINING - MINORITY TRACKING DISABLED FOR THIS FOLD")
    log("="*80 + "\n")

    # ── Two-phase training state ─────────────────────────────────────────────
    # use_two_phase already set above: args.two_phase AND enable_mamba AND enable_au
    current_phase = 1 if use_two_phase else 3
    phase1_no_improve = 0
    phase2_no_improve = 0
    phase1_best_geo = float('inf')
    phase2_best_uar = -float('inf')

    if use_two_phase:
        n_frozen = model.freeze_mamba()
        log(f"[PHASE 1] AU Warmup: Mamba frozen ({n_frozen:,} params). "
            f"Training AU prototype bank for up to {args.phase1_epochs} epochs.")
    # ────────────────────────────────────────────────────────────────────────

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # ── Phase transitions ────────────────────────────────────────────────
        if use_two_phase:
            if current_phase == 1 and epoch > args.phase1_epochs:
                current_phase = 2
                n_unfrz = model.unfreeze_mamba()
                n_frz   = model.freeze_au_head()
                log(f"\n[PHASE 2] Mamba Convergence: AU head frozen ({n_frz:,} params), "
                    f"Mamba unfrozen ({n_unfrz:,} params).")
            if current_phase == 2 and (epoch > args.phase1_epochs + args.phase2_epochs):
                current_phase = 3
                n_unfrz = model.unfreeze_au_head()
                log(f"\n[PHASE 3] Joint Fine-Tune: AU head unfrozen ({n_unfrz:,} params).")
        # ────────────────────────────────────────────────────────────────────

        train_metrics = train_one_epoch(
            model, ema_helper, train_loader, optimizer, scaler, device, epoch,
            args.lambda_align, args.lambda_temp,
            args.lambda_geometry, args.lambda_au_reg, args.lambda_apex, args.lambda_diversity,
            args.grad_clip, args.mixed_precision, ce_loss_fn, effective_num_classes
        )

        # ── Phase 1 geometry-based early exit ───────────────────────────────
        if use_two_phase and current_phase == 1:
            geo = train_metrics.get('geometry_loss', float('inf'))
            if geo < phase1_best_geo - 1e-4:
                phase1_best_geo = geo
                phase1_no_improve = 0
            else:
                phase1_no_improve += 1
            log(f"[PHASE 1] geometry_loss={geo:.5f}  best={phase1_best_geo:.5f}  "
                f"no_improve={phase1_no_improve}/{args.phase1_patience}")
            if phase1_no_improve >= args.phase1_patience:
                log(f"[PHASE 1] geometry_loss converged. Switching to Phase 2.")
                current_phase = 2
                n_unfrz = model.unfreeze_mamba()
                n_frz   = model.freeze_au_head()
                log(f"[PHASE 2] Mamba unfrozen ({n_unfrz:,} params), AU head frozen ({n_frz:,} params).")
                args.phase1_epochs = epoch
        # ────────────────────────────────────────────────────────────────────

        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']

        # Evaluate with EMA
        eval_model = TemporalActionUnitAnchor(
            num_classes=effective_num_classes,
            num_frames=args.num_frames,
            d_model=args.d_model,
            ssm_layers=args.ssm_layers,
            backbone=args.backbone,
            dropout=args.dropout,
            use_lora=enable_lora,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            use_asymmetric_temporal=args.use_asymmetric_temporal,
            transformer_layers=args.transformer_layers,
            num_prototypes=args.num_prototypes,
            use_mamba=enable_mamba,
            use_au=enable_au,
        ).to(device)
        ema_helper.copy_to(eval_model)
        val_metrics = evaluate(eval_model, val_loader, device, args.mixed_precision, ce_loss_fn, effective_num_classes)
        del eval_model
        
        epoch_time = time.time() - epoch_start

        # Update history
        history["train_loss"].append(train_metrics['loss'])
        history["val_loss"].append(val_metrics['loss'])
        history["train_uar"].append(train_metrics['uar'])
        history["val_uar"].append(val_metrics['uar'])
        history["train_war"].append(train_metrics['war'])
        history["val_war"].append(val_metrics['war'])
        history["lr"].append(current_lr)
        minority_recalls = [float(val_metrics['class_recall'][i]) for i in tracked_minority_indices]
        history["minority_recalls"].append(minority_recalls)
        history["minority_mean_recall"].append(float(np.mean(minority_recalls)) if minority_recalls else 0.0)
        # extended
        history["val_class_recall"].append([float(x) for x in val_metrics['class_recall']])
        history["train_class_recall"].append([float(x) for x in train_metrics['class_recall']])
        history["geometry_loss"].append(float(train_metrics.get('geometry_loss', 0.0)))
        history["align_loss"].append(float(train_metrics.get('align_loss', 0.0)))
        history["epoch_phase"].append(current_phase)

        # Save best-UAR model
        if val_metrics['uar'] > best_uar:
            best_uar = val_metrics['uar']
            best_uar_epoch = epoch
            best_uar_war = val_metrics['war']
            best_uar_minority_recalls = [float(val_metrics['class_recall'][i]) for i in tracked_minority_indices]
            best_uar_class_recall = [float(x) for x in val_metrics['class_recall']]
            _cm = confusion_matrix(np.asarray(val_metrics['labels']), np.asarray(val_metrics['preds']))
            best_uar_confusion_matrix = _cm.tolist()

            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema_helper.shadow,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": vars(args),
                "monitor": "uar",
                "monitor_value": best_uar,
                "uar": best_uar,
                "war": best_uar_war,
                "minority_indices": tracked_minority_indices,
                "minority_names": tracked_minority_names,
                "minority_recalls": best_uar_minority_recalls,
                "minority_mean_recall": float(np.mean(best_uar_minority_recalls)) if best_uar_minority_recalls else 0.0,
            }
            torch.save(ckpt, os.path.join(output_dir, f"best_uar_model_fold{args.fold}.pth"))
            log(f"*** New best UAR! UAR: {best_uar:.4f}, WAR: {best_uar_war:.4f}")
            if best_uar_minority_recalls:
                minority_msg = ", ".join(
                    f"{tracked_minority_names[i].capitalize()}: {best_uar_minority_recalls[i]:.4f}"
                    for i in range(len(tracked_minority_names))
                )
                log(f"   {minority_msg}")

        # Save best-WAR model
        if val_metrics['war'] > best_war:
            best_war = val_metrics['war']
            best_war_epoch = epoch
            best_war_uar = val_metrics['uar']
            best_war_minority_recalls = [float(val_metrics['class_recall'][i]) for i in tracked_minority_indices]
            best_war_class_recall = [float(x) for x in val_metrics['class_recall']]
            _cm = confusion_matrix(np.asarray(val_metrics['labels']), np.asarray(val_metrics['preds']))
            best_war_confusion_matrix = _cm.tolist()

            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema_helper.shadow,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": vars(args),
                "monitor": "war",
                "monitor_value": best_war,
                "uar": best_war_uar,
                "war": best_war,
                "minority_indices": tracked_minority_indices,
                "minority_names": tracked_minority_names,
                "minority_recalls": best_war_minority_recalls,
                "minority_mean_recall": float(np.mean(best_war_minority_recalls)) if best_war_minority_recalls else 0.0,
            }
            torch.save(ckpt, os.path.join(output_dir, f"best_war_model_fold{args.fold}.pth"))
            log(f"*** New best WAR! WAR: {best_war:.4f}, UAR: {best_war_uar:.4f}")
            if best_war_minority_recalls:
                minority_msg = ", ".join(
                    f"{tracked_minority_names[i].capitalize()}: {best_war_minority_recalls[i]:.4f}"
                    for i in range(len(tracked_minority_names))
                )
                log(f"   {minority_msg}")

        # Logging
        log(f"\nEpoch {epoch}/{args.epochs}")
        log("-"*80)
        log(f"Train - Loss: {train_metrics['loss']:.4f}, UAR: {train_metrics['uar']:.4f}, WAR: {train_metrics['war']:.4f}")
        log(f"Val   - Loss: {val_metrics['loss']:.4f}, UAR: {val_metrics['uar']:.4f}, WAR: {val_metrics['war']:.4f}")
        log(
            f"Time: {epoch_time:.2f}s, LR: {current_lr:.6f}, "
            f"Best UAR: {best_uar:.4f} @ epoch {best_uar_epoch}, "
            f"Best WAR: {best_war:.4f} @ epoch {best_war_epoch}"
        )
        
        # Per-class recalls
        log(f"Val Class Recalls: {np.array2string(val_metrics['class_recall'], precision=3, separator=', ')}")
        
        # Highlight minority classes
        minority_msg = []
        for idx in tracked_minority_indices:
            r = float(val_metrics['class_recall'][idx])
            status = "[+]" if r > 0.4 else "[!]" if r > 0.2 else "[-]"
            minority_msg.append(f"{status} {emotion_names[idx].capitalize()}: {r:.3f}")
        if minority_msg:
            log(f">>> MINORITY CLASSES: {' | '.join(minority_msg)} <<<")
        else:
            log(">>> MINORITY CLASSES: DISABLED (no tracked minority samples in this fold) <<<")
        
        # Visualizations
        # Save confusion matrix for every epoch
        plot_confusion_matrix(
            val_metrics['labels'],
            val_metrics['preds'],
            emotion_dict,
            os.path.join(output_dir, f'confusion_matrix_epoch{epoch}.png')
        )

        # Keep heavier summary plots periodic
        if epoch % 5 == 0 or epoch == 1:
            plot_training_curves(history, os.path.join(output_dir, 'training_curves.png'), epoch)
            plot_class_performance(
                val_metrics['class_recall'],
                emotion_dict,
                os.path.join(output_dir, f'class_performance_epoch{epoch}.png'),
                minority_indices=tracked_minority_indices,
            )

        # Save history
        with open(os.path.join(output_dir, f"history.json"), "w") as f:
            history_json = to_jsonable(history)
            json.dump(history_json, f, indent=2)
        
        # ── Phase 2 early exit: stop Phase 2 when Mamba-UAR plateaus ──────────
        if use_two_phase and current_phase == 2:
            if val_metrics['uar'] > phase2_best_uar + 1e-4:
                phase2_best_uar = val_metrics['uar']
                phase2_no_improve = 0
            else:
                phase2_no_improve += 1
            log(f"[PHASE 2] val_UAR={val_metrics['uar']:.4f}  best={phase2_best_uar:.4f}  "
                f"no_improve={phase2_no_improve}/{args.phase2_patience}")
            if phase2_no_improve >= args.phase2_patience:
                log(f"[PHASE 2] Mamba converged. Switching to Phase 3 joint fine-tune.")
                current_phase = 3
                n_unfrz = model.unfreeze_au_head()
                log(f"[PHASE 3] AU head unfrozen ({n_unfrz:,} params). Joint fine-tuning begins.")
                es_no_improve_epochs = 0
                es_best_uar = val_metrics['uar']
                es_best_war = val_metrics['war']
        # ────────────────────────────────────────────────────────────────────

        # Early stopping (UAR/WAR, and optionally minority mean recall)
        improved_uar = val_metrics['uar'] > (es_best_uar + es_min_delta)
        improved_war = val_metrics['war'] > (es_best_war + es_min_delta)
        if tracked_minority_indices:
            minority_mean = float(np.mean([val_metrics['class_recall'][i] for i in tracked_minority_indices]))
            improved_minority = minority_mean > (es_best_minority + es_min_delta)
        else:
            minority_mean = 0.0
            improved_minority = False

        if improved_uar:
            es_best_uar = val_metrics['uar']
        if improved_war:
            es_best_war = val_metrics['war']
        if improved_minority:
            es_best_minority = minority_mean

        improved_any = improved_uar or improved_war or (args.early_stop_with_minority and improved_minority)

        if improved_any:
            es_no_improve_epochs = 0
        else:
            es_no_improve_epochs += 1
            active_patience = args.early_stopping_patience
            if use_two_phase and current_phase < 3:
                active_patience = 9999  # Disable global stop during Phase 1/2
            if es_no_improve_epochs >= active_patience:
                stop_basis = "UAR/WAR/minority" if args.early_stop_with_minority else "UAR/WAR"
                log(
                    f"\n Early stopping at epoch {epoch} "
                    f"(no {stop_basis} improvement for {active_patience} epochs)"
                )
                break

    log("\n" + "="*80)
    log("TRAINING COMPLETED!")
    log("="*80)
    log(f"\nBest UAR Results (Epoch {best_uar_epoch}):")
    log(f"  UAR: {best_uar:.4f}")
    log(f"  WAR: {best_uar_war:.4f}")
    if best_uar_minority_recalls:
        for i, name in enumerate(tracked_minority_names):
            log(f"  {name.capitalize()} Recall: {best_uar_minority_recalls[i]:.4f}")

    log(f"\nBest WAR Results (Epoch {best_war_epoch}):")
    log(f"  WAR: {best_war:.4f}")
    log(f"  UAR: {best_war_uar:.4f}")
    if best_war_minority_recalls:
        for i, name in enumerate(tracked_minority_names):
            log(f"  {name.capitalize()} Recall: {best_war_minority_recalls[i]:.4f}")
    log(f"\nOutputs: {output_dir}")
    
    # Final visualizations
    plot_training_curves(history, os.path.join(output_dir, 'final_curves.png'), epoch)
    
    # Plot minority class learning curve
    if tracked_minority_indices and any(history['minority_recalls']):
        plt.figure(figsize=(12, 6))
        epochs_range = range(1, len(history['minority_mean_recall']) + 1)
        for i, idx in enumerate(tracked_minority_indices):
            curve = [epoch_vals[i] for epoch_vals in history['minority_recalls']]
            plt.plot(epochs_range, curve, linewidth=1.8, marker='o', alpha=0.8,
                     label=f'{emotion_names[idx].capitalize()} Recall')
        plt.plot(epochs_range, history['minority_mean_recall'], 'k--', linewidth=2.5, label='Minority Mean Recall')
        plt.axhline(y=0.5, color='g', linestyle='--', alpha=0.7, label='Target: 50%')
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Recall', fontsize=12, fontweight='bold')
        plt.title('Minority Class Learning Progress', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'minority_learning_curve.png'), dpi=300)
        plt.close()
    else:
        log("[INFO] Minority learning curve skipped — no tracked minority classes.")

    # ── Save complete metrics summary (enables remake_plots.py to regenerate everything) ──
    metrics_summary = {
        "dataset": "MAFW",
        "fold": getattr(args, 'fold', 'all'),
        "ablation_config": {
            "no_mamba": getattr(args, 'ablate_mamba', False),
            "no_au":    getattr(args, 'ablate_au',    False),
            "no_lora":  getattr(args, 'ablate_lora',  False),
        },
        "emotion_names": [emotion_names[i] for i in range(args.num_classes)],
        "total_epochs_trained": epoch,
        "best_uar": {
            "epoch":            best_uar_epoch,
            "uar":              float(best_uar),
            "war":              float(best_uar_war),
            "minority_recalls": best_uar_minority_recalls,
            "class_recall":     best_uar_class_recall,
            "confusion_matrix": best_uar_confusion_matrix,
        },
        "best_war": {
            "epoch":            best_war_epoch,
            "uar":              float(best_war_uar),
            "war":              float(best_war),
            "minority_recalls": best_war_minority_recalls,
            "class_recall":     best_war_class_recall,
            "confusion_matrix": best_war_confusion_matrix,
        },
        "args": {k: (v if isinstance(v, (int, float, bool, str, type(None))) else str(v))
                 for k, v in vars(args).items()},
    }
    with open(os.path.join(output_dir, "metrics_summary.json"), "w") as f:
        json.dump(metrics_summary, f, indent=2)
    log(f"[Metrics] Saved metrics_summary.json → {output_dir}")
    log(f"[Metrics] Regenerate all plots anytime:  python remake_plots.py --results_dir {output_dir}")


if __name__ == "__main__":
    main()