"""
Temporal Action Unit Anchor: CLASS-BALANCED TRAINING FOR MINORITY CLASSES
Complete solution for DFEW dataset with severe class imbalance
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
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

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
            smooth_loss = F.cross_entropy(
                inputs,
                targets,
                reduction='none',
                label_smoothing=self.label_smoothing
            )
            if self.alpha is not None:
                smooth_loss = self.alpha[targets] * smooth_loss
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
            nn.LayerNorm(d_model),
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

        # DFEW class order used in this script:
        # 0:Happy, 1:Sad, 2:Neutral, 3:Angry, 4:Surprise, 5:Disgust, 6:Fear
        # AU columns: [AU1,AU2,AU4,AU5,AU6,AU7,AU9,AU10,AU12,AU15,AU17,AU20,AU23,AU24,AU25,AU26,AU27]
        # Disgust: AU4 (brow lowerer) restored per Ekman FACS; Fear: AU25 (lips part) added
        au_knowledge = torch.tensor([
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # Happy
            [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # Sad
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Neutral
            [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0],  # Angry
            [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # Surprise
            [0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # Disgust (AU4+AU9+AU10+AU17)
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0],  # Fear   (AU25+AU26 added)
        ], dtype=torch.float32)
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
        au_row_has_signal = (self.au_knowledge.sum(dim=-1) > 0)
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
        num_classes: int = 7,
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
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_frames = num_frames
        self.backbone_name = backbone
        self.use_lora = use_lora
        self.use_asymmetric_temporal = use_asymmetric_temporal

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

        # Feature projection: keep BN, remove redundant LN
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5)
        )
        
        # Temporal modeling: Asymmetric vs Symmetric
        if use_asymmetric_temporal:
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

        # Anchor-based temporal head
        self.anchor_head = TemporalActionUnitAnchorEvolution(
            num_classes, d_model, momentum=0.05, temp=0.07, num_prototypes=num_prototypes
        )

        # Classification head: keep BN, remove redundant LN
        self.cls_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.BatchNorm1d(d_model // 2),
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
        
        # feat_proj is already sequential, processes (B*T, feat_dim)
        feats = self.feat_proj(feats)
        feats = feats.view(B, T, -1)
        return feats

    def forward(self, videos, labels=None):
        feats = self.extract_frame_features(videos)

        # Temporal modeling: asymmetric or symmetric
        if self.use_asymmetric_temporal:
            feats, anchor_feats = self.temporal_fusion(feats, return_anchor_feats=True)
            # Use anchor-refined features for anchor head
            logits_anchor, loss_extra = self.anchor_head(anchor_feats, labels)
        else:
            for blk in self.temporal_blocks:
                feats = blk(feats)
            feats = self.temporal_norm(feats)
            logits_anchor, loss_extra = self.anchor_head(feats, labels)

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

class DFEWDataset(Dataset):
    def __init__(self, csv_file, video_dir, num_frames=16, image_size=224, transform=None):
        self.video_dir = video_dir
        self.num_frames = num_frames
        self.image_size = image_size
        self.transform = transform
        self.df = pd.read_csv(csv_file, dtype={'video_name': str})
        self.df = self.df.dropna(subset=['video_name', 'label'])
        self.df = self.df[self.df['label'].between(1, 7)]
        self.labels = (self.df['label'].values - 1).tolist()
        self._cache = {}
        print(f"Loaded {len(self.df)} samples from {csv_file}")
        
        # Print class distribution
        unique, counts = np.unique(self.labels, return_counts=True)
        print("\n>> Class Distribution:")
        print("="*60)
        emotion_names = ['Happy', 'Sad', 'Neutral', 'Angry', 'Surprise', 'Disgust', 'Fear']
        for cls, count in zip(unique, counts):
            status = "[OK]" if count > 500 else "[!]" if count > 200 else "[X]"  
            print(f"  {status} {emotion_names[cls]:10s}: {count:4d} samples ({count/len(self.labels)*100:5.1f}%)")
        print("="*60)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        name = str(row['video_name'])
        label = int(row['label']) - 1
        frames = self._load_video(name)
        if self.transform:
            frames = torch.stack([self.transform(image=f)['image'] for f in frames])
        else:
            frames = torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2).float() / 255.0
        return frames, label

    def _find_video(self, name):
        if name in self._cache:
            return self._cache[name]
        base = name.split('.')[0]
        for pattern in [f"{base:0>5}.avi", f"{base}.avi", f"{base:0>5}.mp4", f"{base}.mp4"]:
            path = os.path.join(self.video_dir, pattern)
            if os.path.exists(path):
                self._cache[name] = path
                return path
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


def create_balanced_sampler(dataset, minority_oversample_factor=10):
    """
    Create sampler with AGGRESSIVE oversampling for minority classes
    minority_oversample_factor: How much to oversample Disgust and Fear
    """
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels, minlength=7)
    
    # Calculate weights with aggressive minority oversampling
    weights = np.ones(len(labels), dtype=np.float64)
    
    for class_idx in range(7):
        class_mask = (labels == class_idx)
        
        # Extra boost for Disgust (5) and Fear (6)
        if class_idx in [5, 6]:
            # Aggressive oversampling for minority classes
            boost_factor = minority_oversample_factor
        else:
            # Standard inverse frequency for other classes
            boost_factor = 1.0
        
        weights[class_mask] = boost_factor / class_counts[class_idx]
    
    # Normalize weights
    weights = weights / weights.sum()
    
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True
    )
    
    return sampler


def get_class_counts(dataset):
    """Get sample count per class"""
    labels = np.array(dataset.labels)
    return np.bincount(labels, minlength=7)


def create_dfew_dataloaders(data_dir, fold=1, batch_size=8, num_workers=4, num_frames=16, 
                           image_size=224, strong_aug=True, use_balanced_sampling=True,
                           minority_oversample_factor=15):
    train_csv = os.path.join(data_dir, 'EmoLabel_DataSplit', 'train(single-labeled)', f'set_{fold}.csv')
    val_csv = os.path.join(data_dir, 'EmoLabel_DataSplit', 'test(single-labeled)', f'set_{fold}.csv')
    video_dir = None
    for vd in [os.path.join(data_dir, 'clip', 'clip_224x224_avi'), 
               os.path.join(data_dir, 'Clip', 'clip_224x224_avi'),
               os.path.join(data_dir, 'clip'),
               os.path.join(data_dir, 'Clip')]:
        if os.path.exists(vd):
            video_dir = vd
            break
    if not video_dir:
        raise FileNotFoundError(f"Video directory not found. Checked paths under: {data_dir}")
    
    train_ds = DFEWDataset(train_csv, video_dir, num_frames, image_size, get_train_transform(strong_aug))
    val_ds = DFEWDataset(val_csv, video_dir, num_frames, image_size, get_val_transform())
    
    # Create balanced sampler for training
    if use_balanced_sampling:
        train_sampler = create_balanced_sampler(train_ds, minority_oversample_factor)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler, 
                                 num_workers=num_workers, pin_memory=True, drop_last=True, 
                                 persistent_workers=num_workers > 0)
        print(f"\n>> Using balanced sampling with {minority_oversample_factor}x minority boost")
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                                 num_workers=num_workers, pin_memory=True, drop_last=True, 
                                 persistent_workers=num_workers > 0)
        print(f"\n[WARNING] Using standard random sampling (NOT recommended)")
    
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, 
                           pin_memory=True, persistent_workers=num_workers > 0)
    
    # Get class counts for loss weighting
    class_counts = get_class_counts(train_ds)
    
    return train_loader, val_loader, class_counts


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
        model.load_state_dict(self.shadow, strict=True)


# ===================== UTILS =====================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cosine_with_warmup(optimizer, total_epochs, warmup_epochs, min_lr, base_lr):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr / base_lr + cosine_decay * (1 - min_lr / base_lr)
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


# ===================== TRAINING =====================

def train_one_epoch(model, ema_model, loader, optimizer, scaler, device, epoch,
                    lambda_align, lambda_temp,
                    lambda_geometry, lambda_au_reg, lambda_apex, lambda_diversity,
                    grad_clip, mixed_precision, ce_loss_fn):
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
    metrics = calculate_metrics(all_preds, all_labels, 7)
    metrics['loss'] = total_loss / max(1, len(loader))
    metrics['geometry_loss'] = total_geometry_loss / max(1, n_batches)
    metrics['align_loss'] = total_align_loss / max(1, n_batches)
    metrics['preds'] = all_preds
    metrics['labels'] = all_labels

    return metrics


@torch.no_grad()
def evaluate(model, loader, device, mixed_precision, ce_loss_fn):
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
    
    metrics = calculate_metrics(preds, gts, 7)
    metrics['loss'] = total_loss / max(1, len(loader))
    metrics['preds'] = preds
    metrics['labels'] = gts
    
    return metrics


# ===================== GRADCAM FOR ATTENTION VISUALIZATION =====================

class GradCAM:
    """Generate class activation maps using gradient-based method"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, class_idx=None):
        """Generate CAM for input"""
        self.model.eval()
        self.model.zero_grad()
        self.gradients = None
        self.activations = None

        with torch.enable_grad():
            logits, _ = self.model(input_tensor, labels=None)
            if class_idx is None:
                class_idx = logits.argmax(dim=1)
            if not torch.is_tensor(class_idx):
                class_idx = torch.tensor([class_idx], device=logits.device)
            class_idx = class_idx.to(logits.device).long()
            logits[0, class_idx[0]].backward()

        gradients = self.gradients
        activations = self.activations
        if gradients is None or activations is None:
            return np.zeros((7, 7), dtype=np.float32)

        # CNN path: [B, C, H, W]
        if activations.dim() == 4:
            gradients = gradients[0]
            activations = activations[0]
            weights = gradients.mean(dim=(1, 2))
            cam = (weights.view(-1, 1, 1) * activations).sum(dim=0)
        # ViT path 1: [B*T, N, D] token features
        elif activations.dim() == 3:
            token_grads = gradients[0]      # [N, D]
            token_acts = activations[0]     # [N, D]
            token_weights = token_grads.mean(dim=-1)                 # [N]
            cam_1d = (token_weights.unsqueeze(-1) * token_acts).sum(dim=-1)  # [N]

            # Prefer patch tokens when CLS token exists
            if cam_1d.numel() > 1:
                side = int(math.sqrt(cam_1d.numel() - 1))
                if side * side == (cam_1d.numel() - 1):
                    cam = cam_1d[1:].view(side, side)
                else:
                    side = int(math.sqrt(cam_1d.numel()))
                    if side * side == cam_1d.numel():
                        cam = cam_1d.view(side, side)
                    else:
                        cam = cam_1d.view(1, -1)
            else:
                cam = cam_1d.view(1, 1)
        # ViT path 2: [B*T, D]
        elif activations.dim() == 2:
            frame_weights = gradients.mean(dim=-1)
            cam_1d = (frame_weights * activations).sum(dim=-1)
            side = int(math.sqrt(cam_1d.numel()))
            if side * side == cam_1d.numel():
                cam = cam_1d.view(side, side)
            else:
                cam = cam_1d.view(1, -1)
        else:
            return np.zeros((7, 7), dtype=np.float32)

        cam = F.relu(cam)
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()


def get_gradcam_target_layer(model):
    """
    Robustly resolve the GradCAM target layer across backbone architectures.
    Priority: known ViT norm layers → last conv layer → fallback to backbone itself.
    """
    backbone = model.backbone

    # timm ViT (vit_base_patch16_224, vit_large_patch14_clip, etc.)
    if hasattr(backbone, 'norm'):
        return backbone.norm

    # OpenAI CLIP ViT (ln_post naming)
    if hasattr(backbone, 'ln_post'):
        return backbone.ln_post

    # ConvNeXt (timm): head norm
    if hasattr(backbone, 'head') and hasattr(backbone.head, 'norm'):
        return backbone.head.norm

    # EfficientNet: last conv block
    if hasattr(backbone, 'features'):
        return backbone.features[-1]

    # Generic fallback: last named child of backbone
    children = list(backbone.named_children())
    if children:
        return children[-1][1]

    return backbone


def visualize_gradcam_per_emotion(model, val_loader, emotion_dict, device, save_path, num_samples_per_emotion=3):
    """Visualize GradCAM for correctly classified samples per emotion"""

    # Resolve target layer dynamically per backbone
    target_layer = get_gradcam_target_layer(model)
    gradcam = GradCAM(model, target_layer)
    
    model.eval()
    emotion_samples = {i: [] for i in range(len(emotion_dict))}
    
    # Collect correctly classified samples for each emotion
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            logits, _ = model(images, labels=None)
            preds = logits.argmax(dim=1)
            
            # Store correctly classified samples
            for i, (pred, true) in enumerate(zip(preds, labels)):
                if pred == true and len(emotion_samples[true.item()]) < num_samples_per_emotion:
                    emotion_samples[true.item()].append((images[i:i+1], true.item()))
    
    # Create figure with subplots: one row per emotion
    n_emotions = len(emotion_dict)
    fig, axes = plt.subplots(n_emotions, num_samples_per_emotion + 1, figsize=(16, 4 * n_emotions))
    fig.suptitle('GradCAM Attention Maps - Correctly Classified Validation Samples', 
                 fontsize=16, fontweight='bold')
    
    for emotion_idx in range(n_emotions):
        emotion_name = emotion_dict[emotion_idx]
        samples = emotion_samples[emotion_idx]
        
        if len(samples) == 0:
            continue
        
        for sample_idx, (image_tensor, true_label) in enumerate(samples[:num_samples_per_emotion]):
            # Original image
            center_frame_idx = image_tensor.shape[1] // 2
            img = image_tensor[0, center_frame_idx].cpu().permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            
            ax_img = axes[emotion_idx, sample_idx] if n_emotions > 1 else axes[sample_idx]
            ax_img.imshow(img)
            ax_img.set_title(f'{emotion_name} #{sample_idx+1}', fontsize=10, fontweight='bold')
            ax_img.axis('off')
            
            # GradCAM
            with torch.enable_grad():
                cam = gradcam.generate_cam(image_tensor, torch.tensor([true_label], device=device))
            
            # Overlay CAM on image
            ax_cam = axes[emotion_idx, num_samples_per_emotion] if n_emotions > 1 else axes[num_samples_per_emotion]
            ax_cam.imshow(img)
            ax_cam.imshow(cam, cmap='jet', alpha=0.5)
            if sample_idx == 0:
                ax_cam.set_title(f'{emotion_name} - GradCAM', fontsize=10, fontweight='bold')
            ax_cam.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ===================== VISUALIZATION =====================

def plot_training_and_validation_loss(history, save_path, epoch):
    """Plot training and validation loss in one figure"""
    plt.figure(figsize=(12, 6))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2.5, marker='o', markersize=4)
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2.5, marker='s', markersize=4)
    
    plt.xlabel('Epoch', fontsize=13, fontweight='bold')
    plt.ylabel('Loss', fontsize=13, fontweight='bold')
    plt.title(f'Training and Validation Loss (Epoch {epoch})', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_validation_uar_war(history, save_path, epoch):
    """Plot validation UAR and WAR in one figure"""
    plt.figure(figsize=(12, 6))
    
    epochs = range(1, len(history['val_uar']) + 1)
    
    plt.plot(epochs, history['val_uar'], 'b-', label='Validation UAR', linewidth=2.5, marker='o', markersize=4)
    plt.plot(epochs, history['val_war'], 'r-', label='Validation WAR', linewidth=2.5, marker='s', markersize=4)
    
    # Add best value lines
    best_uar = max(history['val_uar'])
    best_war = max(history['val_war'])
    plt.axhline(y=best_uar, color='b', linestyle='--', alpha=0.5, linewidth=1.5, label=f'Best UAR: {best_uar:.4f}')
    plt.axhline(y=best_war, color='r', linestyle='--', alpha=0.5, linewidth=1.5, label=f'Best WAR: {best_war:.4f}')
    
    plt.xlabel('Epoch', fontsize=13, fontweight='bold')
    plt.ylabel('Score', fontsize=13, fontweight='bold')
    plt.title(f'Validation UAR and WAR (Epoch {epoch})', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, emotion_dict, save_path):
    """Plot confusion matrix in one figure"""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)
    
    plt.figure(figsize=(12, 10))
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


# ===================== MAIN =====================

def main():
    parser = argparse.ArgumentParser(description='Temporal Action Unit Anchor with CLASS-BALANCED training for DFEW')
    
    # Dataset
    parser.add_argument('--data_root', type=str, 
                       default=f'{os.environ.get("FER_ROOT", ".")}/dataset/Dynamic/DFEW',
                       help='Path to DFEW dataset')
    parser.add_argument('--output_dir', type=str, default='output_FER_DFEW_K3_16_32_7_0.4_NEWII',
                       help='Output directory')
    parser.add_argument('--fold', type=int, default=4, help='Cross-validation fold (1-5)')
    parser.add_argument('--all_folds', action='store_true', default=False,
                       help='Run all 5 folds sequentially in one command')
    
    # Model architecture - RECOMMEND EfficientNetV2-s or ViT-L/14 with LoRA
    parser.add_argument('--backbone', type=str, default='efficientnetv2_s',
                       choices=['efficientnetv2_s', 'efficientnetv2_m', 'convnext_tiny', 'convnext_small',
                               'vit_base_patch16_224', 'vit_base_patch16_clip',
                               'vit_large_patch14_224', 'vit_large_patch14_clip'],
                       help='Backbone architecture (ViT works best with LoRA)')
    parser.add_argument('--num_classes', type=int, default=7)
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--ssm_layers', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.5)  # Increased dropout for overfitting reduction
    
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
    parser.add_argument('--learning_rate', type=float, default=1.2e-5)
    parser.add_argument('--warmup_epochs', type=int, default=3,
                       help='Number of warmup epochs (linear ramp from 0 to base_lr)')
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    
    # Loss configuration
    parser.add_argument('--loss_type', type=str, default='ce', choices=['ce', 'focal', 'cb'],
                       help='Loss function: ce (CrossEntropy), focal (Focal Loss), or cb (Class-Balanced)')
    parser.add_argument('--focal_gamma', type=float, default=1.5, help='Focal loss gamma (1.5 = default, 2.0 = more aggressive)')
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
                       help='Oversample factor for Disgust and Fear (5x = balanced, 10x+ = aggressive)')
    
    # Regularization
    parser.add_argument('--ema_decay', type=float, default=0.9995)
    parser.add_argument('--strong_aug', action='store_true', default=True)
    parser.add_argument('--early_stopping_patience', type=int, default=15)
    parser.add_argument('--early_stop_with_minority', action='store_true', default=False,
                       help='Also reset early stopping patience when minority mean recall (Disgust/Fear) improves')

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
    
    args = parser.parse_args()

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
    
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    timestamp = datetime.now().strftime('%d%m%Y_%H%M%S')
    
    # Output directory with enhancement flags
    enhancements = []
    if args.use_lora:
        enhancements.append(f'lora_r{args.lora_r}')
    if args.use_asymmetric_temporal:
        enhancements.append('asymm')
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
    log("Temporal Action Unit Anchor: CLASS-BALANCED TRAINING FOR MINORITY CLASSES")
    log("="*80)
    log(f"Backbone: {args.backbone.upper()}")
    log(f"Loss Function: {args.loss_type.upper()}")
    log(f"Minority Oversample: {args.minority_oversample}x")
    log(f"Focal Gamma: {args.focal_gamma}")
    log(f"Prototypes per class (K): {args.num_prototypes}")
    log(f"Lambda - align/temp/geometry/au_reg/apex/diversity: "
        f"{args.lambda_align}/{args.lambda_temp}/{args.lambda_geometry}/{args.lambda_au_reg}/"
        f"{args.lambda_apex}/{args.lambda_diversity}")
    if args.use_lora:
        log(f"[LORA] ENABLED (r={args.lora_r}, alpha={args.lora_alpha})")
    if args.use_asymmetric_temporal:
        log(f"[ASYMM] Asymmetric Temporal ENABLED ({args.transformer_layers} transformer layers)")
    log("="*80)
    log(f"\nOutput: {output_dir}")
    log(f"Device: {device}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data with balanced sampling
    log("\n" + "="*80)
    log("LOADING DATA WITH CLASS BALANCING")
    log("="*80)
    train_loader, val_loader, class_counts = create_dfew_dataloaders(
        args.data_root,
        fold=args.fold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_frames=args.num_frames,
        image_size=args.image_size,
        strong_aug=args.strong_aug,
        use_balanced_sampling=args.balanced_sampling,
        minority_oversample_factor=args.minority_oversample,
    )
    
    log(f"\n>> Original class counts: {class_counts}")
    log(f"[!] Disgust: {class_counts[5]} samples, Fear: {class_counts[6]} samples")

    # Create model
    log("\n" + "="*80)
    log("CREATING MODEL")
    log("="*80)
    model = TemporalActionUnitAnchor(
        num_classes=args.num_classes,
        num_frames=args.num_frames,
        d_model=args.d_model,
        ssm_layers=args.ssm_layers,
        backbone=args.backbone,
        dropout=args.dropout,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_asymmetric_temporal=args.use_asymmetric_temporal,
        transformer_layers=args.transformer_layers,
        num_prototypes=args.num_prototypes,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    log(f"Total parameters: {total_params:,}")
    log(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    if args.use_lora:
        log(f"Frozen parameters: {frozen_params:,} ({frozen_params/total_params*100:.1f}%)")
        lora_params = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n and p.requires_grad)
        log(f"LoRA parameters: {lora_params:,} ({lora_params/trainable_params*100:.1f}% of trainable)")

    # EMA
    ema_helper = EMAModel(model, decay=args.ema_decay)

    # Optimizer with parameter groups (LoRA-aware)
    if args.use_lora:
        param_groups = model.get_param_groups(args.learning_rate, lora_lr_multiplier=1.0, other_lr_multiplier=0.5)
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
    
    scheduler = cosine_with_warmup(
        optimizer,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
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
        alpha = (1.0 - 0.9999) / effective_num
        alpha = alpha / alpha.sum() * 7
        
        # Extra boost for Disgust and Fear (reduced from 2.0x to 1.5x to prevent overfitting)
        alpha[5] *= 1.5  # 1.5x boost for Disgust
        alpha[6] *= 1.5  # 1.5x boost for Fear
        alpha = alpha / alpha.sum() * 7
        
        log(f"Focal Loss Configuration:")
        log(f"  Gamma: {args.focal_gamma} (higher = more focus on hard examples)")
        log(f"  Class weights (alpha):")
        emotion_names = ['Happy', 'Sad', 'Neutral', 'Angry', 'Surprise', 'Disgust', 'Fear']
        for i, (name, weight) in enumerate(zip(emotion_names, alpha)):
            status = "[*]" if i in [5, 6] else "   "
            log(f"    {status} {name:10s}: {weight:.4f}")
        
        ce_loss_fn = FocalLoss(
            alpha=torch.FloatTensor(alpha).to(device),
            gamma=args.focal_gamma,
            label_smoothing=0.1  # Caps confidence, flattens val loss curve
        )
    else:
        # Class-Balanced Loss
        log(f"Class-Balanced Loss - Beta: {args.cb_beta}, Gamma: {args.focal_gamma}")
        ce_loss_fn = ClassBalancedFocalLoss(
            samples_per_class=class_counts,
            num_classes=7,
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
    
    # Val loss plateau guard: independent counter for val loss stagnation
    es_best_val_loss = float('inf')
    es_val_loss_no_improve = 0
    
    # Val loss jump guard
    prev_val_loss = float('inf')
    val_loss_jump_counter = 0
    VAL_LOSS_JUMP_THRESHOLD = 1.20   # m must not exceed n * 1.20
    VAL_LOSS_JUMP_PATIENCE = 3
    MIN_EPOCHS_BEFORE_VAL_LOSS_GUARD = 10

    # Best-by-UAR tracker
    best_uar = 0.0
    best_uar_epoch = 0
    best_uar_war = 0.0
    best_uar_disgust_recall = 0.0
    best_uar_fear_recall = 0.0

    # Best-by-WAR tracker
    best_war = 0.0
    best_war_epoch = 0
    best_war_uar = 0.0
    best_war_disgust_recall = 0.0
    best_war_fear_recall = 0.0
    
    history: Dict[str, Any] = {
        "train_loss": [], "val_loss": [], 
        "train_uar": [], "val_uar": [], 
        "train_war": [], "val_war": [], 
        "lr": [],
        "disgust_recall": [],
        "fear_recall": []
    }
    
    emotion_dict = {0: 'Happy', 1: 'Sad', 2: 'Neutral', 3: 'Angry', 4: 'Surprise', 5: 'Disgust', 6: 'Fear'}

    # Create eval_model once before training loop (reuse with EMA copy each epoch)
    # This avoids re-instantiating 318M parameters every epoch
    eval_model = TemporalActionUnitAnchor(
        num_classes=args.num_classes,
        num_frames=args.num_frames,
        d_model=args.d_model,
        ssm_layers=args.ssm_layers,
        backbone=args.backbone,
        dropout=args.dropout,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_asymmetric_temporal=args.use_asymmetric_temporal,
        transformer_layers=args.transformer_layers,
        num_prototypes=args.num_prototypes,
    ).to(device)

    log("\n" + "="*80)
    log("STARTING TRAINING - WATCH DISGUST & FEAR RECALLS!")
    log("="*80 + "\n")

    # ── Two-phase training state ─────────────────────────────────────────────
    use_two_phase = args.two_phase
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
            args.grad_clip, args.mixed_precision, ce_loss_fn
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

        # Read current LR BEFORE stepping the scheduler (off-by-one fix)
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        # Evaluate with EMA: copy EMA weights to pre-allocated eval_model
        ema_helper.copy_to(eval_model)
        val_metrics = evaluate(eval_model, val_loader, device, args.mixed_precision, ce_loss_fn)
        
        epoch_time = time.time() - epoch_start

        # Update history
        history["train_loss"].append(train_metrics['loss'])
        history["val_loss"].append(val_metrics['loss'])
        history["train_uar"].append(train_metrics['uar'])
        history["val_uar"].append(val_metrics['uar'])
        history["train_war"].append(train_metrics['war'])
        history["val_war"].append(val_metrics['war'])
        history["lr"].append(current_lr)
        history["disgust_recall"].append(val_metrics['class_recall'][5])
        history["fear_recall"].append(val_metrics['class_recall'][6])

        # Save best-UAR model
        if val_metrics['uar'] > best_uar:
            best_uar = val_metrics['uar']
            best_uar_epoch = epoch
            best_uar_war = val_metrics['war']
            best_uar_disgust_recall = val_metrics['class_recall'][5]
            best_uar_fear_recall = val_metrics['class_recall'][6]
            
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
                "disgust_recall": best_uar_disgust_recall,
                "fear_recall": best_uar_fear_recall,
            }
            torch.save(ckpt, os.path.join(output_dir, f"best_uar_model_fold{args.fold}.pth"))
            log(f"*** New best UAR! UAR: {best_uar:.4f}, WAR: {best_uar_war:.4f}")
            log(f"   Disgust: {best_uar_disgust_recall:.4f}, Fear: {best_uar_fear_recall:.4f}")

        # Save best-WAR model
        if val_metrics['war'] > best_war:
            best_war = val_metrics['war']
            best_war_epoch = epoch
            best_war_uar = val_metrics['uar']
            best_war_disgust_recall = val_metrics['class_recall'][5]
            best_war_fear_recall = val_metrics['class_recall'][6]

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
                "disgust_recall": best_war_disgust_recall,
                "fear_recall": best_war_fear_recall,
            }
            torch.save(ckpt, os.path.join(output_dir, f"best_war_model_fold{args.fold}.pth"))
            log(f"*** New best WAR! WAR: {best_war:.4f}, UAR: {best_war_uar:.4f}")
            log(f"   Disgust: {best_war_disgust_recall:.4f}, Fear: {best_war_fear_recall:.4f}")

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
        disgust_r = val_metrics['class_recall'][5]
        fear_r = val_metrics['class_recall'][6]
        disgust_status = "[+]" if disgust_r > 0.4 else "[!]" if disgust_r > 0.2 else "[-]"
        fear_status = "[+]" if fear_r > 0.4 else "[!]" if fear_r > 0.2 else "[-]"
        log(f">>> MINORITY CLASSES: {disgust_status} Disgust: {disgust_r:.3f} | {fear_status} Fear: {fear_r:.3f} <<<")
        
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
            plot_training_and_validation_loss(history, os.path.join(output_dir, 'training_validation_loss_epoch{}.png'.format(epoch)), epoch)
            plot_validation_uar_war(history, os.path.join(output_dir, 'validation_uar_war_epoch{}.png'.format(epoch)), epoch)
            
            # Generate GradCAM visualization for correctly classified samples
            try:
                log("\n>>> Generating GradCAM attention maps for correctly classified validation samples...")
                visualize_gradcam_per_emotion(
                    model, 
                    val_loader, 
                    emotion_dict, 
                    device, 
                    os.path.join(output_dir, f'gradcam_epoch{epoch}.png'),
                    num_samples_per_emotion=3
                )
                log(">>> GradCAM visualization saved successfully")
            except Exception as e:
                log(f">>> Warning: Could not generate GradCAM (this is optional): {e}")

        # Save history
        with open(os.path.join(output_dir, f"history.json"), "w") as f:
            history_json = {k: [float(x) if isinstance(x, (np.floating, np.integer)) else x for x in v] 
                           for k, v in history.items()}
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
        minority_mean = float((val_metrics['class_recall'][5] + val_metrics['class_recall'][6]) / 2.0)
        improved_minority = minority_mean > (es_best_minority + es_min_delta)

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
        
        # Track val loss plateau independently: stop if both val loss AND UAR plateau
        if val_metrics['loss'] < es_best_val_loss - 0.001:
            es_best_val_loss = val_metrics['loss']
            es_val_loss_no_improve = 0
        else:
            es_val_loss_no_improve += 1
        
        # Combined plateau check: if val loss stagnated 8+ epochs AND UAR stagnated 8+ epochs, stop
        if es_val_loss_no_improve >= 8 and es_no_improve_epochs >= 8:
            log(
                f"\n Early stopping at epoch {epoch} "
                f"(val loss plateaued {es_val_loss_no_improve} epochs AND "
                f"UAR plateaued {es_no_improve_epochs} epochs)"
            )
            break
        
        # Val loss step guard — m must not exceed n * 1.20
        # Only active after epoch 10, only fires if UAR is also declining
        if epoch > MIN_EPOCHS_BEFORE_VAL_LOSS_GUARD and prev_val_loss < float('inf'):
            val_loss_jumped = val_metrics['loss'] > prev_val_loss * VAL_LOSS_JUMP_THRESHOLD
            uar_declining = val_metrics['uar'] < (best_uar - 0.02)

            if val_loss_jumped and uar_declining:
                val_loss_jump_counter += 1
                log(f"[VAL_GUARD] Val loss jumped: {val_metrics['loss']:.4f} > "
                    f"prev {prev_val_loss:.4f} * 1.20 ({prev_val_loss * VAL_LOSS_JUMP_THRESHOLD:.4f}) "
                    f"AND UAR declining ({val_metrics['uar']:.4f} < best {best_uar:.4f} - 0.02) "
                    f"({val_loss_jump_counter}/{VAL_LOSS_JUMP_PATIENCE})")
                if val_loss_jump_counter >= VAL_LOSS_JUMP_PATIENCE:
                    log(f"\n Early stopping at epoch {epoch} "
                        f"(val loss jumped >20% above previous for "
                        f"{VAL_LOSS_JUMP_PATIENCE} consecutive epochs "
                        f"while UAR declining)")
                    break
            else:
                if val_loss_jump_counter > 0:
                    log(f"[VAL_GUARD] Counter reset.")
                val_loss_jump_counter = 0

        # Always update prev_val_loss at end of epoch
        prev_val_loss = val_metrics['loss']

    log("\n" + "="*80)
    log("TRAINING COMPLETED!")
    log("="*80)
    log(f"\nBest UAR Results (Epoch {best_uar_epoch}):")
    log(f"  UAR: {best_uar:.4f}")
    log(f"  WAR: {best_uar_war:.4f}")
    log(f"  Disgust Recall: {best_uar_disgust_recall:.4f}")
    log(f"  Fear Recall: {best_uar_fear_recall:.4f}")

    log(f"\nBest WAR Results (Epoch {best_war_epoch}):")
    log(f"  WAR: {best_war:.4f}")
    log(f"  UAR: {best_war_uar:.4f}")
    log(f"  Disgust Recall: {best_war_disgust_recall:.4f}")
    log(f"  Fear Recall: {best_war_fear_recall:.4f}")
    log(f"\nOutputs: {output_dir}")
    
    # Final visualizations
    plot_training_and_validation_loss(history, os.path.join(output_dir, 'final_training_validation_loss.png'), epoch)
    plot_validation_uar_war(history, os.path.join(output_dir, 'final_validation_uar_war.png'), epoch)
    
    # Final GradCAM visualization
    try:
        log("\n>>> Generating final GradCAM attention maps for correctly classified validation samples...")
        visualize_gradcam_per_emotion(
            model, 
            val_loader, 
            emotion_dict, 
            device, 
            os.path.join(output_dir, 'final_gradcam.png'),
            num_samples_per_emotion=4
        )
        log(">>> Final GradCAM visualization saved successfully")
    except Exception as e:
        log(f">>> Warning: Could not generate final GradCAM (this is optional): {e}")
    
    # Plot minority class learning curve
    plt.figure(figsize=(12, 6))
    epochs_range = range(1, len(history['disgust_recall']) + 1)
    plt.plot(epochs_range, history['disgust_recall'], 'r-', label='Disgust Recall', linewidth=2, marker='o')
    plt.plot(epochs_range, history['fear_recall'], 'b-', label='Fear Recall', linewidth=2, marker='s')
    plt.axhline(y=0.5, color='g', linestyle='--', alpha=0.7, label='Target: 50%')
    plt.xlabel('Epoch', fontsize=12, fontweight='bold')
    plt.ylabel('Recall', fontsize=12, fontweight='bold')
    plt.title('Minority Class Learning Progress (Disgust & Fear)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'minority_learning_curve.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    main()