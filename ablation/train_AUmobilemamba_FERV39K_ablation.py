"""
Temporal Action Unit Anchor: CLASS-BALANCED TRAINING FOR MINORITY CLASSES
Complete solution for FERV39K dataset with severe class imbalance
"""

import os
import sys
import json
import time
import math
import random
import socket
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


FERV39K_EMOTION_ORDER = ['Happy', 'Sad', 'Neutral', 'Angry', 'Surprise', 'Disgust', 'Fear']
FERV39K_LABEL_TO_INDEX = {name: idx for idx, name in enumerate(FERV39K_EMOTION_ORDER)}
FERV39K_MINORITY_INDICES = [FERV39K_LABEL_TO_INDEX['Disgust'], FERV39K_LABEL_TO_INDEX['Fear']]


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


def save_run_config(args, model, device, output_dir, *, class_counts=None,
                     resolved_split=None, train_loader=None, val_loader=None,
                     filename="run_config.json"):
    """
    Snapshot everything needed to reproduce this exact run byte-for-byte.
    Written BEFORE training starts (so a config exists even if the run crashes)
    and again AFTER training ends (to catch any mid-run mutation of `args`,
    e.g. args.phase1_epochs being overwritten on an early Phase-1 exit).
    """
    enable_lora = getattr(args, '_effective_enable_lora', None)
    enable_mamba = getattr(args, '_effective_enable_mamba', None)
    enable_au = getattr(args, '_effective_enable_au', None)
    use_two_phase = getattr(args, '_effective_use_two_phase', None)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    lora_params = sum(p.numel() for n, p in model.named_parameters()
                       if 'lora_' in n and p.requires_grad) if enable_lora else 0

    def pct(part, whole):
        return (part / whole * 100.0) if whole else 0.0

    mamba_backend = None
    if enable_mamba:
        mamba_backend = "mamba_ssm (CUDA kernel)" if HAS_MAMBA else "SelectiveSSM FALLBACK"

    try:
        import mamba_ssm as _mamba_ssm_mod
        mamba_ssm_version = getattr(_mamba_ssm_mod, '__version__', 'unknown')
    except Exception:
        mamba_ssm_version = None

    try:
        git_commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        git_commit = None

    config = {
        "cli_args": {k: v for k, v in vars(args).items()},
        "effective_config": {
            "enable_lora": enable_lora,
            "enable_mamba": enable_mamba,
            "enable_au": enable_au,
            "use_two_phase": use_two_phase,
            "lambda_align": getattr(args, 'lambda_align', None),
            "lambda_temp": getattr(args, 'lambda_temp', None),
            "lambda_geometry": getattr(args, 'lambda_geometry', None),
            "lambda_au_reg": getattr(args, 'lambda_au_reg', None),
            "lambda_apex": getattr(args, 'lambda_apex', None),
            "lambda_diversity": getattr(args, 'lambda_diversity', None),
        },
        "architecture_actual": {
            "backbone": args.backbone,
            "use_asymmetric_temporal_actual": getattr(model, 'use_asymmetric_temporal', None),
            "HAS_MAMBA": HAS_MAMBA,
            "mamba_backend": mamba_backend,
            "lora_r": args.lora_r if enable_lora else None,
            "lora_alpha": args.lora_alpha if enable_lora else None,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "lora_params": lora_params,
            "trainable_params_pct": pct(trainable_params, total_params),
            "frozen_params_pct": pct(frozen_params, total_params),
            "lora_params_pct_of_trainable": pct(lora_params, trainable_params),
        },
        "environment": {
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "mamba_ssm_version": mamba_ssm_version,
            "timm_version": getattr(timm, '__version__', 'unknown') if HAS_TIMM else None,
            "albumentations_version": A.__version__,
            "hostname": socket.gethostname(),
            "git_commit": git_commit,
        },
        "data": {
            "dataset": "FERV39K",
            "setup": args.setup,
            "resolved_split": resolved_split,
            "class_counts": to_jsonable(class_counts) if class_counts is not None else None,
            "train_samples": len(train_loader.dataset.samples) if train_loader is not None else None,
            "val_samples": len(val_loader.dataset.samples) if val_loader is not None else None,
        },
        "run_identity": {
            "timestamp": getattr(args, '_run_timestamp', None),
            "output_dir": os.path.abspath(output_dir),
            "seed": args.seed,
        },
    }

    with open(os.path.join(output_dir, filename), "w") as f:
        json.dump(to_jsonable(config), f, indent=2)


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
    def __init__(self, linear_layer: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.0):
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


def apply_lora_to_backbone(model, backbone_name: str, r: int = 16, alpha: int = 32, target_modules=None):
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
    - Anchor features: Transformer applied SEQUENTIALLY on top of Mamba's output
      (models prototype evolution over Mamba-refined dynamics, not raw frames)

    This design recognizes that:
    - Visual features are dense temporal sequences → need sequential modeling
    - Anchor prototypes are sparse semantic representations → benefit from attention
      applied after Mamba has already modeled frame-to-frame dynamics, so the
      AU-anchor pathway actually receives Mamba's temporal information.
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
        
        # Anchor branch: Transformer refines Mamba's temporally-modeled output
        # (sequential refinement, not an independent parallel view of raw feats -
        # this is what lets Mamba's dynamics actually reach the AU-anchor pathway)
        anchor_feats = self.anchor_transformer(visual_feats)
        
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

        # FERV39K class order used in this script:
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

        # AU prior consistency (skip rows with no AU signal, e.g., Neutral)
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
        lora_r: int = 16,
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
            nn.BatchNorm1d(d_model),
            nn.GELU(),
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

class FERV39KDataset(Dataset):
    def __init__(self, split_file, video_dir, frame_dir, num_frames=16, image_size=224, transform=None):
        self.video_dir = video_dir
        self.frame_dir = frame_dir
        self.num_frames = num_frames
        self.image_size = image_size
        self.transform = transform
        self.samples = []
        self.labels = []
        self._video_cache = {}
        self._frame_cache = {}

        with open(split_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue

                rel_path = parts[0].replace('\\', '/').strip()
                emotion = parts[-1].strip()
                if emotion not in FERV39K_LABEL_TO_INDEX:
                    continue

                if rel_path.lower().endswith('.mp4'):
                    rel_path = rel_path[:-4]

                self.samples.append(rel_path)
                self.labels.append(FERV39K_LABEL_TO_INDEX[emotion])

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples parsed from split file: {split_file}")

        print(f"Loaded {len(self.samples)} samples from {split_file}")
        
        # Print class distribution
        unique, counts = np.unique(self.labels, return_counts=True)
        print("\n>> Class Distribution:")
        print("="*60)
        emotion_names = FERV39K_EMOTION_ORDER
        for cls, count in zip(unique, counts):
            status = "[OK]" if count > 500 else "[!]" if count > 200 else "[X]"  
            print(f"  {status} {emotion_names[cls]:10s}: {count:4d} samples ({count/len(self.labels)*100:5.1f}%)")
        print("="*60)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_rel = self.samples[idx]  # Scene/Emotion/VideoID
        label = self.labels[idx]
        frames = self._load_sample(sample_rel)
        if self.transform:
            frames = torch.stack([self.transform(image=f)['image'] for f in frames])
        else:
            frames = torch.from_numpy(np.array(frames)).permute(0, 3, 1, 2).float() / 255.0
        return frames, label

    def _find_video(self, sample_rel):
        if sample_rel in self._video_cache:
            return self._video_cache[sample_rel]

        candidates = [
            os.path.join(self.video_dir, f"{sample_rel}.mp4"),
            os.path.join(self.video_dir, sample_rel),
        ]
        for path in candidates:
            if os.path.exists(path):
                self._video_cache[sample_rel] = path
                return path
        return None

    def _find_frame_files(self, sample_rel):
        if sample_rel in self._frame_cache:
            return self._frame_cache[sample_rel]

        frame_folder = os.path.join(self.frame_dir, sample_rel)
        if not os.path.isdir(frame_folder):
            self._frame_cache[sample_rel] = None
            return None

        files = [
            os.path.join(frame_folder, n)
            for n in sorted(os.listdir(frame_folder))
            if n.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ]
        self._frame_cache[sample_rel] = files if files else None
        return self._frame_cache[sample_rel]

    def _sample_indices(self, total):
        if total >= self.num_frames:
            return np.linspace(0, total - 1, self.num_frames, dtype=int).tolist()
        return list(range(total)) + [total - 1] * (self.num_frames - total)

    def _load_frames_from_folder(self, sample_rel):
        frame_files = self._find_frame_files(sample_rel)
        if not frame_files:
            return None

        indices = self._sample_indices(len(frame_files))
        frames = []
        for fi in indices[:self.num_frames]:
            img = cv2.imread(frame_files[fi])
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (self.image_size, self.image_size))
                frames.append(img)
            elif frames:
                frames.append(frames[-1].copy())
            else:
                frames.append(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))

        return frames[:self.num_frames] if frames else None

    def _load_video(self, sample_rel):
        path = self._find_video(sample_rel)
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

        indices = self._sample_indices(total)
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

    def _load_sample(self, sample_rel):
        # Prefer pre-cropped frame folders for speed/stability, fallback to mp4.
        frames = self._load_frames_from_folder(sample_rel)
        if frames and len(frames) == self.num_frames:
            return frames
        return self._load_video(sample_rel)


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
    num_classes = len(FERV39K_EMOTION_ORDER)
    class_counts = np.bincount(labels, minlength=num_classes)
    
    # Calculate weights with aggressive minority oversampling
    weights = np.ones(len(labels), dtype=np.float64)
    
    for class_idx in range(num_classes):
        class_mask = (labels == class_idx)
        
        # Extra boost for Disgust (5) and Fear (6)
        if class_idx in FERV39K_MINORITY_INDICES:
            # Aggressive oversampling for minority classes
            boost_factor = minority_oversample_factor
        else:
            # Standard inverse frequency for other classes
            boost_factor = 1.0

        if class_counts[class_idx] > 0:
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
    return np.bincount(labels, minlength=len(FERV39K_EMOTION_ORDER))


def _normalize_name(x):
    return ''.join(ch.lower() for ch in str(x) if ch.isalnum())


def get_available_ferv39k_splits(data_dir, setup='All_scenes'):
    setup_dir = os.path.join(data_dir, '4_setups', setup)
    if not os.path.isdir(setup_dir):
        raise FileNotFoundError(f"Setup directory not found: {setup_dir}")

    if setup == 'All_scenes':
        return ['All']

    splits = []
    for name in sorted(os.listdir(setup_dir)):
        if name.startswith('train_') and name.endswith('.csv'):
            splits.append(name[len('train_'):-len('.csv')])

    if not splits:
        raise RuntimeError(f"No train split files found in: {setup_dir}")
    return splits


def _resolve_split_paths(data_dir, setup='All_scenes', split_name=None):
    setup_dir = os.path.join(data_dir, '4_setups', setup)
    if not os.path.isdir(setup_dir):
        raise FileNotFoundError(f"Setup directory not found: {setup_dir}")

    if setup == 'All_scenes':
        train_csv = os.path.join(setup_dir, 'train_All.csv')
        val_csv = os.path.join(setup_dir, 'test_All.csv')
        return train_csv, val_csv, 'All'

    available_splits = get_available_ferv39k_splits(data_dir, setup)
    if split_name is None:
        split_name = available_splits[0]
        print(f"[INFO] --split_name not provided. Using first available split: {split_name}")

    split_norm = _normalize_name(split_name)
    matched = None
    for s in available_splits:
        if _normalize_name(s) == split_norm:
            matched = s
            break
    if matched is None:
        raise ValueError(
            f"Split '{split_name}' not found in setup '{setup}'. Available: {available_splits}"
        )

    train_csv = os.path.join(setup_dir, f'train_{matched}.csv')
    val_csv = os.path.join(setup_dir, f'test_{matched}.csv')
    if not os.path.exists(val_csv):
        # Robust fallback when train/test naming differs by underscores/spaces.
        test_files = [n for n in os.listdir(setup_dir) if n.startswith('test_') and n.endswith('.csv')]
        val_csv = None
        for tf in test_files:
            candidate = tf[len('test_'):-len('.csv')]
            if _normalize_name(candidate) == _normalize_name(matched):
                val_csv = os.path.join(setup_dir, tf)
                break
        if val_csv is None:
            raise FileNotFoundError(f"Could not find matching test split for train split: {matched}")

    return train_csv, val_csv, matched


def create_ferv39k_dataloaders(data_dir, setup='All_scenes', split_name=None,
                              batch_size=8, num_workers=4, num_frames=16,
                              image_size=224, strong_aug=True, use_balanced_sampling=True,
                              minority_oversample_factor=15):
    train_csv, val_csv, resolved_split = _resolve_split_paths(data_dir, setup=setup, split_name=split_name)
    video_dir = os.path.join(data_dir, '0_7_LabelClips')
    frame_dir = os.path.join(data_dir, '2_ClipsforFaceCrop')

    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"Train split not found: {train_csv}")
    if not os.path.exists(val_csv):
        raise FileNotFoundError(f"Validation split not found: {val_csv}")
    if not os.path.exists(video_dir):
        raise FileNotFoundError(f"Video directory not found: {video_dir}")
    if not os.path.exists(frame_dir):
        raise FileNotFoundError(f"Frame directory not found: {frame_dir}")

    train_ds = FERV39KDataset(train_csv, video_dir, frame_dir, num_frames, image_size, get_train_transform(strong_aug))
    val_ds = FERV39KDataset(val_csv, video_dir, frame_dir, num_frames, image_size, get_val_transform())
    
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

    return train_loader, val_loader, class_counts, resolved_split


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


def cosine_decay_scheduler(optimizer, total_epochs, min_lr, base_lr):
    def lr_lambda(epoch):
        progress = epoch / float(max(1, total_epochs))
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


def plot_class_performance(class_recalls, emotion_dict, save_path):
    """Plot per-class recall with special highlighting for minorities"""
    plt.figure(figsize=(12, 7))
    emotions = [emotion_dict[i] for i in range(len(emotion_dict))]
    
    # Color code: Green > 50%, Orange 30-50%, Red < 30%
    colors = []
    for i, r in enumerate(class_recalls):
        if i in FERV39K_MINORITY_INDICES:  # Disgust and Fear - minority classes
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
    plt.title('Per-Class Recall Performance (Disgust & Fear = Minority Classes)', fontsize=14, fontweight='bold')
    plt.ylim(0, 1.1)
    plt.legend(fontsize=11)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ===================== MAIN =====================

def main():
    parser = argparse.ArgumentParser(description='AU-MambaFER ABLATION STUDY — FERV39K dataset')
    
    # Dataset
    parser.add_argument('--data_root', type=str, 
                       default=f'{os.environ.get("FER_ROOT", ".")}/dataset/Dynamic/FERV39K',
                       help='Path to FERV39K dataset')
    parser.add_argument('--output_dir', type=str, default=f'{os.environ.get("FER_ROOT", ".")}/OUTPUT_FERV39K_ABLATION',
                       help='Output directory')
    parser.add_argument('--setup', type=str, default='All_scenes',
                       choices=['All_scenes', '4_scenes', '22_scenes'],
                       help='FERV39K split setup under 4_setups')
    parser.add_argument('--split_name', type=str, default=None,
                       help='Split name for 4_scenes/22_scenes (e.g., DailyLife, Action). Ignored for All_scenes.')
    parser.add_argument('--all_folds', action='store_true', default=False,
                       help='Run all available splits sequentially for the selected setup')
    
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
    parser.add_argument('--dropout', type=float, default=0.35)  # Increased dropout
    
    # Week 1 Enhancements
    parser.add_argument('--use_lora', action='store_true', default=False,
                       help='Enable LoRA adaptation for backbone (4%% trainable params)')
    parser.add_argument('--lora_r', type=int, default=16,
                       help='LoRA rank (higher = more capacity; r=16 found optimal per ablation, see Table 4.7)')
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

    # ── Ablation switches ─────────────────────────────────────────────────────
    # Use --no_au / --no_mamba / --no_lora to selectively remove components.
    # Do NOT pass manual lambda overrides — let the script handle them correctly.
    parser.add_argument('--no_lora', dest='ablate_lora', action='store_true', default=False,
                       help='[ABLATION] Disable LoRA adapters (noLoRA variant)')
    parser.add_argument('--no_au', dest='ablate_au', action='store_true', default=False,
                       help='[ABLATION] Disable AU prototype bank (noAU variant)')
    parser.add_argument('--no_mamba', dest='ablate_mamba', action='store_true', default=False,
                       help='[ABLATION] Disable Mamba temporal blocks (noMamba variant)')
    # Legacy flag support (deprecated)
    parser.add_argument('--AU', dest='ablate_au_legacy', action='store_true', default=False,
                       help='[DEPRECATED] Use --no_au instead')
    parser.add_argument('--mamba', dest='ablate_mamba_legacy', action='store_true', default=False,
                       help='[DEPRECATED] Use --no_mamba instead')

    args = parser.parse_args()

    # Handle deprecated flags with warnings
    if getattr(args, 'ablate_au_legacy', False):
        print("[DEPRECATION WARNING] --AU is deprecated. Use --no_au to disable AU. "
              "Treating --AU as --no_au for this run.")
        args.ablate_au = True
    if getattr(args, 'ablate_mamba_legacy', False):
        print("[DEPRECATION WARNING] --mamba is deprecated. Use --no_mamba to disable Mamba. "
              "Treating --mamba as --no_mamba for this run.")
        args.ablate_mamba = True

    # FERV39K has 7 emotion classes in this AU prior configuration.
    if args.num_classes != 7:
        raise ValueError("This script is configured for 7-class FERV39K. Please use --num_classes 7.")

    # Convenience mode: run all available splits for selected setup
    if args.all_folds:
        if args.setup == 'All_scenes':
            print("[INFO] --all_folds with All_scenes has one split only. Running single split.")
            args.all_folds = False

    if args.all_folds:
        script_path = os.path.abspath(__file__)
        original_args = sys.argv[1:]

        # Remove --all_folds and any user-provided --split_name from child commands
        passthrough_args = []
        i = 0
        while i < len(original_args):
            token = original_args[i]
            if token == '--all_folds':
                i += 1
                continue
            if token == '--split_name':
                i += 2
                continue
            passthrough_args.append(token)
            i += 1

        split_names = get_available_ferv39k_splits(args.data_root, setup=args.setup)

        print("=" * 80)
        print(f"RUNNING ALL SPLITS SEQUENTIALLY ({args.setup})")
        print("=" * 80)

        split_return_codes = {}
        for split_name in split_names:
            cmd = [sys.executable, script_path, '--split_name', split_name] + passthrough_args
            print(f"\n[ALL_SPLITS] Starting split {split_name}: {' '.join(cmd)}")
            result = subprocess.run(cmd)
            split_return_codes[split_name] = result.returncode
            if result.returncode == 0:
                print(f"[ALL_SPLITS] Split {split_name} finished successfully.")
            else:
                print(f"[ALL_SPLITS] Split {split_name} failed with exit code {result.returncode}.")

        print("\n" + "=" * 80)
        print("ALL_SPLITS SUMMARY")
        print("=" * 80)
        for split_name in split_names:
            status = "OK" if split_return_codes[split_name] == 0 else f"FAIL ({split_return_codes[split_name]})"
            print(f"Split {split_name}: {status}")

        failed = [s for s, rc in split_return_codes.items() if rc != 0]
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

    # Two-phase training only makes sense when BOTH Mamba AND AU are active
    use_two_phase = args.two_phase and enable_mamba and enable_au

    # Stash effective (post-ablation-logic) values on args so save_run_config()
    # can report them without needing these locals passed around separately.
    args._effective_enable_lora = enable_lora
    args._effective_enable_mamba = enable_mamba
    args._effective_enable_au = enable_au
    args._effective_use_two_phase = use_two_phase

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    timestamp = datetime.now().strftime('%d%m%Y_%H%M%S')
    args._run_timestamp = timestamp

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

    split_tag = args.split_name if args.split_name else ('All' if args.setup == 'All_scenes' else 'auto')
    split_tag_safe = ''.join(ch if ch.isalnum() or ch in ['-', '_'] else '_' for ch in split_tag)
    output_dir = os.path.join(args.output_dir,
                             f'{args.backbone}_{args.loss_type}_minboost{args.minority_oversample}x{enhancement_str}_{args.setup}_{split_tag_safe}_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    log_file = os.path.join(output_dir, 'training_log.txt')
    
    def log(message):
        print(message)
        with open(log_file, 'a') as f:
            f.write(message + '\n')
    
    # Loud warning: a run with NO ablation flags set is nominally "the full model" by
    # elimination. If asymmetric temporal fusion is also off in that case, the run
    # silently degrades to symmetric Mamba blocks while still being reported/treated
    # as the flagship configuration.
    _is_nominal_full_run = not (args.ablate_mamba or args.ablate_au or args.ablate_lora)
    if _is_nominal_full_run and enable_mamba and not args.use_asymmetric_temporal:
        log("!"*80)
        log("[WARNING] No ablation flags set (nominal 'full' config), but "
            "--use_asymmetric_temporal was NOT passed — this run uses symmetric "
            "Mamba blocks only, NOT the asymmetric fusion contribution!")
        log("!"*80)
    if _is_nominal_full_run and not enable_lora:
        log("!"*80)
        log("[WARNING] No ablation flags set (nominal 'full' config), but "
            "--use_lora was NOT passed — this run has NO LoRA adaptation active, "
            "NOT the LoRA contribution!")
        log("!"*80)
    
    log("="*80)
    log("AU-MambaFER ABLATION STUDY — FERV39K")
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
    train_loader, val_loader, class_counts, resolved_split = create_ferv39k_dataloaders(
        args.data_root,
        setup=args.setup,
        split_name=args.split_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_frames=args.num_frames,
        image_size=args.image_size,
        strong_aug=args.strong_aug,
        use_balanced_sampling=args.balanced_sampling,
        minority_oversample_factor=args.minority_oversample,
    )
    log(f"Active setup/split: {args.setup}/{resolved_split}")
    
    log(f"\n>> Original class counts: {class_counts}")
    log(
        f"[!] Disgust: {class_counts[FERV39K_LABEL_TO_INDEX['Disgust']]} samples, "
        f"Fear: {class_counts[FERV39K_LABEL_TO_INDEX['Fear']]} samples"
    )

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
        use_lora=enable_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_asymmetric_temporal=args.use_asymmetric_temporal,
        transformer_layers=args.transformer_layers,
        num_prototypes=args.num_prototypes,
        use_mamba=enable_mamba,
        use_au=enable_au,
    ).to(device)

    # Log which Mamba backend actually got used — a silent CUDA/ABI mismatch causes
    # mamba_ssm's import to fail and the model to fall back to the pure-PyTorch
    # SelectiveSSM, which trains fine but is NOT the same architecture being ablated.
    if enable_mamba:
        if HAS_MAMBA:
            log("[MAMBA BACKEND] real mamba_ssm (CUDA kernel)")
        else:
            log("[MAMBA BACKEND] SelectiveSSM FALLBACK — mamba_ssm import failed, check CUDA/ABI install!")
    else:
        log("[MAMBA BACKEND] N/A (Mamba ablated via --ablate_mamba)")

    # Snapshot the full run config BEFORE training starts, so a reproducibility
    # record exists even if training later crashes or is killed.
    save_run_config(args, model, device, output_dir,
                     class_counts=class_counts, resolved_split=resolved_split,
                     train_loader=train_loader, val_loader=val_loader,
                     filename="run_config.json")
    log(f"[Config] Saved run_config.json → {output_dir}")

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
    
    scheduler = cosine_decay_scheduler(
        optimizer,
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
        alpha = (1.0 - 0.9999) / effective_num
        alpha = alpha / alpha.sum() * args.num_classes
        
        # Extra boost for Disgust and Fear (reduced from 2.0x to 1.5x to prevent overfitting)
        for idx in FERV39K_MINORITY_INDICES:
            alpha[idx] *= 1.5
        alpha = alpha / alpha.sum() * args.num_classes
        
        log(f"Focal Loss Configuration:")
        log(f"  Gamma: {args.focal_gamma} (higher = more focus on hard examples)")
        log(f"  Class weights (alpha):")
        emotion_names = FERV39K_EMOTION_ORDER
        for i, (name, weight) in enumerate(zip(emotion_names, alpha)):
            status = "[*]" if i in FERV39K_MINORITY_INDICES else "   "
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
            num_classes=args.num_classes,
            beta=args.cb_beta,
            gamma=args.focal_gamma
        )
    
    scaler = torch.cuda.amp.GradScaler(enabled=args.mixed_precision)

    overfit_counter = 0
    OVERFIT_THRESHOLD = 1.05
    OVERFIT_PATIENCE = 3
    MIN_EPOCHS_BEFORE_OVERFIT_STOP = 10

    # UAR-patience early stopping (Phase 3 / no-two-phase runs)
    es_no_improve = 0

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
        "fear_recall": [],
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

    emotion_dict = {i: n for i, n in enumerate(FERV39K_EMOTION_ORDER)}

    log("\n" + "="*80)
    log("STARTING TRAINING - WATCH DISGUST & FEAR RECALLS!")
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
            args.grad_clip, args.mixed_precision, ce_loss_fn, args.num_classes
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
            num_classes=args.num_classes,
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
        val_metrics = evaluate(eval_model, val_loader, device, args.mixed_precision, ce_loss_fn, args.num_classes)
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
        history["disgust_recall"].append(float(val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Disgust']]))
        history["fear_recall"].append(float(val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Fear']]))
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
            best_uar_disgust_recall = val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Disgust']]
            best_uar_fear_recall = val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Fear']]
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
                "disgust_recall": best_uar_disgust_recall,
                "fear_recall": best_uar_fear_recall,
            }
            torch.save(ckpt, os.path.join(output_dir, f"best_uar_model_{args.setup}_{resolved_split}.pth"))
            log(f"*** New best UAR! UAR: {best_uar:.4f}, WAR: {best_uar_war:.4f}")
            log(f"   Disgust: {best_uar_disgust_recall:.4f}, Fear: {best_uar_fear_recall:.4f}")

        # Save best-WAR model
        if val_metrics['war'] > best_war:
            best_war = val_metrics['war']
            best_war_epoch = epoch
            best_war_uar = val_metrics['uar']
            best_war_disgust_recall = val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Disgust']]
            best_war_fear_recall = val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Fear']]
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
                "disgust_recall": best_war_disgust_recall,
                "fear_recall": best_war_fear_recall,
            }
            torch.save(ckpt, os.path.join(output_dir, f"best_war_model_{args.setup}_{resolved_split}.pth"))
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
        disgust_r = val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Disgust']]
        fear_r = val_metrics['class_recall'][FERV39K_LABEL_TO_INDEX['Fear']]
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
            plot_training_curves(history, os.path.join(output_dir, 'training_curves.png'), epoch)
            plot_class_performance(
                val_metrics['class_recall'],
                emotion_dict,
                os.path.join(output_dir, f'class_performance_epoch{epoch}.png')
            )

        # Save history
        with open(os.path.join(output_dir, f"history.json"), "w") as f:
            json.dump(to_jsonable(history), f, indent=2)
        
        # ── Phase 2 UAR-based early exit: stop Phase 2 when Mamba-UAR plateaus ─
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
                log(f"[PHASE 3] AU head unfrozen ({n_unfrz:,} params). Full joint training.")
        # ────────────────────────────────────────────────────────────────────────

        # UAR patience early stopping (active in Phase 3 or no-two-phase)
        active_patience = args.early_stopping_patience
        if use_two_phase and current_phase < 3:
            active_patience = 9999  # disabled during phase 1 and 2
        # best_uar is already updated this epoch if improved → use >= so counter resets on new best
        if val_metrics['uar'] >= best_uar:
            es_no_improve = 0
        else:
            es_no_improve += 1
        if es_no_improve >= active_patience:
            log(f"\nEarly stopping at epoch {epoch}: UAR did not improve for "
                f"{active_patience} consecutive epochs (best={best_uar:.4f})")
            break

        # 5% overfitting guard — only active after epoch 10
        if epoch > MIN_EPOCHS_BEFORE_OVERFIT_STOP:
            if val_metrics['loss'] > train_metrics['loss'] * OVERFIT_THRESHOLD:
                overfit_counter += 1
                log(f"[OVERFIT] Val loss {val_metrics['loss']:.4f} > "
                    f"train * 1.05 ({train_metrics['loss'] * OVERFIT_THRESHOLD:.4f}) "
                    f"({overfit_counter}/{OVERFIT_PATIENCE})")
                if overfit_counter >= OVERFIT_PATIENCE:
                    log(f"\n Early stopping at epoch {epoch} "
                        f"(val loss exceeded 105% of train loss for "
                        f"{OVERFIT_PATIENCE} consecutive epochs)")
                    break
            else:
                if overfit_counter > 0:
                    log(f"[OVERFIT] Counter reset — val loss back within range.")
                overfit_counter = 0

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
    plot_training_curves(history, os.path.join(output_dir, 'final_curves.png'), epoch)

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

    # ── Save complete metrics summary (enables remake_plots.py to regenerate everything) ──
    metrics_summary = {
        "dataset": "FERV39K",
        "fold": "all",
        "split": getattr(args, 'split', 'all'),
        "setup": getattr(args, 'setup', ''),
        "ablation_config": {
            "no_mamba": getattr(args, 'ablate_mamba', False),
            "no_au":    getattr(args, 'ablate_au',    False),
            "no_lora":  getattr(args, 'ablate_lora',  False),
        },
        "emotion_names": list(emotion_dict.values()),
        "total_epochs_trained": epoch,
        "best_uar": {
            "epoch":            best_uar_epoch,
            "uar":              float(best_uar),
            "war":              float(best_uar_war),
            "disgust_recall":   float(best_uar_disgust_recall),
            "fear_recall":      float(best_uar_fear_recall),
            "class_recall":     best_uar_class_recall,
            "confusion_matrix": best_uar_confusion_matrix,
        },
        "best_war": {
            "epoch":            best_war_epoch,
            "uar":              float(best_war_uar),
            "war":              float(best_war),
            "disgust_recall":   float(best_war_disgust_recall),
            "fear_recall":      float(best_war_fear_recall),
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

    # Snapshot the config again AFTER training ends. Compared against the
    # pre-training run_config.json, this reveals any mid-run mutation of `args`
    # (e.g. args.phase1_epochs is overwritten on an early Phase-1 exit).
    save_run_config(args, model, device, output_dir,
                     class_counts=class_counts, resolved_split=resolved_split,
                     train_loader=train_loader, val_loader=val_loader,
                     filename="run_config_final.json")
    log(f"[Config] Saved run_config_final.json → {output_dir}")


if __name__ == "__main__":
    main()