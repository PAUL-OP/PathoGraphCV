"""Attention-based Multiple Instance Learning (AttnMIL) tissue classifier over 3x4 tile bags."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class AttnMILTissueNet(nn.Module):
    """Encodes K=12 tiles per ROI with ResNet18, scores gated attention per tile,
    and outputs 4-class logits, ROI embedding, tile attention weights, and per-tile logits.
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        enc = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        feat_dim = enc.fc.in_features
        enc.fc = nn.Identity()
        self.encoder = enc

        self.attn_V = nn.Linear(feat_dim, 128)
        self.attn_U = nn.Linear(feat_dim, 128)
        self.attn_w = nn.Linear(128, 1)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self.tile_head = nn.Linear(feat_dim, num_classes)

    def forward(self, bags: torch.Tensor):
        """bags: (B, K, 3, H, W) float tensor."""
        B, K, C, H, W = bags.shape
        feats = self.encoder(bags.view(B * K, C, H, W)).view(B, K, -1)  # (B, K, 512)

        # Gated attention pooling (Ilse et al. style)
        a_scores = self.attn_w(torch.tanh(self.attn_V(feats)) * torch.sigmoid(self.attn_U(feats))).squeeze(-1)
        attn = F.softmax(a_scores, dim=1)  # (B, K)

        roi_emb = torch.sum(attn.unsqueeze(-1) * feats, dim=1)  # (B, 512)
        logits = self.head(roi_emb)
        tile_logits = self.tile_head(feats)  # (B, K, 4)
        return logits, roi_emb, attn, tile_logits
