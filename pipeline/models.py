import torch
import torch.nn as nn

import torch.nn.functional as F
import numpy as np
from nystrom_attention import NystromAttention


class ABMIL(nn.Module):
    def __init__(self, L, p=0.25):
        super().__init__()
        self.L = L
        self.D = max(1, int(self.L / 4))
        self.K = 1
        self.attention_V = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh(),
            nn.Dropout(p)
        )
        self.attention_U = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Sigmoid(),
            nn.Dropout(p)
        )
        self.attention_weights = nn.Linear(self.D, self.K)

    def forward(self, features):
        # features: (n_instances, L)
        A_V = self.attention_V(features)
        A_U = self.attention_U(features)
        weighted_att = A_V * A_U
        w = torch.softmax(self.attention_weights(weighted_att), dim=0)  # (n_instances, 1)
        embedding = torch.sum(features * w, dim=0)  # (L,)
        return embedding, w.squeeze(-1)

class shABMIL(nn.Module):
    def __init__(self, n_classes, L, p=0.25):
        super().__init__()
        self.ABMIL = ABMIL(L, p)
        self.classifier = nn.Linear(L, n_classes)

    def forward(self, features):
        # features: (n_instances, L)
        embedding, w = self.ABMIL(features)
        output = self.classifier(embedding)
        return output.unsqueeze(0), w


class TransMIL(nn.Module):
    def __init__(self, n_classes, in_dim=1024):
        super().__init__()
        self.core = TransMILCore(n_classes, in_dim=in_dim)

    def forward(self, features):
        if features.dim() == 2:
            features = features.unsqueeze(0)
        logits = self.core(features)
        return logits, None


############
# transmil #------------------------------------------------------------------------
############


class TransLayer(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(dim=dim,
                                     dim_head=dim // 8,
                                     heads=8,
                                     num_landmarks=dim // 2,
                                     pinv_iterations=6,
                                     residual=True,
                                     dropout=0.1)

    def forward(self, x):
        return x + self.attn(self.norm(x))


class PPEG(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7 // 2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim)

    def forward(self, x, H, W):
        B, _, C = x.shape
        cls_token, feat_token = x[:, 0], x[:, 1:]
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W)
        x = self.proj(cnn_feat) + cnn_feat + self.proj1(cnn_feat) + self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        return torch.cat((cls_token.unsqueeze(1), x), dim=1)


class TransMILCore(nn.Module):
    def __init__(self, n_classes, in_dim=1024, mid_dim=512):
        super().__init__()
        self.pos_layer = PPEG(dim=mid_dim)
        self._fc1 = nn.Sequential(nn.Linear(in_dim, mid_dim), nn.ReLU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, mid_dim))
        self.layer1 = TransLayer(dim=mid_dim)
        self.layer2 = TransLayer(dim=mid_dim)
        self.norm = nn.LayerNorm(mid_dim)
        self._fc2 = nn.Linear(mid_dim, n_classes)

    def forward(self, x):
        h = self._fc1(x)
        H = h.shape[1]
        _H = int(np.ceil(np.sqrt(H)))
        _W = _H
        add_len = _H * _W - H
        h = torch.cat([h, h[:, :add_len, :]], dim=1)
        B = h.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1).to(h.device)
        h = torch.cat((cls_tokens, h), dim=1)
        h = self.layer1(h)
        h = self.pos_layer(h, _H, _W)
        h = self.layer2(h)
        h = self.norm(h)[:, 0]
        return self._fc2(h)
