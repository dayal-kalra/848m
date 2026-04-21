import math
from typing import Dict

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=128, patch_size=16, img_size=224):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.img_size = img_size

        self.num_patches = (img_size // patch_size) ** 2
        patch_dim = in_chans * patch_size * patch_size
        self.proj = nn.Linear(patch_dim, embed_dim)

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.patch_size

        x = x.view(b, c, h // p, p, w // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(b, self.num_patches, -1)
        x = self.proj(x)
        return x


class SinCosPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 5000):
        super().__init__()

        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2).float() / dim)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)
        self.w_v = nn.Linear(embed_dim, embed_dim)
        self.w_o = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, return_attn=False):
        b, l, d = query.size()
        s = key.size(1)

        q = self.w_q(query)
        k = self.w_k(key)
        v = self.w_v(value)

        q = q.view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(b, l, d)
        out = self.w_o(context)

        if return_attn:
            return out, attn
        return out


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.last_attn = None

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, save_attn=False):
        if save_attn:
            attn_out, attn = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), return_attn=True)
            self.last_attn = attn
        else:
            attn_out = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))

        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class SingleModalViT(nn.Module):
    def __init__(
        self,
        num_classes=7,
        img_size=224,
        patch_size=16,
        embed_dim=128,
        depth=4,
        num_heads=4,
        dropout=0.1,
    ):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

        self.patch = PatchEmbed(in_chans=3, embed_dim=embed_dim, patch_size=patch_size, img_size=img_size)
        num_patches = (img_size // patch_size) ** 2

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_encoder = SinCosPositionalEncoding(embed_dim, max_len=num_patches + 1)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)

    def forward(self, x, label=None, save_attn=False):
        b = x.size(0)
        x = self.patch(x)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_encoder(x)

        for block in self.blocks:
            x = block(x, save_attn=save_attn)

        x = self.norm(x)
        logits = self.head(x[:, 0])

        loss = None
        if label is not None:
            loss = self.criterion(logits, label)

        return {"pred": logits, "loss": loss}


class MultiModalViT(nn.Module):
    def __init__(
        self,
        num_classes=7,
        img_size=224,
        patch_size=16,
        embed_dim=128,
        depth=4,
        num_heads=4,
        dropout=0.1,
    ):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

        self.vision_patch = PatchEmbed(in_chans=3, embed_dim=embed_dim, patch_size=patch_size, img_size=img_size)
        self.audio_patch = PatchEmbed(in_chans=3, embed_dim=embed_dim, patch_size=patch_size, img_size=img_size)
        self.tactile_patch = PatchEmbed(in_chans=3, embed_dim=embed_dim, patch_size=patch_size, img_size=img_size)

        num_patches = (img_size // patch_size) ** 2 * 3
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_encoder = SinCosPositionalEncoding(embed_dim, max_len=num_patches + 1)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)

    def forward(self, batch: Dict[str, torch.Tensor], save_attn=False):
        vision = batch["vision"]
        audio = batch["audio"]
        tactile = batch["tactile"]
        label = batch.get("label", None)

        b = vision.size(0)
        v = self.vision_patch(vision)
        a = self.audio_patch(audio)
        t = self.tactile_patch(tactile)

        x = torch.cat([v, a, t], dim=1)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_encoder(x)

        for block in self.blocks:
            x = block(x, save_attn=save_attn)

        x = self.norm(x)
        logits = self.head(x[:, 0])

        loss = None
        if label is not None:
            loss = self.criterion(logits, label)

        return {"pred": logits, "loss": loss}


def count_total_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
