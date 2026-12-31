# Copyright (C) 2026 Wang Chenxu
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 3 as
# published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: GPL-3.0-only
# -*- coding: utf-8 -*-
import math

import torch
import torch.nn.functional as F
from torch import nn


def _ln(dim, eps=1e-6, bias=True):
    try:
        return nn.LayerNorm(dim, eps=eps, bias=bias)
    except TypeError:
        return nn.LayerNorm(dim, eps=eps)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop else nn.Identity()

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop) if drop else nn.Identity()

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, drop=0.0,
                 attn_drop=0.0, eps=1e-6, init_values=0.0):
        super().__init__()
        self.norm1 = _ln(dim, eps)
        self.attn = Attention(dim, num_heads, qkv_bias, attn_drop, drop)
        self.norm2 = _ln(dim, eps)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim)) if init_values > 0 else None
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim)) if init_values > 0 else None

    def forward(self, x):
        h = self.attn(self.norm1(x))
        x = x + (self.gamma_1 * h if self.gamma_1 is not None else h)
        h = self.mlp(self.norm2(x))
        return x + (self.gamma_2 * h if self.gamma_2 is not None else h)


class PatchEmbed2D(nn.Module):
    def __init__(self, dim, in_ch=1, patch_t=50):
        super().__init__()
        self.patch_t = int(patch_t)
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=(1, self.patch_t),
                              stride=(1, self.patch_t))

    def forward(self, x):
        """x: [B, 1, L, T] -> tokens [B, L*T/pt, dim] 以及网格 (gh, gw)"""
        t = self.proj(x)                       # [B, dim, L, T/pt]
        b, d, gh, gw = t.shape
        return t.flatten(2).transpose(1, 2), (gh, gw)


def patchify(x, patch_t):
    """x: [B,1,L,T] -> [B, N, patch_dim]"""
    b, c, gh, T = x.shape
    gw = T // patch_t
    x = x.reshape(b, c, gh, gw, patch_t)       # [B,1,L,gw,pt]
    x = x.permute(0, 2, 3, 1, 4)               # [B,L,gw,1,pt]
    return x.reshape(b, gh * gw, c * patch_t)


def unpatchify(x, patch_t, gh, gw, c=1):
    """[B, N, c*pt] -> [B, c, gh, gw*pt]"""
    b = x.shape[0]
    x = x.reshape(b, gh, gw, c, patch_t)
    x = x.permute(0, 3, 1, 2, 4)               # [B,c,gh,gw,pt]
    return x.reshape(b, c, gh, gw * patch_t)


def interpolate_pos(pos_embed, gh0, gw0, gh, gw):
    """pos_embed: [1, gh0*gw0, D]，双线性插值到 (gh, gw)"""
    if (gh0, gw0) == (gh, gw):
        return pos_embed
    d = pos_embed.shape[-1]
    p = pos_embed.reshape(1, gh0, gw0, d).permute(0, 3, 1, 2)   # [1,D,gh0,gw0]
    p = F.interpolate(p, size=(gh, gw), mode="bilinear", align_corners=False)
    return p.permute(0, 2, 3, 1).reshape(1, gh * gw, d)


def random_masking(x, mask_ratio):
    b, L, d = x.shape
    len_keep = int(L * (1 - mask_ratio))
    noise = torch.rand(b, L, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    x_kept = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, d))
    mask = torch.ones([b, L], device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return x_kept, mask, ids_restore

class MAEModel(nn.Module):
    def __init__(self, input_channels=12, input_size=1000, patch_t=50,
                 dim=768, depth=12, heads=12,
                 decoder_dim=512, decoder_depth=8, decoder_heads=16,
                 mask_ratio=0.75, norm_pix_loss=True, drop=0.0, attn_drop=0.0,
                 init_values=0.0, norm_eps=1e-6,
                 num_classes=None, head_drop=0.0, use_cls_token=True,
                 bidirectional=False, fusion_mode="mae"):
        super().__init__()
        self.input_channels = int(input_channels)
        self.patch_t = int(patch_t)
        self.input_size = int(input_size)
        self.n_tokens = (self.input_size // self.patch_t) * self.input_channels
        self.grid = (self.input_channels, self.input_size // self.patch_t)
        self.num_classes = num_classes
        self.mask_ratio = float(mask_ratio)
        self.norm_pix_loss = bool(norm_pix_loss)
        self.drop = float(drop)

        # 与 CPCModel / JEPAModel 对齐的 duck-typing 属性
        self.bidirectional = False
        self.fusion_mode = fusion_mode
        self.skip_encoder = False
        self.encoder_output_dim = dim
        self.n_hidden = dim
        self.encoder_downsampling_factor = self.patch_t

        self.patch_embed = PatchEmbed2D(dim, 1, self.patch_t)
        gh, gw = self.grid
        self.blocks = nn.ModuleList([
            Block(dim, heads, 4.0, True, drop, attn_drop, norm_eps, init_values)
            for _ in range(depth)])
        self.norm = _ln(dim, norm_eps)

        if num_classes is None:
            self.use_cls_token = bool(use_cls_token)
            if self.use_cls_token:
                self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
                nn.init.trunc_normal_(self.cls_token, std=0.02)
            n_pos = gh * gw + (1 if self.use_cls_token else 0)
            self.pos_embed = nn.Parameter(torch.zeros(1, n_pos, dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.decoder_embed = nn.Linear(dim, decoder_dim, bias=True)
            self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
            self.decoder_pos_embed = nn.Parameter(torch.zeros(1, n_pos, decoder_dim))
            self.decoder_blocks = nn.ModuleList([
                Block(decoder_dim, decoder_heads, 4.0, True, drop, attn_drop, norm_eps, 0.0)
                for _ in range(decoder_depth)])
            self.decoder_norm = _ln(decoder_dim, norm_eps)
            self.decoder_pred = nn.Linear(decoder_dim, self.patch_t, bias=True)
            nn.init.trunc_normal_(self.mask_token, std=0.02)
            nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
            self._init_mae_weights(depth, decoder_depth)
        else:
            self.use_cls_token = False
            self.pos_embed = nn.Parameter(torch.zeros(1, gh * gw, dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.head = nn.Linear(dim, num_classes)
            nn.init.trunc_normal_(self.head.weight, std=0.02)
            nn.init.zeros_(self.head.bias)
            self._init_mae_weights(depth, None)

    def _init_mae_weights(self, depth, decoder_depth):
        def _init(mod, d, mlp_ratio=4.0):
            def _f(m):
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.constant_(m.weight, 1.0)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
            mod.apply(_f)
        for blk in self.blocks:
            _init(blk, depth)
        _init(self.norm, depth)
        if decoder_depth is not None and hasattr(self, "decoder_blocks"):
            for blk in self.decoder_blocks:
                _init(blk, decoder_depth)
            _init(self.decoder_norm, decoder_depth)

    def get_aux_report(self):
        return {k: float(v) for k, v in getattr(self, "_last", {}).items()}

    def get_contrastive_loss(self):
        return torch.zeros((), device=next(iter(self.parameters())).device)

    def _pos_for(self, grid, pe):
        gh, gw = grid
        gh0, gw0 = self.grid
        if pe.shape[1] == gh0 * gw0 + 1:
            body = interpolate_pos(pe[:, 1:], gh0, gw0, gh, gw)
            return torch.cat([pe[:, :1], body.to(pe.dtype)], dim=1)
        return interpolate_pos(pe, gh0, gw0, gh, gw)

    def forward(self, x, labels=None):
        if self.num_classes is None:
            raise RuntimeError("MAE 预训练模式用 cpc_loss()")
        if x.dim() == 3:                       
            x = x.unsqueeze(1)
        tok, grid = self.patch_embed(x)
        tok = tok + self._pos_for(grid, self.pos_embed)
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        feat = tok.mean(dim=1)              
        return self.head(feat)

    def cpc_loss(self, x, **kw):
        if x.dim() == 3:
            raw = x.unsqueeze(1)               # [B,1,12,T]
        else:
            raw = x
        b = raw.size(0)

        tok, grid = self.patch_embed(raw)
        gh, gw = grid
        pos = self._pos_for(grid, self.pos_embed)
        if self.use_cls_token:
            tok = tok + pos[:, 1:]
            cls = (self.cls_token + pos[:, :1]).expand(b, -1, -1)
            tok, mask, ids_restore = random_masking(tok, self.mask_ratio)
            tok = torch.cat([cls, tok], dim=1)
        else:
            tok = tok + pos
            tok, mask, ids_restore = random_masking(tok, self.mask_ratio)
        for blk in self.blocks:
            tok = blk(tok)
        latent = self.norm(tok)
        n_patch_vis = latent.size(1) - (1 if self.use_cls_token else 0)
        z = self.decoder_embed(latent)
        n_all = ids_restore.size(1)
        mask_tokens = self.mask_token.repeat(b, n_all - n_patch_vis, 1)
        if self.use_cls_token:
            z_patch = torch.cat([z[:, 1:], mask_tokens], dim=1)
            z_patch = torch.gather(z_patch, 1,
                                   ids_restore.unsqueeze(-1).expand(-1, -1, z.size(-1)))
            z_ = torch.cat([z[:, :1], z_patch], dim=1)
        else:
            z_ = torch.cat([z, mask_tokens], dim=1)
            z_ = torch.gather(z_, 1, ids_restore.unsqueeze(-1).expand(-1, -1, z.size(-1)))
        z_ = z_ + self._pos_for(grid, self.decoder_pos_embed)
        for blk in self.decoder_blocks:
            z_ = blk(z_)
        z_ = self.decoder_norm(z_)
        if self.use_cls_token:
            z_ = z_[:, 1:]                                   # 丢弃 cls
        pred = self.decoder_pred(z_)                         # [B, N, patch_t]

        target = patchify(raw, self.patch_t)                # [B, N, patch_t]
        if self.norm_pix_loss:
            mu = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mu) / (var + 1e-6) ** 0.5

        loss_map = ((pred - target) ** 2).mean(dim=-1)      # [B, N]
        loss = (loss_map * mask).sum() / mask.sum().clamp(min=1.0)

        with torch.no_grad():
            mse_all = ((pred - target) ** 2).mean(dim=-1).mean()
            self._last = {
                "mae_loss": float(loss.detach()),
                "mse_all": float(mse_all),
                "mask_ratio": self.mask_ratio,
                "n_vis": float(n_patch_vis),
            }
        return loss, mse_all


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def describe_model(m):
    if isinstance(m, MAEModel):
        op = "MAE" if m.num_classes is None else "MAE-finetune"
        return (f"{op} ViT d={m.encoder_output_dim} patch=(1,{m.patch_t}) "
                f"tokens={m.n_tokens} mask={m.mask_ratio:g} | 可训练 {count_params(m):,}")
    return type(m).__name__
