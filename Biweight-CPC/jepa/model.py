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

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_HAS_SDPA = hasattr(F, "scaled_dot_product_attention")
def _ln(dim, eps=1e-6, bias=True):
    try:
        return nn.LayerNorm(dim, eps=eps, bias=bias)
    except TypeError:
        return nn.LayerNorm(dim, eps=eps)


def sinusoid_1d_pos(dim, num_patches):
    position = torch.arange(num_patches).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
    pe = torch.zeros(1, num_patches, dim)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return pe


def apply_mask(x, idx):
    """x: [B,N,D]，idx: [B,K]（保留的 token 下标）→ [B,K,D]"""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


class LayerScale(nn.Module):
    def __init__(self, dim, eps=0.1):
        super().__init__()
        self.weight = nn.Parameter(eps * torch.ones(dim))

    def forward(self, x):
        return x * self.weight


class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, bias=True,
                 attn_dropout=0.0, proj_dropout=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.attn_dropout = attn_dropout
        self.proj_drop = nn.Dropout(proj_dropout) if proj_dropout else nn.Identity()

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)          # [3,B,H,N,Dh]
        q, k, v = qkv[0], qkv[1], qkv[2]
        if _HAS_SDPA:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout)
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            if self.attn_dropout:
                attn = F.dropout(attn, p=self.attn_dropout, training=self.training)
            out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, proj_dim=None, qkv_bias=False, bias=True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        proj_dim = proj_dim or dim
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, proj_dim, bias=bias)

    def forward(self, q, x):
        b, n, c = q.shape
        q = self.q(q).reshape(b, n, self.num_heads, c // self.num_heads)
        q = q.permute(0, 2, 1, 3)
        b, N, c = x.shape
        kv = self.kv(x).reshape(b, N, 2, self.num_heads, c // self.num_heads)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        if _HAS_SDPA:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
            out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 dropout=0.0, bias=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout) if dropout else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, bias=True,
                 dropout=0.0, attn_dropout=0.0, eps=1e-6, layer_scale_eps=0.0):
        super().__init__()
        self.norm1 = _ln(dim, eps, bias)
        self.attn = Attention(dim, num_heads, qkv_bias, bias, attn_dropout, dropout)
        self.attn_ls = LayerScale(dim, layer_scale_eps) if layer_scale_eps else nn.Identity()
        self.norm2 = _ln(dim, eps, bias)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout=dropout, bias=bias)
        self.mlp_ls = LayerScale(dim, layer_scale_eps) if layer_scale_eps else nn.Identity()

    def forward(self, x):
        x = x + self.attn_ls(self.attn(self.norm1(x)))
        return x + self.mlp_ls(self.mlp(self.norm2(x)))


class PatchEmbedding(nn.Module):
    def __init__(self, dim, in_channels, patch_size, bias=True):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, dim, kernel_size=patch_size,
                              stride=patch_size, bias=bias)

    def forward(self, x):
        return self.proj(x).transpose(1, 2)


class AttentivePooler(nn.Module):

    def __init__(self, dim, num_heads, num_queries=1, qkv_bias=False, bias=True,
                 proj_dim=None):
        super().__init__()
        self.query_token = nn.Parameter(torch.empty(1, num_queries, dim))
        nn.init.trunc_normal_(self.query_token, mean=0.0, std=0.02)
        self.cross_attention_block = CrossAttention(
            dim, num_heads, proj_dim=proj_dim, qkv_bias=qkv_bias, bias=bias)

    def forward(self, x):
        q = self.query_token.repeat(x.size(0), 1, 1)
        return self.cross_attention_block(q, x)


class ViTEncoder(nn.Module):
    def __init__(self, in_ch, dim, depth, num_heads, patch, max_tokens,
                 num_registers=1, mlp_ratio=4.0, dropout=0.0, attn_dropout=0.0,
                 qkv_bias=False, bias=True, eps=1e-6, layer_scale_eps=0.0):
        super().__init__()
        self.embed_dim = dim
        self.num_registers = int(num_registers)
        self.max_tokens = int(max_tokens)
        self.patch_embed = PatchEmbedding(dim, in_ch, patch, bias=bias)
        self.register_buffer("pos_embed", sinusoid_1d_pos(dim, self.max_tokens),
                             persistent=False)
        if self.num_registers > 0:
            self.registers = nn.Parameter(torch.empty(1, self.num_registers, dim))
            nn.init.trunc_normal_(self.registers, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            Block(dim, num_heads, mlp_ratio, qkv_bias, bias, dropout, attn_dropout,
                  eps, layer_scale_eps) for _ in range(depth)])
        self.norm = _ln(dim, eps, bias)
        self._init_weights(depth)

    def _init_weights(self, depth):
        for name, m in self.named_modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                if name.endswith("mlp.fc2") or name.endswith("attn.proj"):
                    std = 0.02 / math.sqrt(2 * depth)   # 残差投影缩放初始化
                else:
                    std = 0.02
                nn.init.trunc_normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x, idx=None):
        t = self.patch_embed(x)                       # [B,N,D]
        t = t + self.pos_embed[:, :t.size(1)]
        if idx is not None:
            t = apply_mask(t, idx)
        if self.num_registers > 0:
            t = torch.cat([self.registers.repeat(t.size(0), 1, 1), t], 1)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)
        return t[:, :self.num_registers], t[:, self.num_registers:]

    def forward(self, x, idx=None):
        return self.encode(x, idx)


class Predictor(nn.Module):
    def __init__(self, dim, pred_dim, depth, pred_heads, max_tokens,
                 mlp_ratio=4.0, qkv_bias=False, bias=True, eps=1e-6,
                 dropout=0.0, attn_dropout=0.0, enc_depth=None):
        super().__init__()
        enc_depth = int(enc_depth if enc_depth is not None else depth)
        self.embed = nn.Linear(dim, pred_dim, bias=bias)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.register_buffer("pos_embed", sinusoid_1d_pos(pred_dim, max_tokens),
                             persistent=False)
        self.blocks = nn.ModuleList([
            Block(pred_dim, pred_heads, mlp_ratio, qkv_bias, bias,
                  dropout, attn_dropout, eps, 0.0) for _ in range(depth)])
        self.norm = _ln(pred_dim, eps, bias)
        self.proj = nn.Linear(pred_dim, dim, bias=bias)

        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = 0.02 / math.sqrt(2 * enc_depth) if (
                    name.endswith("mlp.fc2") or name.endswith("attn.proj")) else 0.02
                nn.init.trunc_normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.mask_token, mean=0.0, std=0.02)

    def forward(self, ctx_emb, ctx_idx, tgt_idx):
        b, n_tgt = tgt_idx.size(0), tgt_idx.size(1)
        pos = self.pos_embed.repeat(b, 1, 1)
        x = self.embed(ctx_emb) + apply_mask(pos, ctx_idx)
        m = self.mask_token.repeat(b, n_tgt, 1) + apply_mask(pos, tgt_idx)
        x = torch.cat([x, m], 1)
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x)[:, -n_tgt:])



def sample_block_mask(num_patches, num_keep, min_block_size, rng):
    intervals = [(0, num_patches)]
    num_mask = num_patches - num_keep
    total_mask = 0
    while total_mask < num_mask:
        if not intervals:                     
            break
        arr = np.array(intervals, dtype=np.int64).reshape(-1, 2)
        sizes = np.diff(arr, axis=1).ravel()
        idx = int(rng.choice(len(intervals), p=sizes / sizes.sum()))
        start, end = intervals.pop(idx)
        interval_size = end - start
        max_block = num_mask - total_mask
        if max_block >= min_block_size:
            block = int(rng.integers(min_block_size, max_block + 1))
        else:
            block = max_block
        if interval_size <= block:
            total_mask += interval_size       
        else:
            if max_block >= min_block_size:
                split = int(rng.integers(start, end - block + 1))
            else:
                attach = []
                if start > 0:
                    attach.append(start)
                if end < num_patches:
                    attach.append(end - block)
                split = int(rng.choice(attach)) if attach else start
            intervals.append((start, split))
            intervals.append((split + block, end))
            total_mask += block
    remaining = int(sum(e - s for s, e in intervals))
    assert total_mask + remaining == num_patches, (
        f"掩码数量不守恒：masked={total_mask} remaining={remaining} "
        f"num_patches={num_patches}")
    m = np.zeros(num_patches, dtype=np.float32)
    for s, e in intervals:
        m[s:e] = 1.0
    return m



class JEPAModel(nn.Module):
    def __init__(self, input_channels=12, input_size=16000, patch=25,
                 dim=384, depth=8, heads=6,
                 predictor_dim=192, predictor_depth=8, predictor_heads=6,
                 n_registers=1, drop=0.0, attn_drop=0.0,
                 qkv_bias=False, bias=True, norm_eps=1e-6, layer_scale_eps=0.0,
                 num_classes=None, head="register", head_drop=0.5,
                 mask_ratio=(0.75, 0.85), min_block_frac=0.05,
                 ema_start=0.998, ema_end=0.9995, loss="l1",
                 bidirectional=False, fusion_mode="jepa"):
        super().__init__()
        self.input_channels = input_channels
        self.patch = int(patch)
        self.n_tokens = int(input_size) // self.patch
        self.num_classes = num_classes
        self.bidirectional = False
        self.fusion_mode = fusion_mode
        self.skip_encoder = False
        self.encoder_downsampling_factor = self.patch
        self.encoder_output_dim = dim
        self.n_hidden = dim
        self.loss_type = loss

        self.mask_ratio = tuple(mask_ratio)
        self.min_block = max(1, int(round(self.n_tokens * min_block_frac)))
        self.ema_start, self.ema_end = float(ema_start), float(ema_end)
        self._last = {}
        self._rng = np.random.default_rng(int(torch.initial_seed()) % (2 ** 31))

        common = dict(in_ch=input_channels, dim=dim, depth=depth, num_heads=heads,
                      patch=self.patch, max_tokens=self.n_tokens,
                      num_registers=n_registers, mlp_ratio=4.0, dropout=drop,
                      attn_dropout=attn_drop, qkv_bias=qkv_bias, bias=bias,
                      eps=norm_eps, layer_scale_eps=layer_scale_eps)

        if num_classes is None:
            self.context_encoder = ViTEncoder(**common)
            self.predictor = Predictor(dim, predictor_dim, predictor_depth,
                                       predictor_heads, self.n_tokens,
                                       qkv_bias=qkv_bias, bias=bias, eps=norm_eps,
                                       dropout=drop, attn_dropout=attn_drop,
                                       enc_depth=depth)
            import copy
            self.target_encoder = copy.deepcopy(self.context_encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
            self.target_encoder.eval()
        else:
            self.encoder = ViTEncoder(**common)
            self.head_mode = head
            if head == "attn":
                self.head = AttentivePooler(dim, heads, proj_dim=num_classes,
                                            qkv_bias=qkv_bias, bias=bias)
            elif head == "register":
                self.head = nn.Linear(dim, num_classes, bias=bias)
            else:
                raise ValueError(f"未知 head: {head}")
            for m in self.head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, mean=0.0, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ EMA
    def _ema_momentum(self, step, total):
        if total <= 1:
            return self.ema_end
        return self.ema_start + (self.ema_end - self.ema_start) * min(
            max(step / total, 0.0), 1.0)

    @torch.no_grad()
    def update_ema(self, step=0, total_steps=1):
        m = self._ema_momentum(step, total_steps)
        for pz, ph in zip(self.context_encoder.parameters(),
                          self.target_encoder.parameters()):
            ph.data = m * ph.data + (1.0 - m) * pz.data
        self._last["ema_m"] = m

    def get_aux_report(self):
        return {k: float(v) for k, v in self._last.items()}

    def get_contrastive_loss(self):
        return torch.zeros((), device=next(iter(self.parameters())).device)

    def forward(self, x, labels=None):
        if self.num_classes is None:
            raise RuntimeError("预训练模式用 cpc_loss()")
        reg, tok = self.encoder(x)
        if self.head_mode == "attn":
            return self.head(tok)[:, 0]        
        return self.head(reg[:, 0])            

    def cpc_loss(self, x, **kw):
        b, _, t = x.shape
        n_tok = min(self.n_tokens, t // self.patch)
        keep_ratio = 1.0 - float(self._rng.uniform(*self.mask_ratio))
        n_keep = max(1, int(math.ceil(keep_ratio * n_tok)))
        n_keep = min(n_keep, n_tok - 1)

        masks = np.stack([sample_block_mask(n_tok, n_keep, self.min_block, self._rng)
                          for _ in range(b)]).astype(np.float32)
        keep = torch.from_numpy(masks).to(x.device)                  
        n_keep_t = int(keep.sum(1)[0].item())
        n_mask = n_tok - n_keep_t

        ctx_idx = keep.argsort(dim=1, descending=True)[:, :n_keep_t].long()
        tgt_idx = (1.0 - keep).argsort(dim=1, descending=True)[:, :n_mask].long()

        z = self.context_encoder.encode(x, ctx_idx)[1]
        z = self.predictor(z, ctx_idx, tgt_idx)

        with torch.no_grad():
            h = self.target_encoder.encode(x, None)[1]
            h = apply_mask(h, tgt_idx).detach()

        if self.loss_type == "l1":
            loss = (z - h).abs().mean()          
        else:
            loss = F.smooth_l1_loss(z, h)
        with torch.no_grad():
            cos = F.cosine_similarity(z.float(), h.float(), dim=-1).mean()
            self._last.update({"jepa_loss": float(loss.detach()), "cos": float(cos),
                               "mask_ratio": n_mask / n_tok, "n_ctx": n_keep_t})
        return loss, cos


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def describe_model(m):
    if isinstance(m, JEPAModel):
        if m.num_classes is None:
            return (f"JEPA ViT d={m.encoder_output_dim} patch={m.patch} "
                    f"tokens={m.n_tokens} loss={m.loss_type} | "
                    f"可训练 {count_params(m):,}")
        return (f"JEPA ViT d={m.encoder_output_dim} head={m.head_mode} | "
                f"可训练 {count_params(m):,}")
    return type(m).__name__