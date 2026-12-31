# Based on ecg-selfsupervised
#   https://github.com/tmehari/ecg-selfsupervised (GPLv3).
# Original portions remain copyright of their original authors.
#
# Heavily modified by Wang Chenxu on 2026-12-25.
# Modifications Copyright (C) 2026 Wang Chenxu.
#
# This file is distributed under the GNU General Public License version 3.
# See LICENSE for the full text.
# SPDX-License-Identifier: GPL-3.0-only
__all__ = ['CPCEncoder', 'CPCModel', 'AdaptiveConcatPoolRNN', 'CPCClassifier',
           'BidirectionalFusion', 'SegmentContextGateFusion',
           'batch_pisd']

import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np

from clinical_ts.basic_conv1d import _conv1d
from .basic_conv1d import listify, bn_drop_lin


def batch_pisd(X, Y):
    X = X.float()
    Y = Y.float()
    ed = torch.sqrt(torch.sum((X - Y) ** 2, dim=-1) + 1e-8)
    diff_x = X[:, :, 1:] - X[:, :, :-1]
    diff_y = Y[:, :, 1:] - Y[:, :, :-1]
    ce_x = torch.sqrt(torch.sum(diff_x ** 2, dim=-1) + 1e-8)
    ce_y = torch.sqrt(torch.sum(diff_y ** 2, dim=-1) + 1e-8)
    cf = torch.maximum(ce_x, ce_y) / (torch.minimum(ce_x, ce_y) + 1e-8)
    cid = ed * cf
    return torch.mean(cid, dim=1)


class SegmentContextGateFusion(nn.Module):
    def __init__(self, dim, gate_hidden=None):
        super().__init__()
        self.dim = int(dim)
        self.gate_hidden = int(gate_hidden) if gate_hidden else max(2 * self.dim // 4, 1)

        joint = 2 * self.dim
        self.gate = nn.Sequential(
            nn.Linear(joint, self.gate_hidden),
            nn.GELU(),
            nn.Linear(self.gate_hidden, joint),
            nn.Sigmoid(),
        )
        self.seg_score = nn.Sequential(
            nn.Linear(joint, 1),
            nn.Sigmoid(),
        )

        self.out_dim = 2 * joint          
        self.pooled = True
        self._last = {}
    def _zero(self):
        for p in self.parameters():
            return p.sum() * 0.0
        return torch.zeros((), device=torch.device('cpu'))

    def forward(self, h_f, h_b=None, target=None):
        if h_b is None:
            h_b = h_f

        f, b = h_f, h_b                              

        joint = torch.cat([f, b], dim=-1)            
        gate = self.gate(joint)                      
        g_f, g_b = gate.chunk(2, dim=-1)             

        u = torch.cat([g_f * f, g_b * b], dim=-1)    
        w = self.seg_score(u)                        
        z = u * w

        avg = z.sum(dim=1) / (w.sum(dim=1) + 1e-6)   
        mx = z.max(dim=1)[0]                         

        with torch.no_grad():
            self._last = {
                'T': torch.as_tensor(float(h_f.size(1)), device=u.device),
                'w_mean': w.mean().detach(),
                'w_min': w.min().detach(),
                'w_max': w.max().detach(),
                'g_f_mean': g_f.mean().detach(),
                'g_b_mean': g_b.mean().detach(),
            }
        return torch.cat([avg, mx], dim=-1)          # [B, 4H]

    def contrastive_loss(self):
        return self._zero()

    def _last_items(self):
        return {k: float(v) for k, v in self._last.items()}


class BidirectionalFusion(nn.Module):

    def __init__(self, in_dim, mode='concat',new_gate_hidden=None):
        super().__init__()
        self.mode = str(mode).lower()
        self.in_dim = int(in_dim)
        self.pooled = False

        if self.mode == 'concat':
            self.proj = nn.Linear(in_dim * 2, in_dim)
            self.out_dim = in_dim
            self.pooled = False
        elif self.mode == 'new':
            self.context_fuse = SegmentContextGateFusion(
                in_dim,
                gate_hidden=new_gate_hidden,
            )
            self.out_dim = self.context_fuse.out_dim
            self.pooled = True
        else:
            raise ValueError(
                f"Unknown fusion mode: {mode}. "
                f"Choose from ['concat', 'new']"
            )

    def forward(self, h_f, h_b=None, target=None):
        if self.mode == 'concat':
            return self.proj(torch.cat([h_f, h_b], dim=-1))
        if self.mode == 'new':
            return self.context_fuse(h_f, h_b)

# --------------------------------------------------------------------------------------
# CPC 主体
# --------------------------------------------------------------------------------------
class CPCEncoder(nn.Sequential):
    def __init__(self, input_channels, strides=[5, 4, 2, 2, 2], kss=[10, 8, 4, 4, 4],
                 features=[512, 512, 512, 512], bn=False):
        assert(len(strides) == len(kss) and len(strides) == len(features))
        lst = []
        for i, (s, k, f) in enumerate(zip(strides, kss, features)):
            lst.append(_conv1d(input_channels if i == 0 else features[i - 1], f,
                               kernel_size=k, stride=s, bn=bn))
        super().__init__(*lst)
        self.downsampling_factor = np.prod(strides)
        self.output_dim = features[-1]

    def encode(self, input):
        return self.forward(input).transpose(1, 2)


class CPCModel(nn.Module):
    def __init__(self, input_channels, strides=[5, 4, 2, 2, 2], kss=[10, 8, 4, 4, 4],
                 features=[512, 512, 512, 512],
                 bn_encoder=False, n_hidden=512, n_layers=2, mlp=False, lstm=True, bias_proj=False,
                 num_classes=None, concat_pooling=True, ps_head=0.5, lin_ftrs_head=[512], bn_head=True,
                 skip_encoder=False, bidirectional=False, fusion='concat',
                 new_gate_hidden=None):
        super().__init__()
        assert(skip_encoder is False or num_classes is not None)
        self.input_channels = input_channels
        self.skip_encoder = skip_encoder
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.mlp = mlp
        self.num_classes = num_classes
        self.concat_pooling = concat_pooling
        self.bidirectional = bidirectional
        self.fusion_mode = str(fusion).lower()
        self.fusion_pooled = False

        self.encoder = CPCEncoder(input_channels, strides=strides, kss=kss,
                                  features=features, bn=bn_encoder) if not skip_encoder else None
        self.encoder_output_dim = self.encoder.output_dim if not skip_encoder else None
        self.encoder_downsampling_factor = self.encoder.downsampling_factor if not skip_encoder else None
        rnn_in_dim = self.encoder_output_dim if not skip_encoder else input_channels

        if lstm:
            self.rnn = nn.LSTM(rnn_in_dim, n_hidden, num_layers=n_layers, batch_first=True)
        else:
            self.rnn = nn.GRU(rnn_in_dim, n_hidden, num_layers=n_layers, batch_first=True)

        if self.bidirectional:
            self.encoder_backward = CPCEncoder(input_channels, strides=strides, kss=kss,
                                               features=features, bn=bn_encoder) if not skip_encoder else None
            if lstm:
                self.rnn_backward = nn.LSTM(rnn_in_dim, n_hidden, num_layers=n_layers, batch_first=True)
            else:
                self.rnn_backward = nn.GRU(rnn_in_dim, n_hidden, num_layers=n_layers, batch_first=True)

            self.fusion_layer = BidirectionalFusion(
                in_dim=n_hidden,
                mode=self.fusion_mode,
                new_gate_hidden=new_gate_hidden,
            )
            self.rnn_output_dim = self.fusion_layer.out_dim
            self.fusion_pooled = self.fusion_layer.pooled
        else:
            self.rnn_output_dim = n_hidden

        if num_classes is None:
            if mlp:
                self.proj = nn.Sequential(
                    nn.Linear(n_hidden, n_hidden), nn.ReLU(inplace=True),
                    nn.Linear(n_hidden, self.encoder_output_dim, bias=bias_proj)
                )
                if self.bidirectional:
                    self.proj_backward = nn.Sequential(
                        nn.Linear(n_hidden, n_hidden), nn.ReLU(inplace=True),
                        nn.Linear(n_hidden, self.encoder_output_dim, bias=bias_proj)
                    )
            else:
                self.proj = nn.Linear(n_hidden, self.encoder_output_dim, bias=bias_proj)
                if self.bidirectional:
                    self.proj_backward = nn.Linear(n_hidden, self.encoder_output_dim, bias=bias_proj)
        else:
            layers_head = []
            if self.concat_pooling and not self.fusion_pooled:
                layers_head.append(AdaptiveConcatPoolRNN(bidirectional=False, use_last=False))
            if self.fusion_pooled:
                nf = self.rnn_output_dim
            elif self.concat_pooling:
                nf = 2 * self.rnn_output_dim
            else:
                nf = self.rnn_output_dim
            lin_ftrs_head = [nf, num_classes] if lin_ftrs_head is None else [nf] + lin_ftrs_head + [num_classes]
            ps_head = listify(ps_head)
            if len(ps_head) == 1:
                ps_head = [ps_head[0] / 2] * (len(lin_ftrs_head) - 2) + ps_head
            actns = [nn.ReLU(inplace=True)] * (len(lin_ftrs_head) - 2) + [None]
            for ni, no, p, actn in zip(lin_ftrs_head[:-1], lin_ftrs_head[1:], ps_head, actns):
                layers_head += bn_drop_lin(ni, no, bn_head, p, actn)
            self.head = nn.Sequential(*layers_head)

    # ---------------- forward ----------------
    def forward(self, input, labels=None):
        if self.encoder is not None:
            input_encoded = self.encoder.encode(input)
        else:
            input_encoded = input.transpose(1, 2)
        output_rnn, _ = self.rnn(input_encoded)
        need_backward = self.bidirectional
        if need_backward:
            input_rev_raw = torch.flip(input, dims=[-1])
            if self.encoder_backward is not None:
                input_encoded_b = self.encoder_backward.encode(input_rev_raw)
            else:
                input_encoded_b = input_rev_raw.transpose(1, 2)
            output_rnn_b, _ = self.rnn_backward(input_encoded_b)

        if self.num_classes is None:
            # CPC 预训练分支
            if self.bidirectional:
                return ((input_encoded, self.proj(output_rnn)),
                        (input_encoded_b, self.proj_backward(output_rnn_b)))
            return input_encoded, self.proj(output_rnn)
        if self.bidirectional:
            output_fused = self.fusion_layer(output_rnn,
                                             torch.flip(output_rnn_b, dims=[1]),
                                             target=input)
            if self.fusion_pooled:
                output = output_fused
            else:
                output = output_fused.transpose(1, 2)
        else:
            output = output_rnn.transpose(1, 2)

        if not self.concat_pooling and not self.fusion_pooled:
            output = output[:, :, -1]
        return self.head(output)

    def get_layer_groups(self):
        if self.bidirectional:
            return (self.encoder, self.encoder_backward, self.rnn, self.rnn_backward, self.head)
        return (self.encoder, self.rnn, self.head)

    def get_output_layer(self):
        return self.head[-1]

    def set_output_layer(self, x):
        self.head[-1] = x

    def _compute_single_branch_loss(self, input_encoded, output_proj, raw_data, steps_predicted=5,
                                    n_false_negatives=9, negatives_from_same_seq_only=False,
                                    eval_acc=False, chunk_size=128, m=0.2, n=1.0, use_weighting=True):
        bs, seq, feat_dim = input_encoded.size()
        T = seq - steps_predicted
        input_encoded_flat = input_encoded.reshape(-1, feat_dim)
        loss = torch.tensor(0., dtype=torch.float32, device=input_encoded.device)
        tp_cnt = torch.tensor(0, dtype=torch.int64, device=input_encoded.device)
        D = self.encoder_downsampling_factor
        patches = raw_data.unfold(2, D, D)
        if use_weighting:
            lead_ranges = raw_data.max(dim=-1)[0] - raw_data.min(dim=-1)[0] + 1e-8

        if use_weighting and negatives_from_same_seq_only:
            C_ch = raw_data.size(1)
            n_patch = patches.size(2)
            normed = patches / (lead_ranges.unsqueeze(-1).unsqueeze(-1) + 1e-8)
            flat_p = normed.permute(0, 2, 1, 3).reshape(bs, n_patch, C_ch * D)
            diffs_list = []
            for i in range(n_patch):
                d_i = (flat_p[:, i:i + 1, :] - flat_p).abs().max(dim=-1)[0]
                diffs_list.append(d_i)
            D_mat = torch.stack(diffs_list, dim=1)

        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            cur_chunk = end - start
            total_samples = bs * cur_chunk
            out_chunk = output_proj[:, start:end, :].reshape(-1, feat_dim)
            pos_chunk = input_encoded[:, start + steps_predicted:end + steps_predicted, :].reshape(-1, feat_dim)

            if negatives_from_same_seq_only:
                idxs = torch.randint(0, seq - 1, (total_samples * n_false_negatives,),
                                     device=input_encoded.device)
                idxs_seq = torch.remainder(idxs, seq - 1)
                i_repeated = torch.arange(start, end, device=input_encoded.device) \
                    .repeat(bs, 1).reshape(-1, 1).repeat(1, n_false_negatives).reshape(-1)
                idxs_seq2 = idxs_seq + (idxs_seq >= (i_repeated + steps_predicted)).long()
                batch_idx = torch.arange(bs, device=input_encoded.device) \
                    .repeat_interleave(cur_chunk).repeat_interleave(n_false_negatives)
            else:
                idxs = torch.randint(0, bs * (seq - 1), (total_samples * n_false_negatives,),
                                     device=input_encoded.device)
                idxs_seq = torch.remainder(idxs, seq - 1)
                i_repeated = torch.arange(start, end, device=input_encoded.device) \
                    .repeat(bs, 1).reshape(-1, 1).repeat(1, n_false_negatives).reshape(-1)
                idxs_seq2 = idxs_seq + (idxs_seq >= (i_repeated + steps_predicted)).long()
                batch_idx = idxs // (seq - 1)

            idxs2_flat = batch_idx * seq + idxs_seq2
            negatives_chunk = input_encoded_flat[idxs2_flat].view(total_samples, n_false_negatives, feat_dim)

            if use_weighting:
                if negatives_from_same_seq_only:
                    n_cand = seq - 1
                    batch_idx_anchor = torch.arange(bs, device=input_encoded.device).repeat_interleave(cur_chunk)
                    anchor_patch_idx = torch.arange(start + steps_predicted, end + steps_predicted,
                                                    device=input_encoded.device).repeat(bs)

                    i_all = torch.arange(start, end, device=input_encoded.device) \
                                .repeat(bs, 1).reshape(-1, 1).repeat(1, n_cand).reshape(-1)
                    cand_seq = torch.arange(n_cand, device=input_encoded.device) \
                                .unsqueeze(0).expand(total_samples, -1).reshape(-1)
                    idxs_seq2_all = cand_seq + (cand_seq >= (i_all + steps_predicted)).long()
                    cand_cols_all = idxs_seq2_all.view(total_samples, n_cand)

                    anchor_rows = D_mat[batch_idx_anchor, anchor_patch_idx]
                    max_diff_per_cand = anchor_rows.gather(1, cand_cols_all)

                    valid_mask = (max_diff_per_cand > m)
                    probs = valid_mask.float()
                    all_zero = (probs.sum(dim=1, keepdim=True).squeeze(-1) == 0)
                    probs[all_zero] = 1.0
                    probs = probs / probs.sum(dim=1, keepdim=True)

                    sampled_idx = torch.multinomial(probs, n_false_negatives, replacement=True)
                    cand_cols_sampled = cand_cols_all.gather(1, sampled_idx)
                    sampled_flat = batch_idx_anchor.unsqueeze(1) * seq + cand_cols_sampled
                    negatives_chunk = input_encoded_flat[sampled_flat]

                    pos_scores = (out_chunk * pos_chunk).sum(dim=1)
                    neg_scores = (out_chunk.unsqueeze(1) * negatives_chunk).sum(dim=-1)
                    logits = torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1)
                    targets = torch.zeros(total_samples, dtype=torch.long, device=input_encoded.device)
                    chunk_sum_loss = F.cross_entropy(logits, targets, reduction='sum')
                    loss += chunk_sum_loss / bs
                    if eval_acc:
                        tp_cnt += (logits.argmax(dim=1) == 0).sum().item()
                else:
                    pos_patch_idx = torch.arange(start + steps_predicted, end + steps_predicted,
                                                 device=input_encoded.device).repeat(bs)
                    pos_patch_idx_exp = pos_patch_idx.repeat_interleave(n_false_negatives)
                    pos_raw = patches[torch.arange(bs, device=input_encoded.device).repeat_interleave(cur_chunk),
                                      :, pos_patch_idx, :]
                    neg_raw = patches[batch_idx, :, idxs_seq2, :]
                    pos_raw_exp = pos_raw.repeat_interleave(n_false_negatives, dim=0)
                    abs_diff = torch.abs(pos_raw_exp - neg_raw)
                    ranges = lead_ranges[batch_idx]
                    diff_normalized = abs_diff / (ranges.unsqueeze(-1) + 1e-8)
                    N = total_samples * n_false_negatives
                    flat_abs = diff_normalized.view(N, -1)
                    max_diff = torch.max(flat_abs, dim=1)[0].view(total_samples, n_false_negatives)
                    mean_diff = torch.mean(flat_abs, dim=1).view(total_samples, n_false_negatives)
                    weights = torch.zeros_like(mean_diff)
                    cond2 = (max_diff > m) & (mean_diff <= n)
                    weights[cond2] = 1.0
                    cond3 = (max_diff > m) & (mean_diff > n)
                    weights[cond3] = 2.0
                    weights = weights.long()
                    neg_flat = negatives_chunk.reshape(-1, feat_dim)
                    w_flat = weights.reshape(-1)
                    neg_replicated = neg_flat.repeat_interleave(w_flat, dim=0)
                    w_sums = weights.sum(dim=1)
                    pos_scores = (out_chunk * pos_chunk).sum(dim=1)
                    neg_context = out_chunk.repeat_interleave(w_sums, dim=0)
                    neg_scores = (neg_context * neg_replicated).sum(dim=1)
                    max_w = w_sums.max().item()
                    offsets = torch.cat([torch.tensor([0], device=input_encoded.device),
                                         w_sums.cumsum(dim=0)[:-1]])
                    row_idx = torch.arange(total_samples, device=input_encoded.device).repeat_interleave(w_sums)
                    col_idx = torch.arange(neg_scores.size(0), device=input_encoded.device) - offsets[row_idx]
                    neg_matrix = torch.full((total_samples, max_w), -float('inf'),
                                            dtype=neg_scores.dtype, device=input_encoded.device)
                    neg_matrix[row_idx, col_idx] = neg_scores
                    logits = torch.cat([pos_scores.unsqueeze(1), neg_matrix], dim=1)
                    targets = torch.zeros(total_samples, dtype=torch.long, device=input_encoded.device)
                    chunk_sum_loss = F.cross_entropy(logits, targets, reduction='sum')
                    loss += chunk_sum_loss / bs
                    if eval_acc:
                        tp_cnt += (logits.argmax(dim=1) == 0).sum().item()
            else:
                pos_scores = (out_chunk * pos_chunk).sum(dim=1)
                neg_scores = (out_chunk.unsqueeze(1) * negatives_chunk).sum(dim=-1)
                logits = torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1)
                targets = torch.zeros(total_samples, dtype=torch.long, device=input_encoded.device)
                chunk_sum_loss = F.cross_entropy(logits, targets, reduction='sum')
                loss += chunk_sum_loss / bs
                if eval_acc:
                    tp_cnt += (logits.argmax(dim=1) == 0).sum().item()

        acc = tp_cnt.float() / bs / T if eval_acc else None
        return loss, acc

    def cpc_loss(self, input, target=None, steps_predicted=5, n_false_negatives=9,
                 negatives_from_same_seq_only=False, eval_acc=False, alpha=1, chunk_size=128,
                 raw_input=None, m=0.2, n=1.0, use_weighting=True):
        if raw_input is None:
            raw_input = input
        outputs = self.forward(input)
        if self.bidirectional:
            (input_encoded_f, output_f), (input_encoded_b, output_b) = outputs
            raw_input_b = torch.flip(raw_input, dims=[-1])
            loss_f, acc_f = self._compute_single_branch_loss(
                input_encoded_f, output_f, raw_input,
                steps_predicted=steps_predicted,
                n_false_negatives=n_false_negatives,
                negatives_from_same_seq_only=negatives_from_same_seq_only,
                eval_acc=eval_acc,
                chunk_size=chunk_size,
                m=m,
                n=n,
                use_weighting=use_weighting
            )
            loss_b, acc_b = self._compute_single_branch_loss(
                input_encoded_b, output_b, raw_input_b,
                steps_predicted=steps_predicted,
                n_false_negatives=n_false_negatives,
                negatives_from_same_seq_only=negatives_from_same_seq_only,
                eval_acc=eval_acc,
                chunk_size=chunk_size,
                m=m,
                n=n,
                use_weighting=use_weighting
            )
            total_loss = loss_f + loss_b
            if eval_acc:
                return total_loss, (acc_f + acc_b) / 2.0
            return total_loss
        else:
            input_encoded, output_f = outputs
            loss, acc = self._compute_single_branch_loss(
                input_encoded, output_f, raw_input,
                steps_predicted=steps_predicted,
                n_false_negatives=n_false_negatives,
                negatives_from_same_seq_only=negatives_from_same_seq_only,
                eval_acc=eval_acc,
                chunk_size=chunk_size,
                m=m,
                n=n,
                use_weighting=use_weighting
            )
            if eval_acc:
                return loss, acc
            return loss


class AdaptiveConcatPoolRNN(nn.Module):
    def __init__(self, bidirectional=False, use_last=False):
        super().__init__()
        self.bidirectional = bidirectional
        self.use_last = use_last

    def forward(self, x):
        t1 = nn.AdaptiveAvgPool1d(1)(x)
        t2 = nn.AdaptiveMaxPool1d(1)(x)
        if not self.use_last:
            return torch.cat([t1.squeeze(-1), t2.squeeze(-1)], 1)
        if not self.bidirectional:
            t3 = x[:, :, -1]
        else:
            channels = x.size()[1]
            t3 = torch.cat([x[:, :channels // 2, -1], x[:, channels // 2:, 0]], 1)
        return torch.cat([t1.squeeze(-1), t2.squeeze(-1), t3], 1)


class CPCClassifier(nn.Module):
    def __init__(self, cpcmodel, num_classes, concat_pooling=True, ps_head=0.5, lin_ftrs_head=None,
                 bn_head=True, fusion='concat', new_gate_hidden=None):
        super().__init__()
        self.cpcmodel = cpcmodel
        self.concat_pooling = concat_pooling
        self.fusion_mode = str(fusion).lower()
        self.fusion_pooled = False

        if self.cpcmodel.bidirectional:
            self.fusion_layer = BidirectionalFusion(
                in_dim=self.cpcmodel.n_hidden,
                mode=self.fusion_mode,
                new_gate_hidden=new_gate_hidden,
            )
            self.rnn_output_dim = self.fusion_layer.out_dim
            self.fusion_pooled = self.fusion_layer.pooled
        else:
            self.fusion_layer = None
            self.rnn_output_dim = self.cpcmodel.n_hidden

        layers_head = []
        if self.concat_pooling and not self.fusion_pooled:
            layers_head.append(AdaptiveConcatPoolRNN(bidirectional=False, use_last=False))
        if self.fusion_pooled:
            nf = self.rnn_output_dim
        elif self.concat_pooling:
            nf = 2 * self.rnn_output_dim
        else:
            nf = self.rnn_output_dim
        lin_ftrs_head = [nf, num_classes] if lin_ftrs_head is None else [nf] + lin_ftrs_head + [num_classes]
        ps_head = listify(ps_head)
        if len(ps_head) == 1:
            ps_head = [ps_head[0] / 2] * (len(lin_ftrs_head) - 2) + ps_head
        actns = [nn.ReLU(inplace=True)] * (len(lin_ftrs_head) - 2) + [None]
        for ni, no, p, actn in zip(lin_ftrs_head[:-1], lin_ftrs_head[1:], ps_head, actns):
            layers_head += bn_drop_lin(ni, no, bn_head, p, actn)
        self.head = nn.Sequential(*layers_head)

    def forward(self, input, labels=None):
        if self.cpcmodel.encoder is not None:
            input_encoded = self.cpcmodel.encoder.encode(input)
        else:
            input_encoded = input.transpose(1, 2)
        output_rnn, _ = self.cpcmodel.rnn(input_encoded)
        need_backward = self.cpcmodel.bidirectional
        if need_backward:
            input_rev_raw = torch.flip(input, dims=[-1])
            if self.cpcmodel.encoder_backward is not None:
                input_encoded_b = self.cpcmodel.encoder_backward.encode(input_rev_raw)
            else:
                input_encoded_b = input_rev_raw.transpose(1, 2)
            output_rnn_b, _ = self.cpcmodel.rnn_backward(input_encoded_b)

        if self.cpcmodel.bidirectional:
            output_fused = self.fusion_layer(output_rnn,
                                             torch.flip(output_rnn_b, dims=[1]),
                                             target=input)
            if self.fusion_pooled:
                output = output_fused
            else:
                output = output_fused.transpose(1, 2)
        else:
            output = output_rnn.transpose(1, 2)

        if not self.concat_pooling and not self.fusion_pooled:
            output = output[:, :, -1]
        return self.head(output)

    def get_layer_groups(self):
        if self.cpcmodel.bidirectional:
            return (self.cpcmodel.encoder, self.cpcmodel.encoder_backward,
                    self.cpcmodel.rnn, self.cpcmodel.rnn_backward, self.head)
        return (self.cpcmodel.encoder, self.cpcmodel.rnn, self.head)

    def get_output_layer(self):
        return self.head[-1]

    def set_output_layer(self, x):
        self.head[-1] = x