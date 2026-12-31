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
import torch
from torch.optim import Optimizer


class LARSWrapper(object):
    def __init__(self, optimizer, eta=0.02, clip=True, eps=1e-8):
        self.optim = optimizer
        self.eta = eta
        self.eps = eps
        self.clip = clip
        self.state_dict = self.optim.state_dict
        self.load_state_dict = self.optim.load_state_dict
        self.zero_grad = self.optim.zero_grad
        self.add_param_group = self.optim.add_param_group
        self.__setstate__ = self.optim.__setstate__
        self.__getstate__ = self.optim.__getstate__
        self.__repr__ = self.optim.__repr__

    @property
    def defaults(self):
        return self.optim.defaults

    @defaults.setter
    def defaults(self, defaults):
        self.optim.defaults = defaults

    @property
    def __class__(self):
        return Optimizer

    @property
    def state(self):
        return self.optim.state

    @property
    def param_groups(self):
        return self.optim.param_groups

    @param_groups.setter
    def param_groups(self, value):
        self.optim.param_groups = value

    @torch.no_grad()
    def step(self, closure=None):
        weight_decays = []
        for group in self.optim.param_groups:
            weight_decay = group.get('weight_decay', 0)
            weight_decays.append(weight_decay)
            group['weight_decay'] = 0
            for p in group['params']:
                if p.grad is not None:
                    self.update_p(p, group, weight_decay)
        self.optim.step(closure=closure)
        for group_idx, group in enumerate(self.optim.param_groups):
            group['weight_decay'] = weight_decays[group_idx]

    def update_p(self, p, group, weight_decay):
        p_norm = torch.norm(p.data)
        g_norm = torch.norm(p.grad.data)
        if p_norm != 0 and g_norm != 0:
            new_lr = (self.eta * p_norm) / (g_norm + p_norm * weight_decay + self.eps)
            if self.clip:
                new_lr = min(new_lr / group['lr'], 1)
            p.grad.data += weight_decay * p.data
            p.grad.data *= new_lr