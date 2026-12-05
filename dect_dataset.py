# -----------------------------------------------------------------------------
# DEcomp-MoD: Direct Dual-Energy CT Material Decomposition
#             using a Model-based Denoising Diffusion Model
#
# Copyright (c) 2025-2026 Hang Xu, Alexandre Bousse and Alessandro Perelli
# See the COPYRIGHT file in the repository root.
#
# Paper: https://doi.org/10.1109/TRPMS.2026.3739156
# -----------------------------------------------------------------------------
import torch
from torch.utils.data.dataset import Dataset
import numpy as np
import os
import glob
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from physics.tomo import Operator


class DECT(Dataset):
    """DECT dataset."""

    def __init__(self, root_dir, material='water', thick='1mm', mode='train'):

        self.low = sorted(glob.glob(os.path.join(root_dir, 'CT_energysino_{}_tomo'.format(thick), mode, 'low', '*.npy')))
        self.high = sorted(glob.glob(os.path.join(root_dir, 'CT_energysino_{}_tomo'.format(thick), mode, 'high', '*.npy')))
        self.label = sorted(glob.glob(os.path.join('ddpm_AAPMCT/datasets', material+'_'+thick, mode, '*.npy')))
        self.mode = mode

    def __len__(self):

        return len(self.low)

    def __getitem__(self, index):

        # get low- and high- energy sinogram
        y0 = np.load(self.low[index])
        # y0 = np.transpose(y0)
        y1 = np.load(self.high[index])
        # y1 = np.transpose(y1)

        # get target image
        tgt = np.load(self.label[index])
        # w, h = tgt.shape[0], tgt.shape[1]
        # tgt = tgt[0:w - 1:2, 0:h - 1:2]
        # if self.mode == 'test':
        #     tgt = (tgt - tgt.min()) / (tgt.max() - tgt.min())   # [0, 1]
        # min, max = -1024, 3072
        # tgt = (tgt - min) / (max - min)

        if y0.ndim == 2:
            y0 = y0[None, ...]
        y0 = torch.from_numpy(y0).to(torch.float32)

        if y1.ndim == 2:
            y1 = y1[None, ...]
        y1 = torch.from_numpy(y1).to(torch.float32)

        if tgt.ndim == 2:
            tgt = tgt[None, ...]
        tgt = torch.from_numpy(tgt).to(torch.float32)

        return y0, y1, tgt


class DECT_test(Dataset):
    """DECT dataset."""

    def __init__(self, root_dir, material='water', thick='1mm', mode='test'):

        self.low = sorted(glob.glob(os.path.join(root_dir, 'CT_energysino_{}_tomo'.format(thick), mode, 'low', '*.npy')))
        self.high = sorted(glob.glob(os.path.join(root_dir, 'CT_energysino_{}_tomo'.format(thick), mode, 'high', '*.npy')))
        self.label = sorted(glob.glob(os.path.join('ddpm_AAPMCT/datasets', material+'_'+thick+'_rec_tomo', mode, '*.npy')))
        self.mode = mode

    def __len__(self):

        return len(self.low)

    def __getitem__(self, index):

        # get low- and high- energy sinogram
        y0 = np.load(self.low[index])
        y1 = np.load(self.high[index])

        # get target image
        tgt = np.load(self.label[index])

        if y0.ndim == 2:
            y0 = y0[None, ...]
        y0 = torch.from_numpy(y0).to(torch.float32)

        if y1.ndim == 2:
            y1 = y1[None, ...]
        y1 = torch.from_numpy(y1).to(torch.float32)

        if tgt.ndim == 2:
            tgt = tgt[None, ...]
        tgt = torch.from_numpy(tgt).to(torch.float32)

        return y0, y1, tgt

if __name__ == '__main__':
    datasets = DECT_test(root_dir='data', material='water', thick='1mm', mode='test')
    print(len(datasets))
    dl = DataLoader(datasets, batch_size=1, shuffle=False)
    physics = Operator(img_size=256, angles=180, num_det=384)
    for i, (y0, y1, tgt) in enumerate(dl):
        plt.figure(), plt.imshow(y0.detach().cpu().numpy().squeeze(), cmap='gray')
        plt.figure(), plt.imshow(y1.detach().cpu().numpy().squeeze(), cmap='gray')

        # y0 = torch.transpose(y0, 2, 3)
        # y1 = torch.transpose(y1, 2, 3)
        x0 = physics.filtered_bp(y0)
        x1 = physics.filtered_bp(y1)
        tgt_y = physics.radon(tgt)
        plt.figure(), plt.imshow(x0.detach().cpu().numpy().squeeze(), cmap='gray')
        plt.figure(), plt.imshow(x1.detach().cpu().numpy().squeeze(), cmap='gray')
        plt.figure(), plt.imshow(tgt.detach().cpu().numpy().squeeze(), cmap='gray')
        plt.figure(), plt.imshow(tgt_y.detach().cpu().numpy().squeeze(), cmap='gray')
        plt.show()
        print(i)
