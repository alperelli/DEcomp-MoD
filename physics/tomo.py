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
import tomosipo as ts
from physics.tomo_fbp import fbp
import matplotlib.pyplot as plt
import numpy as np
from torch import nn


class Operator(nn.Module):
    def __init__(self, img_size, angles, num_det):
        super(Operator, self).__init__()
        self.vg = ts.volume(shape=(1, img_size, img_size), size=(1, 0.5, 0.5))
        self.pg = ts.cone(angles=angles, shape=(1, num_det), size=(1.5, 1.5), src_orig_dist=1000, src_det_dist=1500)
        self.A = ts.operator(self.vg, self.pg)
        self.img_size = img_size
        self.angles = angles
        self.num_det = num_det


    def radon(self, x):
        out_shape = 1, self.angles, self.num_det
        extra_shape = x.shape[:-3]
        if extra_shape:
            # Multiple inputs: flatten extra axes
            input_arr_flat_extra = x.reshape((-1,) + x.shape[-3:])
            results = []
            for inp in input_arr_flat_extra:
                y = self.A(inp)
                results.append(y)
            # restore the correct shape
            result_arr = torch.stack(results)
            y = result_arr.reshape(extra_shape + out_shape)
        else:
            y = self.A(x)

        return y

    def filtered_bp(self, y):
        out_shape = 1, self.img_size, self.img_size
        extra_shape = y.shape[:-3]
        if extra_shape:
            # Multiple inputs: flatten extra axes
            input_arr_flat_extra = y.reshape((-1,) + y.shape[-3:])
            results = []
            for inp in input_arr_flat_extra:
                rec = fbp(self.A, inp)
                results.append(rec)
            # restore the correct shape
            result_arr = torch.stack(results)
            rec = result_arr.reshape(extra_shape + out_shape)
        else:
            rec = fbp(self.A, y)

        return rec


if __name__ == '__main__':
    img = np.load('../ddpm_AAPMCT/datasets/mono_1mm/test/L506_110_full.npy')
    img = img[None, None, ...]
    img = torch.from_numpy(img)
    img = img.float().cuda()
    physics = Operator(img_size=512, angles=180, num_det=768)
    # img = img * (physics.MAX - physics.MIN) + physics.MIN
    sino = physics.radon(img)
    rec = physics.filtered_bp(sino)

    print(img.shape, sino.shape, rec.shape)
    print(img.min(), img.max())
    print(rec.min(), rec.max())

    plt.figure(1)
    plt.imshow(img.detach().cpu().numpy().squeeze(), cmap='gray')
    plt.figure(2)
    plt.imshow(sino.detach().cpu().numpy().squeeze(), cmap='gray')
    plt.figure(3)
    plt.imshow(rec.detach().cpu().numpy().squeeze(), cmap='gray')
    plt.show()
