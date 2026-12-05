import torch
import numpy as np
from .radon.radon import Radon, IRadon
import matplotlib.pyplot as plt


class CT():
    def __init__(self, img_width, radon_view, uniform=True, circle=False, device='cuda:0'):
        if uniform:
            theta = np.linspace(0, 180, radon_view, endpoint=False)
        else:
            theta = torch.arange(radon_view)
        self.radon = Radon(img_width, theta, circle).to(device)
        self.iradon = IRadon(img_width, theta, circle).to(device)
        self.radont = IRadon(img_width, theta, circle, use_filter=None).to(device)

    def A(self, x):
        return self.radon(x)

    def A_dagger(self, y):
        return self.iradon(y)

    def AT(self, y):
        return self.radont(y)


class CT_LA():
    """
    Limited Angle tomography
    """
    def __init__(self, img_width, radon_view, uniform=True, circle=False, device='cuda:0'):
        if uniform:
            theta = np.linspace(0, 180, radon_view, endpoint=False)
        else:
            theta = torch.arange(radon_view)
        self.radon = Radon(img_width, theta, circle).to(device)
        self.iradon = IRadon(img_width, theta, circle).to(device)
        self.radont = IRadon(img_width, theta, circle, use_filter=None).to(device)

    def A(self, x):
        return self.radon(x)

    def A_dagger(self, y):
        return self.iradon(y)

    def AT(self, y):
        return self.radont(y)


if __name__ == '__main__':
    img = np.load("D:/DEcomp_MoD/data/mono/test/L067_202_full.npy")
    device = 'cuda:0'
    plt.figure()
    plt.imshow(img, cmap='gray')
    img = img[None, None, ...]
    img = torch.from_numpy(img).float().to(device)
    img_width = 512
    CT = CT(img_width=512, radon_view=400, device="cuda:0")

    # img = torch.randn([1, 1, 2, 2]).to(device)
    sinogram = CT.A(img)
    b_img = CT.A_dagger(sinogram)
    sinogram_np = sinogram[0].detach().cpu().numpy().squeeze()
    b_img_np = b_img[0].detach().cpu().numpy().squeeze()
    plt.figure(), plt.imshow(sinogram_np, cmap='gray')
    plt.figure(), plt.imshow(b_img_np, cmap='gray')
    plt.show()
