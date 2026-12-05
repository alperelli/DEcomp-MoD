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
import logging
# from operatorct import OperatorModule, OperatorModuleT
from models.unet import UNet
import yaml
# import skimage.metrics as skm
# from utils.metrics import cal_psnr_ssim
import timeit
from MD import rescale, dict2namespace, decomp_mod, diffpir, MD
from physics.tomo import Operator
from dect_dataset import DECT, DECT_test
from models.cnn import CNN
from utils.metrics import cal_psnr_ssim
from tqdm import tqdm


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # configs
    with open(os.path.join("configs", 'aapmct_256.yml'), "r") as f:
        config = yaml.safe_load(f)
    config = dict2namespace(config)

    # path
    material = 'bone'
    root_dir = 'data'
    save_dir = 'ddpm_AAPMCT'
    model_name = '{}_1mm_tomo_generalization'.format(material)
    save_path = os.path.join(save_dir, "results", model_name, '180 angles')
    os.makedirs(save_path, exist_ok=True)

    # CT operator
    n = config.data.image_size
    num_det = int(1.5*n)
    angles = config.data.sampling_angles
    physics = Operator(img_size=n, angles=angles, num_det=num_det)
    photon_counts = 2e6

    # load data
    datasets = DECT_test(root_dir=root_dir, material=material, thick='1mm', mode='test')
    dl = DataLoader(datasets, batch_size=1, shuffle=False)

    # load model
    lambda_ = 0.001
    zeta = 1.0
    md_model = MD()
    states = torch.load(os.path.join('ddpm_AAPMCT/logs/{}_1mm_180_unet_tomo'.format(material), "ckpt_200.pth"),
                        map_location=device)
    # for key in list(states[0].keys()):
    #     states[0][key.replace('cnn.', '')] = states[0].pop(key)

    md_model.to(device)
    md_model.load_state_dict(states[0], strict=True)
    md_model.eval()

    for k, v in md_model.named_parameters():
        v.requires_grad = False

    PSNR_m, PSNR_fbp, SSIM_m, SSIM_fbp = [], [], [], []
    for i, (y1, y2, tgt) in tqdm(enumerate(dl)):
        # if i == 380:
        #     y1 = y1.to(device)
        #     y2 = y2.to(device)
        #     tgt = tgt.to(device)
        #
        #     tic = timeit.default_timer()
        #
        #     sino = md_model(y1, y2)
        #
        #     # np.save(os.path.join(save_path, 'sino.npy'), sino.detach().cpu().numpy().squeeze())
        #
        #     m, fbp = diffpir(sino, config=config, physics=physics, CG=True, lambda_=lambda_, zeta=zeta,
        #                      material=material)
        #
        #     toc = timeit.default_timer()
        #     Run_time = toc - tic
        #
        #     # plt.figure(), plt.imshow(y1.detach().cpu().numpy().squeeze(), cmap='gray')
        #     # plt.figure(), plt.imshow(y2.detach().cpu().numpy().squeeze(), cmap='gray')
        #
        #     m = m.detach().cpu().numpy().squeeze()
        #     fbp = fbp.detach().cpu().numpy().squeeze()
        #     gt = tgt.detach().cpu().numpy().squeeze()
        #
        #     # np.save(os.path.join(save_path, '{}.npy'.format(material)), fbp)
        #
        #     break

        if i >= 330 and i <= 380:

            y1 = y1.to(device)
            y2 = y2.to(device)
            tgt = tgt.to(device)

            tic = timeit.default_timer()

            sino = md_model(y1, y2)

            # np.save(os.path.join(save_path, 'sino.npy'), sino.detach().cpu().numpy().squeeze())

            m, fbp = diffpir(sino, config=config, physics=physics, CG=True, lambda_=lambda_, zeta=zeta, material=material)

            toc = timeit.default_timer()
            Run_time = toc - tic

            m = m.detach().cpu().numpy().squeeze()
            fbp = fbp.detach().cpu().numpy().squeeze()
            gt = tgt.detach().cpu().numpy().squeeze()

            m = rescale(m)
            fbp = rescale(fbp)
            psnr_m, ssim_m = cal_psnr_ssim(m, gt)
            psnr_fbp, ssim_fbp = cal_psnr_ssim(fbp, gt)

            PSNR_m.append(psnr_m)
            PSNR_fbp.append(psnr_fbp)
            SSIM_m.append(ssim_m)
            SSIM_fbp.append(ssim_fbp)
    #
    #
    #
    # print("time: {}".format(Run_time))
    plt.figure(1), plt.imshow(m, cmap='gray')
    plt.figure(2), plt.imshow(fbp, cmap='gray')
    plt.figure(3), plt.imshow(gt, cmap='gray')
    plt.show()
    # #
    mean_psnr_m, std_psnr_m = np.mean(PSNR_m), np.std(PSNR_m)
    mean_psnr_fbp, std_psnr_fbp = np.mean(PSNR_fbp), np.std(PSNR_fbp)
    mean_ssim_m, std_ssim_m = np.mean(SSIM_m), np.std(SSIM_m)
    mean_ssim_fbp, std_ssim_fbp = np.mean(SSIM_fbp), np.std(SSIM_fbp)

    print(f"PSNR_DEcomp,  mean: {mean_psnr_m:5.2f}, std: {std_psnr_m:5.2f}")
    print(f"SSIM_DEcomp,  mean: {mean_ssim_m:5.2f}, std: {std_ssim_m:5.2f}")
    print(f"PSNR_fbp,  mean: {mean_psnr_fbp:5.2f}, std: {std_psnr_fbp:5.2f}")
    print(f"SSIM_fbp,  mean: {mean_ssim_fbp:5.2f}, std: {std_ssim_fbp:5.2f}")


    # m = rescale(m)
    # fbp = rescale(fbp)
    # psnr_m, ssim_m = cal_psnr_ssim(m, gt)
    # psnr_fbp, ssim_fbp = cal_psnr_ssim(fbp, gt)

    # print(f"PSNR_diff:  {psnr_m:5.2f}")
    # print(f"SSIM_diff:  {ssim_m:5.2f}")
    # print(f"PSNR_fbp:  {psnr_fbp:5.2f}")
    # print(f"SSIM_fbp:  {ssim_fbp:5.2f}")
    # print("completed in {} seconds".format(Run_time))

    # plt.imsave(os.path.join(save_path, 'gt.png'), gt, cmap='gray')
    # plt.imsave(os.path.join(save_path, 'DEcomp-MoD_{}.png'.format(photon_counts)), m, cmap='gray')
    # plt.imsave(os.path.join(save_path, 'fbp_{}.png'.format(photon_counts)), fbp, cmap='gray')


if __name__ == '__main__':
    main()
