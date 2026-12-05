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
from MD import rescale
from dect_dataset import DECT
from MD import MD
import logging
import torch.utils.tensorboard as tb
from models.unet import UNet
from physics.tomo import Operator
import argparse
from utils.utils_lr import adjust_learning_rate


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # path
    material = args.material
    root_dir = args.root_dir
    save_dir = args.save_dir
    thick = args.thick
    model_name = '{}_{}_180_unet_tomo'.format(material, thick)
    log_path = os.path.join(save_dir, "logs", model_name)
    os.makedirs(log_path, exist_ok=True)
    img_save_path = os.path.join(log_path, "inter_img")
    os.makedirs(img_save_path, exist_ok=True)
    tb_path = os.path.join(save_dir, "tensorboard", model_name)
    os.makedirs(tb_path, exist_ok=True)

    # log
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    file_handler = logging.FileHandler(os.path.join(log_path, 'train_log.txt'))
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    logging.basicConfig(format=log_format, level=logging.DEBUG, handlers=[file_handler, stream_handler])

    # CT operator
    n = 256
    angles = 180
    physics = Operator(img_size=n, angles=angles, num_det=384)

    # load data
    datasets = DECT(root_dir=root_dir, material=material, thick=thick, mode='train')
    dl = DataLoader(datasets, batch_size=16, shuffle=True)

    # training config
    resume_training = args.resume_training
    n_epochs = 500
    snapshot_freq = 50
    md_model = MD()
    md_model.to(device)
    lr = 1e-4
    optimizer = torch.optim.Adam(md_model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss().to(device)
    tb_logger = tb.SummaryWriter(log_dir=tb_path)

    start_epoch, step = 0, 0
    if resume_training:
        states = torch.load(os.path.join(log_path, "ckpt.pth"))
        md_model.load_state_dict(states[0])
        optimizer.load_state_dict(states[1])
        start_epoch = states[2]
        step = states[3]

    for epoch in range(start_epoch, n_epochs):
        for i, (y1, y2, tgt) in enumerate(dl):
            md_model.train()
            step += 1

            y1 = y1.to(device)
            y2 = y2.to(device)
            tgt = tgt.to(device)
            tgt = physics.radon(tgt)

            out = md_model(y1, y2)
            # m = physics.A_dagger(out)

            if epoch % 5 == 0 and i == 0:
                m = physics.filtered_bp(out[0])
                plt.imsave(os.path.join(img_save_path, "sample_epoch_{}.png".format(epoch)),
                           m.detach().cpu().numpy().squeeze(), cmap='gray')

                # plt.figure(), plt.imshow(y1[0].detach().cpu().numpy().squeeze(), cmap='gray')
                # plt.figure(), plt.imshow(y2[0].detach().cpu().numpy().squeeze(), cmap='gray')
                # plt.figure(), plt.imshow(out[0].detach().cpu().numpy().squeeze(), cmap='gray')
                # plt.figure(), plt.imshow(m.detach().cpu().numpy().squeeze(), cmap='gray')
                # plt.figure(), plt.imshow(tgt[0].detach().cpu().numpy().squeeze(), cmap='gray')
                # plt.show()

            loss = criterion(out, tgt)

            lr = adjust_learning_rate(optimizer, step, lr)

            tb_logger.add_scalar("loss", loss, global_step=step)

            logging.info(
                f"epoch: {epoch + 1}, step: {step}, loss: {loss.item()}, lr: {lr}"
            )

            optimizer.zero_grad()

            # loss.requires_grad = True
            loss.backward()
            optimizer.step()

            if epoch % snapshot_freq == 0 or epoch == n_epochs-1:
                states = [
                    md_model.state_dict(),
                    optimizer.state_dict(),
                    epoch,
                    step,
                ]
                torch.save(
                    states,
                    os.path.join(log_path, "ckpt_{}.pth".format(epoch)),
                )
                torch.save(states, os.path.join(log_path, "ckpt.pth"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--material', type=str, default='bone')
    parser.add_argument('--root_dir', type=str, default='./data/')
    parser.add_argument('--save_dir', type=str, default='./ddpm_AAPMCT')
    parser.add_argument('--thick', type=str, default='1mm')
    parser.add_argument('--resume_training', action='store_true')

    args = parser.parse_args()
    main(args)
