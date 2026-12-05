import numpy as np
import odl
import matplotlib.pyplot as plt
import torch
from torch import nn


class Operator(nn.Module):
    def __init__(self, img_size, angles, num_det, I0=1e6):
        super(Operator, self).__init__()
        # self.reco_space = odl.uniform_discr(min_pt=[-20, -20], max_pt=[20, 20],
        #                                     shape=[img_size, img_size], dtype='float32')

        # Comment AP: make the image space unitary (no physical dimensions)?
        self.reco_space = odl.uniform_discr(min_pt=[-1, -1], max_pt=[1, 1],
                                            shape=[img_size, img_size], dtype='float32')
        #
        angle_partition = odl.uniform_partition(0, 2*np.pi, angles)
        # detector_partition = odl.uniform_partition(-60, 60, num_det)
        
        # Comment AP: same as before make the detector space unitary (no physical dimensions)?
        detector_partition = odl.uniform_partition(-1.5, 1.5, num_det)
        
        # self.geometry = odl.tomo.FanBeamGeometry(angle_partition, detector_partition, src_radius=40, det_radius=40)

        # Comment AP: same as before make the radius unitary (no physical dimensions)? (src_radius=1, det_radius=5)
        self.geometry = odl.tomo.FanBeamGeometry(angle_partition, detector_partition, src_radius=1, det_radius=5)
        self.img_size = img_size
        self.angles = angles
        self.num_det = num_det
        self.I0 = I0

    def radon(self, input):
        ray_trafo = odl.tomo.RayTransform(self.reco_space, self.geometry, impl='astra_cuda')
        out_shape = self.angles, self.num_det  # shape of sinogram
        # put value in the pointer
        input_arr = input.cpu().detach().numpy()
        extra_shape = input_arr.shape[:-2]  # 2-D data
        if extra_shape:
            # Multiple inputs: flatten extra axes
            input_arr_flat_extra = input_arr.reshape((-1,) + input_arr.shape[-2:])
            results = []
            for inp in input_arr_flat_extra:
                sino = ray_trafo(inp)
                results.append(sino)
            # restore the correct shape
            result_arr = np.stack(results).astype(np.float32)
            result_arr = result_arr.reshape(extra_shape + out_shape)
        else:
            sino = ray_trafo(input_arr)
            result_arr = sino
        # convert back to tensor
        result_arr = np.array(result_arr)
        tensor = torch.from_numpy(result_arr).cuda()

        return tensor

    def fbp(self, input):
        out_shape = self.img_size, self.img_size
        ray_trafo = odl.tomo.RayTransform(self.reco_space, self.geometry)
        fourier = odl.trafos.FourierTransform(ray_trafo.range, axes=[1])
        ramp_function = fourier.range.element(lambda x: np.abs(x[1]) / (2 * np.pi))
        ramp_filter = fourier.inverse * ramp_function * fourier
        fbp = ray_trafo.adjoint * ramp_filter

        input_arr = input.detach().cpu().numpy()
        extra_shape = input_arr.shape[:-2]  # 2-D data
        if extra_shape:
            # Multiple inputs: flatten extra axes
            input_arr_flat_extra = input_arr.reshape((-1,) + input_arr.shape[-2:])
            results = []
            for inp in input_arr_flat_extra:
                rec = fbp(inp)
                results.append(rec)
            # restore the correct shape
            result_arr = np.stack(results).astype(np.float32)
            result_arr = result_arr.reshape(extra_shape + out_shape)
        else:
            rec = fbp(input_arr)
            result_arr = rec
        # convert back to tensor
        result_arr = np.array(result_arr)
        tensor = torch.from_numpy(result_arr).cuda()

        return tensor


    def A(self, x):
        # m = self.I0 * torch.exp(-self.fp(x))
        # if add_noise:
        #     m = self.noise(m)

        sinogramRaw = self.radon(x)
        max_sinogramRaw = sinogramRaw.max()
        sinogramRawScaled = sinogramRaw / max_sinogramRaw
        # to detector count
        sinogramCT = self.I0 * torch.exp(-sinogramRawScaled)
        # add poison noise
        sinogramCT_C = torch.zeros_like(sinogramCT)
        for i in range(sinogramCT_C.shape[0]):
            for j in range(sinogramCT_C.shape[1]):
                sinogramCT_C[i, j] = torch.poisson(sinogramCT[i, j])
        # to density
        sinogramCT_D = sinogramCT_C / self.I0
        sinogram_out = -max_sinogramRaw * torch.log(sinogramCT_D)

        return sinogram_out


if __name__ == '__main__':
    img = np.load('../ddpm_AAPMCT/datasets/mono_1mm/test/L506_110_full.npy')
    img = torch.from_numpy(img)
    physics = Operator(img_size=512, angles=512, num_det=768, I0=1e6)
    # img = img * (physics.MAX - physics.MIN) + physics.MIN
    sino = physics.A(img)
    rec = physics.fbp(sino)

    print(img.shape, sino.shape, rec.shape)
    print(img.min(), img.max())
    print(rec.min(), rec.max())

    plt.figure(1)
    plt.imshow(img.numpy().squeeze(), cmap='gray')
    plt.figure(2)
    plt.imshow(sino.cpu().numpy().squeeze(), cmap='gray')
    plt.figure(3)
    plt.imshow(rec.cpu().numpy().squeeze(), cmap='gray')
    plt.show()
