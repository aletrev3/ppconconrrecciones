import jax.numpy as jnp
import numpy as np
from tofourier_3d import TransformToFourier

class FourierFilterBank:
        def __init__(self, filter_shape, band, w1, w2, raised_w):
            self.filter_shape = filter_shape
            self.band = band
            self.w1 = w1
            self.w2 = w2
            self.raised_w = raised_w

        @staticmethod
        def FourierFilters(filter_shape, band, w1, w2, raised_w):
            return FourierFilterBank(filter_shape, band, w1, w2, raised_w)

        def raised_cosine_trans(self, w_dist):
            return 0.5 * (1.0 + jnp.cos(jnp.pi / self.raised_w * w_dist)) 
 

        def evaluate_mask(self, mesh_shape):
            if self.band == "LOWPASS":
                out_ramp = self.raised_cosine_trans(mesh_shape - self.w1)
                return jnp.where(
                    mesh_shape <= self.w1,
                    1.0,
                    jnp.where(
                        mesh_shape < self.w1 + self.raised_w,
                        out_ramp,
                        0.0,
                    ),
                )

            if self.band == "BANDPASS":
                in_ramp = self.raised_cosine_trans(self.w1 - mesh_shape)
                out_ramp = self.raised_cosine_trans(mesh_shape - self.w2)

                return jnp.where(
                    (mesh_shape >= self.w1) & (mesh_shape <= self.w2),
                    1.0,
                    jnp.where(
                        (mesh_shape > self.w1 - self.raised_w)
                        & (mesh_shape < self.w1),
                        in_ramp,
                        jnp.where(
                            (mesh_shape > self.w2)
                            & (mesh_shape < self.w2 + self.raised_w),
                            out_ramp,
                            0.0,
                        ),
                    ),
                )

        def filter_masks ( mesh_shape, Nh , DR , delR ):
            Filter_masks = []
    
            for k in range (1, Nh +1 ):
                raised_w = delR
    
                if k == 1:
                    band = "LOWPASS"
                    w1 = DR
                    w2 = None
                else:
                    band = "BANDPASS"
                    w1 = (k-1) * DR
                    w2 = k * DR
                #CALLING RAISED COSINE raised cosine from filterbank.py
                filter = FourierFilterBank.FourierFilters(filter_shape = "RAISED_COSINE", band = band, w1 = w1, w2 = w2, raised_w = raised_w)
                #APPLYING FILTER TO MESH evaluate_mask from filterbank.py
                mask_k = filter.evaluate_mask(mesh_shape)
                Filter_masks.append(mask_k)
            return Filter_masks


        def BandpassCorrelation(convolveRes, mesh_shape, particle_size):
            filter = FourierFilterBank.FourierFilters(
                filter_shape="RAISED_COSINE", band="BANDPASS",
                w1=1.0 / particle_size, w2=3.0 / particle_size, raised_w=0.02)
            f_mask = jnp.asarray(filter.evaluate_mask(mesh_shape)) 
            fourier = jnp.fft.rfftn(convolveRes)
            return jnp.fft.irfftn(fourier * f_mask, s=convolveRes.shape).astype(jnp.float32) 


        def get_filtered_im (image_data, Nh, DR, delR):
            transforms = TransformToFourier()
            mesh_shape = transforms.RadMeshgridCreation(image_data) 
            filter_masks = FourierFilterBank.filter_masks(mesh_shape = mesh_shape, Nh = Nh , DR = DR, delR = delR) 
                    
            fourier_image = transforms.ImageToFourier(image_data)
            filtered_images = []
            for mask in filter_masks:
                    filtered_fourier = fourier_image * mask 
                    filtered_image = transforms.InverseFourier(
                    fourier_image=filtered_fourier, image_shape=image_data.shape
                    )
                    filtered_images.append(filtered_image)
            
                    del filtered_fourier 
            return filtered_images 


        def subband_filter(image_data, Nh, DR, delR):
            transforms = TransformToFourier()

            mesh_shape = transforms.RadMeshgridCreation(image_data)
            filtered_images = FourierFilterBank.get_filtered_im(image_data=image_data, Nh = Nh, DR = DR, delR=delR)

            return mesh_shape, filtered_images