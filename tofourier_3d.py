import numpy as np
import jax.numpy as jnp

class TransformToFourier:

    def patchesToFourier(patches, transforms):

        fourier_patches = [
            [transforms.ImageToFourier(patch) for patch in patches_at_coordinate]
            for patches_at_coordinate in patches
        ]
        return fourier_patches

    def RadMeshgridCreation(self, image_data): 
        nx, ny, nz= image_data.shape

        ry = jnp.fft.fftfreq(ny)
        rx = jnp.fft.fftfreq(nx)
        rz = jnp.fft.rfftfreq(nz)

        radx, rady, radz = jnp.meshgrid(rx, ry, rz, indexing="ij")
        mesh_shape = jnp.sqrt(rady**2 + radx**2 + radz**2)

        return mesh_shape

    """
    FREQUENCY BINS MESH IN RADIAL DISTANCE
    """

    def ImageToFourier(self, image_data):
        return jnp.fft.rfftn(image_data) 

    """
    TRANSFORM TO FOURIER
    """

    def InverseFourier(self, fourier_image, image_shape):
        spatial_image = jnp.fft.irfftn(fourier_image, s=image_shape)
        return spatial_image.astype(jnp.float32)
    

    def subband_filter(image_data, Nh, DR, delR, transforms):
        from filterbank_diffreq_3d import FourierFilterBank
        print("Filtering image data into subbands")

        mesh_shape = transforms.RadMeshgridCreation(image_data) 
        filtered_images = FourierFilterBank.get_filtered_im(image_data=image_data, Nh = Nh, DR = DR, delR=delR) 

        return mesh_shape, filtered_images