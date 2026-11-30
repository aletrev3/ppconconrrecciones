from rotationshift_3d import RotationShift
import numpy as np 
import scipy.ndimage
from skimage.transform import warp_polar
import jax
import jax.numpy as jnp
import s2fft 
import jax
jax.config.update("jax_enable_x64", True)

from variantextraction_diffreq_3d import VariantExtraction
from rotationshift_3d import RotationShift

#FUN 4
def rotate(cube, avg_coef, patch_rad, output_shape, thetas, phis, L):
    (alpha, beta, gamma), = RotationShift.RotationalXcorr([avg_coef], [cube], patch_rad, output_shape, thetas, phis, L)
    R = RotationShift.AnglesRoMmatrix(alpha, beta, gamma) 
    return RotationShift.rotate_volume(cube, R) #best rotation angle

#FUN 3
def shift(cube, average):
    shifted, _, _, _ = RotationShift.ShiftedXcorr(
        average_patches=average, next_patch=cube)
    return np.asarray(shifted, dtype=np.float64)

#FUN 5
def spherical_mask(shape):
    c = (np.array(shape) - 1) / 2
    zz, yy, xx = np.indices(shape)
    r2 = (zz - c[0])**2 + (yy - c[1])**2 + (xx - c[2])**2
    return r2 <= c.min()**2

#FUN 6
def masked_corr(a, b, mask):
    a = a[mask]
    b = b[mask]
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return np.mean(a * b)

def on_cpu(funct):
    def val_ch(*args, **kwargs):
        with jax.default_device(jax.devices("cpu")[0]):
            return funct(*args, **kwargs)
    return val_ch

@on_cpu

#FUN 1
def ParticleAlign(patches, center, patch_rad, output_shape, thetas, phis, L):
    average = np.array(patches[0][0], dtype=np.float64, copy=True) 
    n_average = 1
    aligned_all = [average.copy()]
    mask = spherical_mask(average.shape)

    all_p = [patch for coord in patches for patch in coord]

    for patch in all_p[1:]:
        current = np.asarray(patch, dtype=np.float64)
        avg_coef = spherical_coefs(average, center, patch_rad, output_shape, thetas, phis, L)

        for _ in range(2):
            opt_sr = shift(rotate(current, avg_coef, patch_rad, output_shape, thetas, phis, L),average)
            opt_rs = rotate(shift(current, average),avg_coef, patch_rad, output_shape, thetas, phis, L)

            if masked_corr(opt_sr, average, mask) >= masked_corr(opt_rs, average, mask):
                current = opt_sr
            else:
                current = opt_rs

        aligned_all.append(current)
        n_average += 1
        average += (current - average) / n_average

    return average, aligned_all 


#FUN 2

def spherical_coefs(volume, center, patch_rad, output_shape, thetas, phis, L):
    sph = VariantExtraction.warp_spherical_3d_torch(
        volume_in=volume, center=center, max_radius=patch_rad,
        output_shape=output_shape, device="cpu", thetas=thetas, phis=phis)
    sph = sph.numpy()
    coefs = [s2fft.forward(sph[i], L, sampling="mw", method="jax", reality=True)
             for i in range(sph.shape[0])]
    return jnp.stack(coefs)
