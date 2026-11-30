#particle alignment for average sample
import numpy as np
from scipy.signal import correlate
import scipy.ndimage
import s2fft 
import jax.numpy as jnp
from s2fft.sampling import s2_samples
from scipy.ndimage import affine_transform

import jax
jax.config.update("jax_enable_x64", True)



class RotationShift:
    
    @staticmethod
    #FUN 4.1
    def RotationalXcorr(stacked_coef, shifted_all, patch_rad,output_shape, thetas, phis, L):
        from variantextraction_diffreq_3d import VariantExtraction

        
        rotated_patches = [] 
        r = jnp.linspace(0, patch_rad, output_shape[0])
        w = r**2
        ls = jnp.arange(L)
        angles = []
        
        for patch, stacked_coef in zip(shifted_all, stacked_coef):            
            n = 2*patch_rad + 1
            center = ((n-1)/2, (n-1)/2, (n-1)/2)   
            next_polar = VariantExtraction.warp_spherical_3d_torch(volume_in=patch, center= center, max_radius= patch_rad, output_shape=output_shape, device = "cpu", thetas=thetas, phis=phis)
            num_np = next_polar.numpy()
            harmonics = []
            for i in range (num_np.shape[0]):
                coef = s2fft.forward(num_np[i], L, sampling = "mw", method = "jax", reality = True)
                harmonics.append(coef)
            coefs = jnp.stack(harmonics) 
            rotated_patches.append(coefs)

            F = jnp.einsum("r,rlm,rln->lmn", w, stacked_coef, jnp.conj(coefs))
            F = F * (8 * jnp.pi**2 / (2 * ls + 1))[:, None, None]
            flmn = jnp.transpose(F, (2, 0, 1))
            N = L
            corr = s2fft.wigner.inverse(flmn, L, N, sampling="mw", method="jax_ssht", reality=False)
            corr = jnp.real(corr)
            #print(f"CORR MAX {corr.max()} CORR MEAN {corr.mean()} CORR MIN {corr.min()}")

            idx = jnp.unravel_index(jnp.argmax(corr), corr.shape)
            #print ("IDX", idx)

            alpha_grid = s2_samples.phis_equiang(L, sampling="mw")
            beta_grid = s2_samples.thetas(L, sampling="mw")
            gamma_grid = 2 * np.pi * np.arange(2 * N - 1) / (2 * N - 1)

            idx_gamma, idx_beta, idx_alpha = idx

            gamma = gamma_grid[idx_gamma]
            beta = beta_grid[idx_beta]
            alpha = alpha_grid[idx_alpha]

            #print(f"ALPHA {alpha}, BETA {beta}, GAMMA; {gamma}")
            angles.append((alpha,beta,gamma))
        #print("ANGLES", angles)

        return angles

    #FUN 4.2
    def AnglesRoMmatrix(alpha, beta, gamma):
        def Rz(a): 
            c, s = np.cos(a), np.sin(a)
            return np.array([[c, -s, 0],[s,  c, 0],[0,  0, 1]])
        def Ry(b): 
            c, s = np.cos(b), np.sin(b)
            return np.array([[ c, 0, s],[ 0, 1, 0],[-s, 0, c]])
        
        return Rz(alpha) @ Ry(beta) @ Rz(gamma)
    
    #FUN 4.3
    def rotate_volume(volume, R_xyz, order=1):
        vol = np.asarray(volume, dtype=np.float64)
        P = np.eye(3)[::-1]          
        R_zyx = P @ R_xyz @ P       
        M = R_zyx.T                   
        c = (np.array(vol.shape) - 1) / 2
        offset = c - M @ c     
        rotated_box = affine_transform(vol, M, offset=offset, order=order, mode="constant", cval=vol.mean())    
        return rotated_box
         
    @staticmethod
    #FUN 3.1 
    def ShiftedXcorr(next_patch, average_patches):
        center = next_patch.shape[0] -1
        max_shift = 3
        a = np.asarray(average_patches, dtype=np.float64)
        b = np.asarray(next_patch, dtype=np.float64)
        corr = correlate(a - a.mean(), b - b.mean(), mode="full")
        r = slice(center - max_shift, center + max_shift + 1)
        window = corr[r,r,r]
        peak_y, peak_x, peak_z = np.unravel_index(np.argmax(window), window.shape)
        dy = peak_y - max_shift
        dx = peak_x - max_shift
        dz = peak_z - max_shift

        shifted_next_patch = scipy.ndimage.shift(next_patch, (dy, dx, dz), order=0, cval=b.mean()) 
        return shifted_next_patch, dx, dy, dz