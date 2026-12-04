import numpy as np
import jax.numpy as jnp
from intensity import ParticleIntensity
from pca_build_3d import pca_building
from transformNegative import NegTransform

class datasetBuild:
    def columnsPerGroup(subbands, intensity, invar_rot):
        columns = jnp.concatenate((subbands, intensity, invar_rot), axis=1) 
        print(subbands.shape, intensity.shape, invar_rot.shape)
        return columns

    def Stack(negativos, positivos):
        stacked = jnp.vstack([positivos, negativos])
        return stacked

    def Labeling(n_pos, n_neg):
        labels = jnp.concatenate((jnp.ones(n_pos), 2 * jnp.ones(n_neg))) # positive = 1, negative = 2
        return labels
    def Normalization(X, y, X_min=None, X_max=None):
       

        if X_min is None:
            X_min = X.min(axis=0, keepdims=True)
            X_max = X.max(axis=0, keepdims=True)

        #print("MAX AND MIN SHAPE", X_max.shape, X_min.shape)

        v_range = X_max - X_min
        v_range = jnp.where(v_range == 0, 1.0, v_range)
        X_norm = (X - X_min) / v_range

        return X_norm, X_min, X_max


    def candidate_features(image_data, candidate_coords, filtered_images, models, flat_eigen, patch_rad, Ni, L, output_shape, mask, thetas, phis, batch=500):
        from variantextraction_diffreq_3d import VariantExtraction
        
        n = len(candidate_coords)
        blocks = []
        for i in range(0, n, batch):
            coords = candidate_coords[i:i + batch]

            sphere = VariantExtraction.ExctPatches(filtered_images=filtered_images, pos_coord=coords, patch_rad=patch_rad, polar=True, output_shape=output_shape, thetas=thetas, phis=phis)
            xcorr = VariantExtraction.XCorr(sphere_patches=sphere, L=L)
            del sphere
            cartesian = VariantExtraction.ExctPatches(filtered_images=image_data, pos_coord=coords, patch_rad=patch_rad, polar=False, output_shape=output_shape)

            intensidad = ParticleIntensity(cartesian_patches=cartesian, Ni=Ni)
            subbandas = pca_building.transformNegatives(subband_models=models, neg_corrs=xcorr)
            flattened = NegTransform.FlattenPatches(negative_patches=cartesian, mask=mask)
            eigen = NegTransform.normalization(flat_neg=flattened, flat_eigen=flat_eigen)

            blocks.append(np.asarray(jnp.concatenate((subbandas, intensidad, eigen), axis=1)))
            print(f" candidate features {min(i + batch, n)}/{n}", flush=True)

        return jnp.asarray(np.concatenate(blocks, axis=0))