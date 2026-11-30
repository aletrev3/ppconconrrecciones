import numpy as np
import jax.numpy as jnp

class NegTransform:

    def FlattenPatches(negative_patches, mask):
        flattened_patches = [
            np.asarray(patch)[mask]        
            for coordinate_patches in negative_patches
            for patch in coordinate_patches]
        return np.stack(flattened_patches)  

    def normalization(flat_neg, flat_eigen):
        mean = flat_neg.mean(axis=1, keepdims=True)
        std = flat_neg.std(axis=1, keepdims=True)
        std = jnp.where(std == 0, 1.0, std)
        normalized = (flat_neg - mean) / std 
        return normalized @ flat_eigen.T    

    def rotational_pca(cartesian_patches_pos, cartesian_patches_neg, flat_eigen, mask):
        patches_neg = NegTransform.FlattenPatches(cartesian_patches_neg, mask)
        eigen_neg = NegTransform.normalization(patches_neg, flat_eigen)

        patches_pos = NegTransform.FlattenPatches(cartesian_patches_pos, mask)
        eigen_pos = NegTransform.normalization(patches_pos, flat_eigen)

        return eigen_pos, eigen_neg 
  