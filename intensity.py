import numpy as np

from particlealignment_3d import spherical_mask
from transformNegative import NegTransform

def ParticleIntensity(cartesian_patches, Ni): 
   
    percentages = np.linspace(10, 100, Ni)
    cartesian_mask = spherical_mask(cartesian_patches[0][0].shape) #not necessary to calculate for every patch
    converted_patches = NegTransform.FlattenPatches(cartesian_patches, cartesian_mask) 
    mean_raw = converted_patches.mean(axis = 1)
    std_raw = converted_patches.std(axis =1) 
    std_raw = np.where(std_raw == 0, 1.0, std_raw)
    norm = (converted_patches - mean_raw[:,None])/std_raw[:,None]
    quantiles = (np.percentile(norm, percentages, axis = 1)).T


    return np.column_stack((mean_raw,std_raw,quantiles))


def intensity_features(cartesian_patches_pos, cartesian_patches_neg,Ni):
    IntensityFeatures_pos = ParticleIntensity(cartesian_patches=cartesian_patches_pos, Ni = Ni)
    IntensityFeatures_neg = ParticleIntensity(cartesian_patches=cartesian_patches_neg, Ni = Ni)

    return IntensityFeatures_pos, IntensityFeatures_neg