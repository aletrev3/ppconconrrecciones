import numpy as np
from sklearn.decomposition import PCA

class pca_building:

    def subBandPCA (subimage_xcorr): #subband correlation pca
        filter_subband_models = []
        stacked_particles = np.array([a + s1 + s2 for a, s1, s2 in subimage_xcorr]) 
        n_particles = stacked_particles.shape[0]

        for c in range(stacked_particles.shape[1]):
            xcorr_types = stacked_particles[:, c].reshape(n_particles, -1) 
            one_pca = PCA(n_components=4, svd_solver="randomized", random_state=0) 
            one_pca.fit(xcorr_types) #
            filter_subband_models.append(one_pca)

        # print(filter_subband_models)
        return filter_subband_models 

    def transformNegatives (subband_models, neg_corrs): 
        stacked_particles = np.array([a + s1 + s2 for a, s1, s2 in neg_corrs])
        n_negativos = stacked_particles.shape[0]
        transformed_channels = []

        for c in range(stacked_particles.shape[1]):
            xcorr_types = stacked_particles[:, c].reshape(n_negativos, -1)
            transformed_channels.append(subband_models[c].transform(xcorr_types))

        return np.concatenate(transformed_channels, axis=1) 

    def subband_pca(xcorr_pos, xcorr_neg):
        models = pca_building.subBandPCA(subimage_xcorr=xcorr_pos)
        negative_subband_features = pca_building.transformNegatives(subband_models=models, neg_corrs=xcorr_neg)
        positive_subband_features = pca_building.transformNegatives(subband_models=models, neg_corrs=xcorr_pos)

        return models, positive_subband_features, negative_subband_features 
