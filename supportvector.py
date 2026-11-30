from sklearn.svm import SVC

from datasetbuild import datasetBuild

def SVMtraining (X_norm, y):
    model = SVC(kernel="rbf",C=8.0,gamma=0.125,tol=0.001, probability=True)
    svm_model = model.fit(X_norm, y)

    return svm_model


def train_svm(positive_subband_features, IntensityFeatures_pos, eigen_pos, negative_subband_features, IntensityFeatures_neg, eigen_neg):
    positive_features = datasetBuild.columnsPerGroup(subbands=positive_subband_features, intensity=IntensityFeatures_pos, invar_rot=eigen_pos) #toma las 3 features q se usan
    negative_features = datasetBuild.columnsPerGroup(subbands=negative_subband_features, intensity=IntensityFeatures_neg, invar_rot=eigen_neg) #para neg y pos

    X = datasetBuild.Stack(negativos=negative_features, positivos=positive_features) 
    y = datasetBuild.Labeling(n_pos=positive_features.shape[0],n_neg=negative_features.shape[0])

    X_norm, X_min, X_max = datasetBuild.Normalization(X=X, y=y) 

    model =  SVMtraining(X_norm=X_norm, y = y) 
    print("SVM TRAINING COMPLETE")

    return model, X_min, X_max  


