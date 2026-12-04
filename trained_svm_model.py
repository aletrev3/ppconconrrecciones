"""
SAVE AND LOAD THE TRAINED MODEL
"""
import pickle
import numpy as np

ARRAYS = ("average_aligns_pos", "mask", "flat_eigen", "X_min", "X_max", "pos", "neg") 


def save_model(model_data, path):
    data = {k: (np.asarray(v) if k in ARRAYS else v) for k, v in model_data.items()}
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print("MODEL SAVED AT", path, flush=True)


def load_model(path):
    with open(path, "rb") as f:
        model_data = pickle.load(f)
    print("MODEL LOADED FROM", path, flush=True)
    return model_data