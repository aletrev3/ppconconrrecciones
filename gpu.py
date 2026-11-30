"""
pip install -U "jax[cuda12]"
pip install cupy-cuda12x
pip install torch --index-url https://download.pytorch.org/whl/cu124
"""
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import scipy.ndimage
import scipy.signal
import torch
import jax
jax.config.update("jax_compilation_cache_dir", os.path.expanduser("~/.cache/jax_cache"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

try:
    import cupy as cp
    import cupyx.scipy.ndimage
    import cupyx.scipy.signal
    GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    GPU = False

if GPU:
    xp = cp
    ndi = cupyx.scipy.ndimage
    signal = cupyx.scipy.signal
else:
    xp = np
    ndi = scipy.ndimage
    signal = scipy.signal

TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def to_gpu(a):  # numpy -> GPU 
    return xp.asarray(a)


def to_cpu(a):  # GPU -> numpy 
    return cp.asnumpy(a) if GPU else np.asarray(a)


_t = [time.time()]


def flag_t(etiqueta):  
    now = time.time()
    print(f"[TIME] {etiqueta}: {now - _t[0]:.1f} s", flush=True)
    _t[0] = now


import jax  

print(f"[GPU] cupy: {'SI' if GPU else 'NO (numpy/scipy en CPU)'} | "
      f"torch: {TORCH_DEVICE} | jax: {jax.default_backend()}", flush=True)
