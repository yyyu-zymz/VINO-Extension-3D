import os
import time
import numpy as np
from tqdm import tqdm
from scipy.interpolate import RegularGridInterpolator

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Configuration
TARGET_RES = 64
SOURCE_RES = 16
N_TRAIN = 1000
N_TEST = 100
LENGTH_SCALE = 0.2
SCALING = 50.0

# Dynamic path resolution to ensure output goes to ../data
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, "../data")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def generate_smooth_source_batch(n_samples):
    print(f"Generating {n_samples} samples on {SOURCE_RES}^3, upscaling to {TARGET_RES}^3...")
    
    k_x = np.fft.fftfreq(SOURCE_RES, d=1/SOURCE_RES)
    Kx, Ky, Kz = np.meshgrid(k_x, k_x, k_x, indexing='ij')
    K_sq = (2 * np.pi * Kx)**2 + (2 * np.pi * Ky)**2 + (2 * np.pi * Kz)**2
    root_spectral_density = np.exp(-0.5 * (LENGTH_SCALE**2) * K_sq)
    
    f_final = np.zeros((n_samples, TARGET_RES, TARGET_RES, TARGET_RES), dtype=np.float32)
    
    x_coarse = np.linspace(0, 1, SOURCE_RES)
    x_fine = np.linspace(0, 1, TARGET_RES)
    grid_fine = np.meshgrid(x_fine, x_fine, x_fine, indexing='ij')
    pts_fine = np.stack(grid_fine, axis=-1)
    
    for i in tqdm(range(n_samples), desc="Generating & Upscaling"):
        noise = np.random.normal(0, 1, (SOURCE_RES, SOURCE_RES, SOURCE_RES)) + \
                1j * np.random.normal(0, 1, (SOURCE_RES, SOURCE_RES, SOURCE_RES))
        grf = np.fft.ifftn(root_spectral_density * noise).real
        
        std = np.std(grf)
        if std > 1e-8:
            grf = (grf - np.mean(grf)) / std * SCALING
        
        interp = RegularGridInterpolator((x_coarse, x_coarse, x_coarse), grf, method='linear')
        f_final[i] = interp(pts_fine)
            
    return f_final

if __name__ == "__main__":
    print("[Data Generation] Starting smooth source terms generation...")
    start_time = time.time()
    
    f_train = generate_smooth_source_batch(N_TRAIN)
    f_test = generate_smooth_source_batch(N_TEST)
    
    save_path = os.path.join(OUTPUT_DIR, "source_only.npz")
    np.savez_compressed(save_path, f_train=f_train, f_test=f_test)
    
    elapsed = time.time() - start_time
    print(f"[Data Generation] Process completed in {elapsed:.2f}s.")
    print(f"[Data Generation] Output saved to: {os.path.abspath(save_path)}")