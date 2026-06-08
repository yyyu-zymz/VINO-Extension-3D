import os
import sys
import time
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.amp import autocast

# Optimize PyTorch CUDA memory allocation for large 3D FFTs
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Dynamically resolve relative imports from the utils folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.fno_spacetime import FNO3d_SpaceTime, SpectralConv3d, HardConstraintWrapper
from utils.wave_solver import NonlinearWaveSolver 
from utils.wave_losses import NonlinearWavePDELoss, NonlinearEnergyLoss

# Fix random seeds for reproducibility
torch.manual_seed(2026)
np.random.seed(2026)

class Logger(object):
    def __init__(self, filename, resume=False):
        self.terminal = sys.stdout
        mode = 'a' if resume else 'w'
        self.log = open(filename, mode, encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# Apply memory patch for stable 3D FFT computation
def apply_fft_memory_patch():
    if hasattr(SpectralConv3d, '_patched'): return
    if not hasattr(SpectralConv3d, '_original_forward'):
        SpectralConv3d._original_forward = SpectralConv3d.forward
    def memory_safe_forward(self, x):
        with autocast(device_type='cuda', enabled=False):
            return self._original_forward(x.float())
    SpectralConv3d.forward = memory_safe_forward
    SpectralConv3d._patched = True

apply_fft_memory_patch()

# ==========================================
# Data Generation & Spectral Utilities
# ==========================================
class SpectralDerivative3D:
    def __init__(self, size, device):
        self.size = size
        k = torch.fft.fftfreq(size, d=1/size, device=device) * 2 * np.pi
        kx, ky, kz = torch.meshgrid(k, k, k, indexing='ij')
        self.laplacian_k = -(kx**2 + ky**2 + kz**2)
        
    def laplacian(self, u):
        u_ft = torch.fft.fftn(u, dim=(-3, -2, -1))
        return torch.fft.ifftn(u_ft * self.laplacian_k, dim=(-3, -2, -1)).real

class WaveDataGenerator:
    def __init__(self, size, device):
        self.size = size
        self.device = device
        
    def sample(self, batch_size, amp_range=(0.5, 1.5)):
        u0 = torch.zeros((batch_size, self.size, self.size, self.size), device=self.device)
        x = torch.linspace(0, 1, self.size, device=self.device)
        X, Y, Z = torch.meshgrid(x, x, x, indexing='ij')
        
        for i in range(batch_size):
            amp = np.random.uniform(*amp_range)
            u0[i] = amp * torch.sin(2*np.pi*X) * torch.sin(2*np.pi*Y) * torch.sin(2*np.pi*Z)
        return u0

def prepare_validation_set(solver, gen, num_samples, device, t_out):
    print(f"[Data Preparation] Generating {num_samples} validation samples (Horizon T={t_out})...")
    u0_list, gt_list = [], []
    with torch.no_grad():
        for _ in range(num_samples):
            u0 = gen.sample(1, amp_range=(1.0, 2.0))
            u0_squeeze = u0[0] 
            
            u_gt_seq = solver.solve(u0_squeeze, T_out=t_out, dt_out=0.01)
            
            if u_gt_seq.shape[0] != t_out:
                t_dim = list(u_gt_seq.shape).index(t_out)
                dims = list(range(u_gt_seq.ndim))
                dims.insert(0, dims.pop(t_dim))
                u_gt_seq = u_gt_seq.permute(*dims)
            
            u0_list.append(u0)
            gt_list.append(u_gt_seq.unsqueeze(0)) 
            
    print("[Data Preparation] Validation set generated successfully.")
    return torch.cat(u0_list, dim=0), torch.cat(gt_list, dim=0)

# ==========================================
# Main Training Loop (VINO with Curriculum Learning)
# ==========================================
CONFIG = {
    'results_dir': "results/vino",
    'epochs_max': 10000,
    'patience': 200,
    'batch_size': 2,
    'val_samples': 100,
    'val_batch_size': 10,
    't_out': 15,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'modes': 8,
    'width': 32,
    'spatial_size': 64
}

def main():
    os.makedirs(CONFIG['results_dir'], exist_ok=True)
    resume_path = os.path.join(CONFIG['results_dir'], "latest.pth")
    best_model_path = os.path.join(CONFIG['results_dir'], "best.pth")
    is_resume = os.path.exists(resume_path)

    sys.stdout = Logger(os.path.join(CONFIG['results_dir'], "train.log"), resume=is_resume)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting VINO Training (Energy Regularized + Curriculum) | Horizon: T={CONFIG['t_out']}")
    print(f"Hardware: {device}")

    # Initialize architectures
    base_model = FNO3d_SpaceTime(modes=CONFIG['modes'], width=CONFIG['width'], time_steps=CONFIG['t_out']).to(device)
    model = HardConstraintWrapper(base_model, dt=0.01).to(device)
    
    solver = NonlinearWaveSolver(size=CONFIG['spatial_size'], device=device, dt_internal=0.001)
    gen = WaveDataGenerator(size=CONFIG['spatial_size'], device=device)
    spectral_deriv = SpectralDerivative3D(size=CONFIG['spatial_size'], device=device)
    
    # Dual loss objective for curriculum optimization
    pino_loss_fn = NonlinearWavePDELoss(c=1.0, dt=0.01, spectral_deriv=spectral_deriv)
    vino_loss_fn = NonlinearEnergyLoss(c=1.0, dt=0.01, spectral_deriv=spectral_deriv)
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=40, min_lr=1e-6)
    
    val_u0, val_gt = prepare_validation_set(solver, gen, num_samples=CONFIG['val_samples'], device=device, t_out=CONFIG['t_out'])
    
    start_epoch = 0
    best_l2 = float('inf')
    epochs_no_improve = 0
    history = {'epochs': [], 'train_loss': [], 'val_l2': [], 'lr': [], 'lambda_history': []}
    
    if is_resume:
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_l2 = checkpoint['best_l2']
        epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
        history = checkpoint['history']
        print(f"Resumed from epoch {start_epoch}. Current best L2: {best_l2:.5f}")

    start_time = time.time()

    try:
        for ep in range(start_epoch, CONFIG['epochs_max']):
            model.train()
            optimizer.zero_grad()
            
            # Curriculum Learning Strategy (Phase 1: Warmup, Phase 2: Dual Objective)
            if ep < 50:
                lam = 0.0
                max_amp = 0.1
            else:
                lam = min(1.0, (ep - 50) / 150.0)      
                max_amp = 0.1 + 1.9 * lam      
            
            u0_train = gen.sample(CONFIG['batch_size'], amp_range=(0.1, max_amp))
            
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                u_pred = model(u0_train)
                loss_res = pino_loss_fn(u_pred)
                loss_ene = vino_loss_fn(u_pred)
                
                # Combine residual with regularized temporal energy variance
                total_loss = loss_res + (0.5 * lam) * loss_ene 
                
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            
            # Validation Protocol (Chunked for Memory Safety)
            model.eval()
            total_val_l2 = 0.0
            
            with torch.no_grad(), autocast(device_type='cuda', dtype=torch.bfloat16):
                for i in range(0, CONFIG['val_samples'], CONFIG['val_batch_size']):
                    batch_u0 = val_u0[i : i + CONFIG['val_batch_size']]
                    batch_gt = val_gt[i : i + CONFIG['val_batch_size']]
                    
                    batch_pred = model(batch_u0)
                    diff = batch_pred - batch_gt
                    batch_l2 = (torch.norm(diff) / torch.norm(batch_gt)).item()
                    total_val_l2 += batch_l2 * len(batch_u0)
                    
                val_l2 = total_val_l2 / CONFIG['val_samples']
                
            scheduler.step(val_l2)
            current_lr = optimizer.param_groups[0]['lr']
            
            history['epochs'].append(ep)
            history['train_loss'].append(total_loss.item())
            history['val_l2'].append(val_l2)
            history['lr'].append(current_lr)
            history['lambda_history'].append(lam)
            
            checkpoint_state = {
                'epoch': ep,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_l2': best_l2,
                'history': history,
                'epochs_no_improve': epochs_no_improve,
                'config': CONFIG
            }
            torch.save(checkpoint_state, resume_path)
            
            status_msg = ""
            if val_l2 < best_l2:
                best_l2 = val_l2
                epochs_no_improve = 0
                status_msg = "[New Best]"
                torch.save(checkpoint_state, best_model_path)
            else:
                epochs_no_improve += 1
                
            print(f"Epoch: {ep:05d} | LR: {current_lr:.1e} | Loss: {total_loss.item():.2f} | Val L2: {val_l2:.5f} | Lam: {lam:.2f} | Amp: {max_amp:.2f} {status_msg}")
                
            if epochs_no_improve >= CONFIG['patience']:
                print(f"Early stopping triggered at epoch {ep}. Best Val L2: {best_l2:.5f}")
                break

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        
    finally:
        if os.path.exists(best_model_path):
            best_checkpoint = torch.load(best_model_path, map_location=device)
            best_checkpoint['history'] = history 
            torch.save(best_checkpoint, best_model_path)
            print("Full training history preserved in best.pth.")

        elapsed = (time.time() - start_time) / 3600
        print(f"Process ended in {elapsed:.2f} hours. Best Test Error: {best_l2:.5f}")

        # Three-panel visual analytics for VINO
        plt.figure(figsize=(15, 4))
        plt.subplot(1, 3, 1)
        plt.plot(history['epochs'], history['lambda_history'], color='green')
        plt.title('Curriculum Schedule (Lambda)')
        plt.xlabel('Epoch')
        plt.grid(True)
        
        plt.subplot(1, 3, 2)
        plt.plot(history['epochs'], history['train_loss'], color='blue')
        plt.title('VINO Training Loss (Total)')
        plt.xlabel('Epoch')
        plt.yscale('log')
        plt.grid(True)
        
        plt.subplot(1, 3, 3)
        plt.plot(history['epochs'], history['val_l2'], color='orange')
        plt.title('Validation Relative L2 Error')
        plt.xlabel('Epoch')
        plt.yscale('log')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG['results_dir'], "metrics.png"), dpi=300)

if __name__ == "__main__":
    main()