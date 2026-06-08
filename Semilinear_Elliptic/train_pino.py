import os
import sys
import time
import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.fno_3d import FNO3d
from utils.fno_utils import LpLoss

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

CONFIG = {
    'data_path': "data/dataset.npz",
    'results_dir': "results/pino",
    'epochs': 1000,          
    'patience': 100,         
    'batch_size': 4,         
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'scheduler_step': 100,
    'scheduler_gamma': 0.8,
    'modes': 12,
    'width': 64,
    'n_layers': 4,
    'resolution': 64,
    'p_value': 2.5
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PinoSemilinearLoss3D(torch.nn.Module):
    def __init__(self, p=2.5, resolution=64):
        super(PinoSemilinearLoss3D, self).__init__()
        self.p = p
        self.spacing = (1.0 / resolution, 1.0 / resolution, 1.0 / resolution)
        self.epsilon = 1e-8

    def forward(self, u_pred, g_input):
        u = u_pred.permute(0, 4, 1, 2, 3).squeeze(1)
        g = g_input.permute(0, 4, 1, 2, 3).squeeze(1)

        grad_u = torch.gradient(u, spacing=self.spacing, dim=(1, 2, 3))
        ux, uy, uz = grad_u[0], grad_u[1], grad_u[2]
        
        uxx = torch.gradient(ux, spacing=self.spacing[0], dim=1)[0]
        uyy = torch.gradient(uy, spacing=self.spacing[1], dim=2)[0]
        uzz = torch.gradient(uz, spacing=self.spacing[2], dim=3)[0]
        laplacian = uxx + uyy + uzz
        
        u_abs = torch.abs(u) + self.epsilon
        nonlinearity = torch.pow(u_abs, self.p - 2) * u
        
        residual = -laplacian - nonlinearity - g
        return torch.mean(residual**2)

def main():
    os.makedirs(CONFIG['results_dir'], exist_ok=True)
    resume_path = os.path.join(CONFIG['results_dir'], "latest.pth")
    best_model_path = os.path.join(CONFIG['results_dir'], "best.pth")
    is_resume = os.path.exists(resume_path)

    sys.stdout = Logger(os.path.join(CONFIG['results_dir'], "train.log"), resume=is_resume)
    print(f"Starting PINO Training (Semilinear) | Resolution: {CONFIG['resolution']}^3 | p: {CONFIG['p_value']}")

    if not os.path.exists(CONFIG['data_path']):
        raise FileNotFoundError(f"Dataset not found at {CONFIG['data_path']}")

    data = np.load(CONFIG['data_path'])
    g_train = torch.from_numpy(data['g_train']).float().unsqueeze(-1)
    g_test = torch.from_numpy(data['g_test']).float().unsqueeze(-1)
    u_test = torch.from_numpy(data['u_test']).float().unsqueeze(-1)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(g_train), 
        batch_size=CONFIG['batch_size'], shuffle=True, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(g_test, u_test), 
        batch_size=CONFIG['batch_size'], shuffle=False
    )

    model = FNO3d(CONFIG['modes'], CONFIG['modes'], CONFIG['modes'], CONFIG['width'], CONFIG['n_layers']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=CONFIG['scheduler_step'], gamma=CONFIG['scheduler_gamma'])
    
    pino_loss_fn = PinoSemilinearLoss3D(p=CONFIG['p_value'], resolution=CONFIG['resolution'])
    l2_eval_fn = LpLoss(size_average=True)

    start_epoch = 0
    best_err = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'test_error': [], 'lr': []}

    if is_resume:
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_err = checkpoint['best_err']
        patience_counter = checkpoint.get('patience_counter', 0)
        history = checkpoint['history']
        print(f"Resumed from epoch {start_epoch}. Current best error: {best_err:.6f}")

    start_time = time.time()

    try:
        for epoch in range(start_epoch, CONFIG['epochs']):
            model.train()
            train_loss = 0.0
            
            for g_batch, in train_loader:
                g_batch = g_batch.to(device)
                optimizer.zero_grad()
                u_pred = model(g_batch)
                
                loss = pino_loss_fn(u_pred, g_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            
            model.eval()
            test_err = 0.0
            with torch.no_grad():
                for g_batch, u_true in test_loader:
                    g_batch, u_true = g_batch.to(device), u_true.to(device)
                    out = model(g_batch)
                    test_err += l2_eval_fn(out, u_true).item()
            
            avg_test_err = test_err / len(test_loader)
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()

            history['train_loss'].append(avg_train_loss)
            history['test_error'].append(avg_test_err)
            history['lr'].append(current_lr)

            checkpoint_state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'config': CONFIG,
                'history': history, 
                'best_err': best_err,
                'patience_counter': patience_counter
            }
            torch.save(checkpoint_state, resume_path)

            status_msg = ""
            if avg_test_err < best_err:
                best_err = avg_test_err
                patience_counter = 0
                status_msg = "[New Best]"
                torch.save(checkpoint_state, best_model_path)
            else:
                patience_counter += 1
                
            print(f"Epoch: {epoch+1:04d} | LR: {current_lr:.2e} | Train Loss: {avg_train_loss:.6f} | Test Error: {avg_test_err:.6f} {status_msg}")

            if patience_counter >= CONFIG['patience']:
                print(f"Early stopping triggered at epoch {epoch+1}.")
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
        print(f"Process ended in {elapsed:.2f} hours. Best Test Error: {best_err:.6f}")

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], color='red')
        plt.title('PINO Training Loss (Residual)')
        plt.xlabel('Epoch')
        plt.yscale('log')
        plt.grid(True)
        plt.subplot(1, 2, 2)
        plt.plot(history['test_error'], color='orange')
        plt.title('Test Relative L2 Error')
        plt.xlabel('Epoch')
        plt.yscale('log')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(CONFIG['results_dir'], "metrics.png"), dpi=300)

if __name__ == "__main__":
    main()