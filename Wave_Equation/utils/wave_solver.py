import torch
import numpy as np

class NonlinearWaveSolver:
    def __init__(self, size, device, dt_internal=0.001):
        self.size = size
        self.device = device
        self.dt = dt_internal
        
        k = torch.fft.fftfreq(size, d=1/size, device=device) * 2 * np.pi
        kx, ky, kz = torch.meshgrid(k, k, k, indexing='ij')
        
        # Laplacian in Fourier domain corresponds to -|k|^2
        self.laplacian_k = -(kx**2 + ky**2 + kz**2)
        
    def compute_rhs(self, u_ft, v_ft):
        du_dt = v_ft
        linear_term = self.laplacian_k * u_ft

        u_phys = torch.fft.ifftn(u_ft, dim=(-3, -2, -1)).real
        nonlinear_phys = -(u_phys ** 3) 
        nonlinear_ft = torch.fft.fftn(nonlinear_phys, dim=(-3, -2, -1))
        
        dv_dt = linear_term + nonlinear_ft
        
        return du_dt, dv_dt

    def solve(self, u0, T_out=20, dt_out=0.01):
        u_ft = torch.fft.fftn(u0, dim=(-3, -2, -1))
        v_ft = torch.zeros_like(u_ft)
        
        u_list = []
        steps_per_frame = int(round(dt_out / self.dt))
        
        current_u_ft = u_ft
        current_v_ft = v_ft

        for t_step in range(T_out):
            u_phys = torch.fft.ifftn(current_u_ft, dim=(-3, -2, -1)).real
            u_list.append(u_phys)

            # RK4 Integration steps
            for _ in range(steps_per_frame):
                k1_u, k1_v = self.compute_rhs(current_u_ft, current_v_ft)
                
                k2_u, k2_v = self.compute_rhs(current_u_ft + 0.5 * self.dt * k1_u, 
                                              current_v_ft + 0.5 * self.dt * k1_v)
                
                k3_u, k3_v = self.compute_rhs(current_u_ft + 0.5 * self.dt * k2_u, 
                                              current_v_ft + 0.5 * self.dt * k2_v)
                
                k4_u, k4_v = self.compute_rhs(current_u_ft + self.dt * k3_u, 
                                              current_v_ft + self.dt * k3_v)
                
                current_u_ft = current_u_ft + (self.dt / 6.0) * (k1_u + 2 * k2_u + 2 * k3_u + k4_u)
                current_v_ft = current_v_ft + (self.dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

        return torch.stack(u_list, dim=1)