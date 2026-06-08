import torch

class NonlinearWavePDELoss:
    def __init__(self, c=1.0, dt=0.01, spectral_deriv=None):
        self.c = c
        self.dt = dt
        self.spectral_deriv = spectral_deriv

    def __call__(self, u):
        # Temporal derivatives
        u_t = (u[:, 1:, ...] - u[:, :-1, ...]) / self.dt
        u_tt = (u_t[:, 1:, ...] - u_t[:, :-1, ...]) / self.dt
        
        # Spatial Laplacian evaluated at intermediate timesteps
        u_mid = u[:, 1:-1, ...] 
        laplacian_u = self.spectral_deriv.laplacian(u_mid)
        
        # Cubic nonlinearity
        nonlinear_term = u_mid ** 3
        
        # Strong-form residual: u_tt - c^2 * Delta u + u^3 = 0
        residual = u_tt - (self.c**2) * laplacian_u + nonlinear_term
        
        return torch.mean(residual**2)


class NonlinearEnergyLoss:
    def __init__(self, c=1.0, dt=0.01, spectral_deriv=None):
        self.c = c
        self.dt = dt
        self.spectral_deriv = spectral_deriv

    def __call__(self, u):
        # Kinetic energy
        u_t = (u[:, 1:, ...] - u[:, :-1, ...]) / self.dt
        E_k = 0.5 * torch.mean(u_t**2, dim=(-3, -2, -1))
        
        # Gradient potential energy via Green's identity: |Du|^2 -> -u*Delta u
        u_mid = u[:, :-1, ...] 
        lap_u = self.spectral_deriv.laplacian(u_mid)
        E_p_grad = -0.5 * torch.mean(u_mid * lap_u, dim=(-3, -2, -1))
        
        # Nonlinear potential energy F(u) = 1/4 * u^4
        E_p_nonlin = 0.25 * torch.mean(u_mid ** 4, dim=(-3, -2, -1))
        
        E_total = E_k + E_p_grad + E_p_nonlin
        
        # Temporal Energy-Variance Regularization
        return torch.var(E_total) / (torch.mean(E_total) + 1e-6)