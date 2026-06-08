import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 
        self.modes2 = modes2
        self.modes3 = modes3

        scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat))

    def compl_mul3d(self, input_tensor, weights):
        return torch.einsum("bixyz,ioxyz->boxyz", input_tensor, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))

        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)

        x = torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))
        return x

class FNO3d_SpaceTime(nn.Module):
    def __init__(self, modes=8, width=32, time_steps=20):
        super(FNO3d_SpaceTime, self).__init__()
        self.modes = modes
        self.width = width
        self.time_steps = time_steps

        self.p = nn.Linear(4, self.width) 
        
        self.conv0 = SpectralConv3d(self.width, self.width, modes, modes, modes)
        self.conv1 = SpectralConv3d(self.width, self.width, modes, modes, modes)
        self.conv2 = SpectralConv3d(self.width, self.width, modes, modes, modes)
        self.conv3 = SpectralConv3d(self.width, self.width, modes, modes, modes)
        
        self.w0 = nn.Conv3d(self.width, self.width, 1)
        self.w1 = nn.Conv3d(self.width, self.width, 1)
        self.w2 = nn.Conv3d(self.width, self.width, 1)
        self.w3 = nn.Conv3d(self.width, self.width, 1)
        
        self.q = nn.Linear(self.width, 128)
        self.fc = nn.Linear(128, self.time_steps) 

        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, u0, grid):
        x = torch.cat([u0.unsqueeze(-1), grid], dim=-1)
        x = self.p(x)
        x = x.permute(0, 4, 1, 2, 3)

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = F.gelu(x)
        
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = F.gelu(x)
        
        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        x = x.permute(0, 2, 3, 4, 1)
        x = self.q(x)
        x = F.gelu(x)
        x = self.fc(x)
        
        x = x.permute(0, 4, 1, 2, 3) 
        return x

class HardConstraintWrapper(nn.Module):
    def __init__(self, model, dt=0.01):
        super().__init__()
        self.model = model
        self.dt = dt

    def forward(self, u0, v0=None):
        B, Nx, Ny, Nz = u0.shape
        device = u0.device
        
        if not hasattr(self, 'grid') or self.grid.shape[1:4] != (Nx, Ny, Nz) or self.grid.device != device:
             gx = torch.linspace(0, 1, Nx, device=device)
             gy = torch.linspace(0, 1, Ny, device=device)
             gz = torch.linspace(0, 1, Nz, device=device)
             self.grid = torch.stack(torch.meshgrid(gx, gy, gz, indexing='ij'), dim=-1).unsqueeze(0)
             
             mask_x = gx * (1 - gx)
             mask_y = gy * (1 - gy)
             mask_z = gz * (1 - gz)
             spatial_mask = mask_x.view(-1, 1, 1) * mask_y.view(1, -1, 1) * mask_z.view(1, 1, -1)
             
             self.spatial_mask = spatial_mask.unsqueeze(0).unsqueeze(0)

        grid_batch = self.grid.expand(B, -1, -1, -1, -1)

        u_net = self.model(u0, grid_batch)
        T = u_net.shape[1]

        t_vec = torch.arange(0, T, device=device).float() * self.dt
        t_tensor = t_vec.view(1, T, 1, 1, 1)
        
        if v0 is None:
            v0 = torch.zeros_like(u0)
            
        linear_part = u0.unsqueeze(1) + t_tensor * v0.unsqueeze(1)
        
        correction_part = (t_tensor ** 2) * u_net * self.spatial_mask
        
        u_final = linear_part + correction_part
        return u_final