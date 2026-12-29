import torch
import math
import time
import sys

from .utils.visualize import visualize
from .config import *
from .dataset import data, classes
from .model import Net


# Build model
model = Net(num_classes=num_classes, D=D)
optimizer = torch.optim.Adam(model.parameters())
mse = torch.nn.MSELoss()

# Build noise schedule
timesteps = torch.arange(T+1)
alpha_hat = torch.cos((timesteps/T+0.05)/(1+0.05) * math.pi / 2)**2
alpha_hat = alpha_hat / alpha_hat[0]
alpha_hat = alpha_hat.clamp(min=1e-4)

# Training loop
def train():
    model = model.to(device)
    data = data.to(device)
    classes = classes.to(torch.long).to(device)
    alpha_hat = alpha_hat.to(device)
    losses = []
    for i in range(training_steps):
        optimizer.zero_grad()
        idx = torch.randint(0, data.shape[0], (B,))  # (B, )
        im = data[idx]  # (B, 2)
        y = torch.where(torch.rand(B, device=device) < 0.1, num_classes, classes[idx])  # (B, )

        t = torch.randint(1, T+1, (B, ), device=device)
        eps = torch.randn_like(im).to(device)  # (B, 2)
        noisy_im = torch.sqrt(alpha_hat[t][:, None]) * im + torch.sqrt(1-alpha_hat[t][:, None]) * eps  # (B, 2)
        
        eps_hat_cond = model(noisy_im, t, y)
        eps_hat_unco = model(noisy_im, t, torch.tensor(num_classes, device=device))
        
        loss = mse(eps, gamma * eps_hat_cond + (1-gamma) * eps_hat_unco)
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if i % 5000 == 0:
            print(f'Step {i}: recent loss = {sum(losses[-5000:]) / 5000 if len(losses) > 5000 else losses[-1]}')
    
    torch.save(model.state_dict(), save_path / f'ddpm{time.strftime("%Y%m%d_%H%M%S")}.pth')
    return losses

def sample(ckpt: Path, y: int, samples: int = 300):
    # Load model
    model.load_state_dict(torch.load(HERE / ckpt, map_location='cpu'))
    
    ### Start sampling
    x_T = torch.randn((samples, 2))
    traj = torch.empty([T, samples, 2])
    y = torch.tensor(y)

    with torch.no_grad():
        for t in range(T, 0, -1):
            z = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            x_t = x_T if t == T else traj[t]  # (samples, 2)
            alpha = alpha_hat[t] / alpha_hat[t-1]
            sigma = torch.sqrt((1 - alpha) * (1 - alpha_hat[t-1]) / (1 - alpha_hat[t]))
            t_tensor = t * torch.ones((samples, ), dtype=torch.long)  # (samples,)
            x_tnext = 1/torch.sqrt(alpha) * (x_t - (1 - alpha)/torch.sqrt(1 - alpha_hat[t]) * 
                                            (gamma * model(x_t, t_tensor, torch.tensor(y)) + (1-gamma) * model(x_t, t_tensor, torch.tensor(num_classes))))
            x_tnext = x_tnext + sigma * z
            traj[t-1] = x_tnext
            
    ### Display work
    trajectory = torch.cat([traj, x_T.unsqueeze(0)], dim=0).detach().float().cpu().numpy()
    target = data.detach().float().cpu().numpy()
    visualize(model, alpha_hat, trajectory, target, T, y)
    
if __name__ == "__main__":
    assert len(sys.argv) >= 2
    mode = sys.argv[1]
    if mode == 'train':
        train()
    elif mode == 'sample':
        ckpt_path = sys.argv[2]
        y = int(sys.argv[3])
        sample(ckpt_path, y)

"""
uv run -m 'toy-diffusion.diffusion' train
uv run -m 'toy-diffusion.diffusion' sample ckpt/diff.pth 0
"""
