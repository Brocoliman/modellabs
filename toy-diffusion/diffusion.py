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

# Build noise schedule
timesteps = torch.arange(T+1)
alpha_hat = torch.cos((timesteps/T+0.05)/(1+0.05) * math.pi / 2)**2
alpha_hat = alpha_hat / alpha_hat[0]
alpha_hat = alpha_hat.clamp(min=1e-4)

# Training loop
def train(model, data, classes):
    optimizer = torch.optim.Adam(model.parameters())
    mse = torch.nn.MSELoss()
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

def sample(model, data, y: int, samples: int = 300):
    ### Start sampling
    x = torch.randn((samples, 2))
    trajectory = torch.empty([T+1, samples, 2])
    trajectory[T] = x
    y = torch.tensor(y)

    with torch.no_grad():
        for i in range(T, 0, -1):
            z = torch.randn_like(x) if i > 1 else torch.zeros_like(x)
            alpha = alpha_hat[i] / alpha_hat[i-1]
            sigma = torch.sqrt((1 - alpha) * (1 - alpha_hat[i-1]) / (1 - alpha_hat[i]))
            t = torch.full((samples, ), i, dtype=torch.long)  # (samples,)
            out = gamma * model(x, t, y) + (1-gamma) * model(x, t, torch.tensor(num_classes))
            x = 1/torch.sqrt(alpha) * (x - (1 - alpha)/torch.sqrt(1 - alpha_hat[i]) * out) + sigma * z
            trajectory[i-1] = x
            
    ### Display work
    trajectory = trajectory.detach().float().cpu().numpy()
    target = data.detach().float().cpu().numpy()
    visualize(model, lambda eps, t: - eps / torch.sqrt(1 - alpha_hat[t]), trajectory, target, T, y)

def eps_star(x_t, t, y):
    assert (t[0] == t).all()
    t = t[0]
    pts = data if y == num_classes else data[classes == y]
    ab = alpha_hat[t]
    d2 = ((x_t[:, None, :] - ab.sqrt() * pts[None]) ** 2).sum(-1)  # (S, N)
    w = torch.softmax(-d2 / (2 * (1 - ab)), dim=1)
    x0_mean = w @ pts                                              # E[x0 | x_t]
    return (x_t - ab.sqrt() * x0_mean) / (1 - ab).sqrt()
    
if __name__ == "__main__":
    assert len(sys.argv) >= 2
    mode = sys.argv[1]
    if mode == 'train':
        train(model, data, classes)
    elif mode == 'sample':
        ckpt_path = Path(HERE / sys.argv[2])
        y = int(sys.argv[3])
        if ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
            sample(model, data, y)
        else:
            sample(eps_star, data, y)

"""
uv run -m 'toy-diffusion.diffusion' train
uv run -m 'toy-diffusion.diffusion' sample ckpt/diff.pth 0
"""
