import torch
import math
import time
import sys

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons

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

    # Create uniform grid
    lim = 2.2
    resolution = 25

    coords = torch.linspace(-lim, lim, resolution)
    X, Y = torch.meshgrid(coords, coords, indexing='xy')
    grid = torch.stack([X.flatten(), Y.flatten()], dim=1)

    # Precompute score fields
    device = next(model.parameters()).device
    grid = grid.to(device)
    scores = torch.zeros((T + 1, len(grid), 2))

    model.eval()
    with torch.no_grad():
        for t in range(1, T + 1):
            times = torch.full((len(grid),), t, device=device)
            score = -model(grid, times, y) / torch.sqrt(1 - alpha_hat[t])

            score = score / (score.norm(dim=1, keepdim=True) + 1e-8) / 10
            # score = score / 20

            scores[t] = score.cpu()

    scores = scores.numpy()
    X, Y = X.numpy(), Y.numpy()

    # Initialize figure
    fig, ax = plt.subplots(figsize=(8, 9))
    fig.subplots_adjust(bottom=0.2)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.grid(alpha=0.15)

    # Initialize scatter plots
    target_plot = ax.scatter(
        *target.T,
        s=10, c='red', alpha=0.35, label='Target'
    )

    generated_plot = ax.scatter(
        *trajectory[T].T,
        s=10, c='royalblue', alpha=0.7, label='Generated'
    )

    # Initialize score field
    quiver = ax.quiver(
        X, Y,
        scores[T, :, 0].reshape(X.shape),
        scores[T, :, 1].reshape(Y.shape),
        color='black', alpha=0.5,
        angles='xy', scale_units='xy', scale=0.8,
        width=0.003
    )

    title = ax.set_title(f'Score field at t = {T}')
    ax.legend()

    # Timestep slider
    slider_ax = fig.add_axes([0.2, 0.12, 0.65, 0.03])
    slider = Slider(
        slider_ax, 't',
        valmin=0, valmax=T,
        valinit=T, valstep=1
    )

    # Display checkboxes
    check_ax = fig.add_axes([0.35, 0.01, 0.3, 0.09])
    checks = CheckButtons(
        check_ax,
        ['Original target', 'Score field'],
        [True, True]
    )

    # Update existing graphical objects
    def update(_=None):
        t = int(slider.val)
        show_target, show_score = checks.get_status()

        generated_plot.set_offsets(trajectory[t])
        target_plot.set_visible(show_target)

        quiver.set_visible(show_score and t > 0)

        if show_score and t > 0:
            quiver.set_UVC(
                scores[t, :, 0],
                scores[t, :, 1]
            )

        title.set_text(f'Score field at t = {t}')
        fig.canvas.draw_idle()

    # Register callbacks
    slider.on_changed(update)
    checks.on_clicked(update)

    plt.show()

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
uv run -m 'toy-diffusion.diffusion' sample ckpt/diff.pth 3
"""
