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

# Training loop
def train(model, data, classes):
    optimizer = torch.optim.Adam(model.parameters())
    mse = torch.nn.MSELoss()
    model = model.to(device)
    data = data.to(device)
    classes = classes.to(torch.long).to(device)

    losses = []
    for i in range(training_steps):
        optimizer.zero_grad()
        idx = torch.randint(0, data.shape[0], (B,))  # (B, )
        im = data[idx]  # (B, 2), x0
        y = torch.where(torch.rand(B, device=device) < 0.1, num_classes, classes[idx])  # (B, )

        t = torch.rand((B, ), device=device)**2
        eps = torch.randn_like(im).to(device)  # (B, 2)
        xt = (1-t[:, None]) * im + t[:, None] * eps

        v_hat_cond = model(xt, t*100, y)
        v_hat_unco = model(xt, t*100, torch.tensor(num_classes, device=device))
        
        loss = mse(eps - im, gamma * v_hat_cond + (1-gamma) * v_hat_unco)
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if i % 5000 == 0:
            print(f'Step {i}: recent loss = {sum(losses[-5000:]) / 5000 if len(losses) > 5000 else losses[-1]}')
    
    torch.save(model.state_dict(), save_path / f'flow{time.strftime("%Y%m%d_%H%M%S")}.pth')
    return losses

def sample(model, data, y: int, samples: int = 300):
    ### Start sampling
    x = torch.randn((samples, 2))
    trajectory = torch.empty([flow_steps+1, samples, 2])
    trajectory[flow_steps] = x
    y = torch.tensor(y)

    with torch.no_grad():
        for i in range(flow_steps, 0, -1):
            t = torch.full((samples, ), i / flow_steps)
            out = gamma * model(x, t, y) + (1-gamma) * model(x, t, torch.tensor(num_classes))
            x = x - (1 / flow_steps) * out
            trajectory[i-1] = x
            
    ### Display work
    trajectory = trajectory.detach().float().cpu().numpy()
    target = data.detach().float().cpu().numpy()
    visualize(model, lambda v, t: -v, trajectory, target, flow_steps, y)

def v_star(x_t, t, y):  # t is a float
    assert (t[0] == t).all()
    t = t[0]
    pts = data if y == num_classes else data[classes == y]
    d2 = ((x_t[:, None, :] - (1 - t) * pts[None]) ** 2).sum(-1)
    w = torch.softmax(-d2 / (2 * t**2), dim=1)
    return (x_t - w @ pts) / t
    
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
            sample(v_star, data, y)

"""
uv run -m 'toy-diffusion.flow' train
uv run -m 'toy-diffusion.flow' sample ckpt/diff.pth 0
"""
