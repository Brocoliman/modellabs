import torch
import math

# class 0: spiral
thetas = torch.sqrt(torch.linspace(5, 205, 200, dtype=torch.float32))
radii = (2 + thetas)/10
spiral = torch.stack([torch.cos(thetas), torch.sin(thetas)], dim=1) * radii[:, None]

# class 1: hyperbola
s = torch.linspace(-math.log(2), math.log(2), 200)
hyp = torch.stack([torch.exp(s), torch.exp(-s)], dim=1)

# class 2: circle
thetas2 = torch.linspace(0, 2*math.pi, 200, dtype=torch.float32)
circle = torch.stack([0.2*torch.cos(thetas2)-1, 0.2*torch.sin(thetas2)+1], dim=1)

### collect classes
data_classes = [spiral, hyp, circle]
classes = torch.empty([0,])
for i, y in enumerate(data_classes):
    classes = torch.cat([classes, torch.ones([y.shape[0]])*i])
data = torch.cat([spiral, hyp, circle], dim=0)
data_mean, data_std = data.mean(0), data.std()
data = (data - data_mean) / data_std