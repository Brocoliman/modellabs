import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, *, num_classes, D, n_blocks=3):
        super().__init__()
        self.D = D
        self.inp = nn.Linear(2, self.D)
        self.blocks = nn.ModuleList([nn.Linear(self.D, self.D) for _ in range(n_blocks)])
        self.film = nn.ModuleList([nn.Linear(self.D, 2 * self.D) for _ in range(n_blocks)])
        self.out = nn.Linear(self.D, 2)
        self.t_mlp = nn.Sequential(nn.Linear(self.D, self.D), nn.SiLU(), nn.Linear(self.D, self.D))
        self.y_emb = nn.Embedding(num_classes + 1, self.D)     # last index = null

    def forward(self, x, t, y):
        c = F.silu(self.t_mlp(self.time_embedding(t)) + self.y_emb(y))   # one conditioning vector
        h = F.silu(self.inp(x))
        for lin, film in zip(self.blocks, self.film):
            scale, shift = film(c).chunk(2, dim=-1)
            h = h + F.silu(lin(h) * (1 + scale) + shift)    # FiLM inside a residual block
        return self.out(h)
    
    def time_embedding(self, t):  # I just did a whatever code from somethign I had previously, I am not good at making position/time embeddings
        factor = 10000 ** ((torch.arange(self.D//2, device=t.device) / (self.D // 2)))
        t_emb = t[:, None].repeat(1, self.D // 2) / factor
        t_emb = torch.cat([torch.sin(t_emb), torch.cos(t_emb)], dim=-1)
        return t_emb