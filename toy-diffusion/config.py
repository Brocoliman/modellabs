# config.py: all of these settings apply for both training and sampling
import torch
from pathlib import Path
HERE = Path(__file__).resolve().parent

# method agnostic
num_classes = 3
gamma = 3  # guidance coefficient
training_steps = 100000
B = 128
D = 256
device = torch.device('mps')
save_path = HERE / 'ckpt'

# diffusion
T = 100
