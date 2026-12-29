# Notes from toy diffusion

Issues encountered through this and resolutions.
Point 1: 
- **Input and target scaling**: Data needs to be at the same variance as the diffusion (unit variance), especially for diffusion

Point 2:
- **Spectral bias** -> solved with training 100k steps instead of 10k steps
- For low-dimension inputs, it's better to do with fourier transform

Point 3: What loss curve *cannot* reflect:
1. Loss floor makes it look like a plateau
2. When the improvement mostly comes from small values of t (so when almost denoised), but it gets averaged over t
3. Noise (your improvement is smaller than batch noise)