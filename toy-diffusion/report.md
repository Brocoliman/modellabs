# Notes from toy diffusion

Issues encountered through this and resolutions.
Point 1: 
- **Input and target scaling**: Data needs to be at the same variance as the diffusion (unit variance), especially for diffusion

Point 2: Time conditioning
- **Spectral bias** -> solved with training 100k steps instead of 10k steps
- For low-dimension inputs, it's better to do with fourier inputs
- In general: 
    - when you need to pass in a single continuous scalar that is very important (in this case, t) you would be applying sinusoidal embeddings onto it first
    - If you just pass in t, then the neural network varies linearly wrt t, but this is incorrect as the score field (thus noise) clearly is nonlinear wrt t, it has to sharply guide towards the target at low t

Point 3: What loss curve *cannot* reflect:
1. Loss floor makes it look like a plateau
2. When the improvement mostly comes from small values of t (so when almost denoised), but it gets averaged over t
3. Noise (your improvement is smaller than batch noise)