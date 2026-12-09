import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelSpec


class Qwen3(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        self.vocab_size = self.spec.vocab_size
        self.d_model = self.spec.d_model
        self.d_head = self.spec.d_head
        self.n_layers = self.spec.n_layers
        self.n_groups = self.spec.n_groups
        self.rope_base = self.spec.rope_base
        self.max_tokens = self.spec.max_tokens
        
        # Layers
        self.embedding = nn.Embedding(self.vocab_size, self.d_model) # d_model x V
        self.blocks = nn.ModuleList([
            TransformerBlock(self.spec) for _ in range(self.n_layers)
        ])
        self.norm = nn.RMSNorm([self.d_model], eps=1e-6)
        self.unembedding = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.unembedding.weight = self.embedding.weight  # for Qwen they share
        
        # RoPE
        freq = self.rope_base ** (torch.arange(0, self.d_head, 2) / self.d_head)  # 0, 2, 4, ..., d_head
        angles = torch.outer(torch.arange(0, self.max_tokens), 1.0/freq)  # (T, d_head/2)
        angles = torch.cat([angles, angles], dim=1)  # (T, d_head)
        self.register_buffer("rope_cos", torch.cos(angles), persistent=False)
        self.register_buffer("rope_sin", torch.sin(angles), persistent=False)
    
    ##### Layer 0: architecture-level
    def forward(self, token_ids, *, use_cache: bool = True, T_pad = None, 
                T_max: int = None, T_cached: int = 0, T_logits_from: int = 0,
                K_cache = None, V_cache = None): # (B, T) -> (B, T-T_logits_from)
        """Forward propagation of Qwen3 architecture
                
        Requires:
            token_ids: (B, T)
                batch of token id stream, including padding
            use_cache: 
                whether to use the KV cache; if yes, the K_cache and V_cache will be created and maintained
            T_pad: (B, ) long
                number of left pad tokens on row b
            T_max: int
                more specifically, T_out_max; used for allocating fixed size cache
            T_cached: int
                how many tokens are in the KV cache right now; used as right pointer for KV cache slice
            T_logits_from: int
                only return logits from token index T_logits_from onwards
            K/V_cache: (n_layers, B, n_groups, T_max, d_head)
                the cache is updated in place by GQA.forward(), new K/V are added onto [:, :, token indices, embeddings] 
    
        Returns:
            logits: (B, T, V)
            K/V_cache: (n_layers, B, n_groups, T_max, d_head)
                updated in place with new K/V
        """
        # Precisions
        dev = token_ids.device.type
        cache_dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else self.spec.dtype
        
        # Embed
        x = self.embedding(token_ids)  # (B, T, d_model)
        B, T, _ = x.shape
        
        # Need updated cache; if not use cache, then keep it passed as None
        # (n_layers, B, n_groups, T_max, d_head)
        if K_cache is None and use_cache: K_cache = torch.empty([self.n_layers, B, self.n_groups, T_max,self.d_head], dtype=cache_dtype, device=x.device)
        if V_cache is None and use_cache: V_cache = torch.empty([self.n_layers, B, self.n_groups, T_max,self.d_head], dtype=cache_dtype, device=x.device)
        
        # Generate mask of (B, 1, T, T_cached+T)
        # For explanation, please see /reasoninglab/learning_demos/masks.ipynb 
        # mask here is 'may attend'
        T_pad = torch.zeros([B], dtype=torch.long, device=x.device) if T_pad is None else T_pad
        tri = torch.ones([B, 1, T, T], dtype=torch.bool, device=x.device).tril() # lower triangular region
        fill = torch.ones([B, 1, T, T_cached], dtype=torch.bool, device=x.device) # rectangular region
        mask = torch.cat([fill, tri], dim=-1)
        t_idx = torch.arange(T_cached+T, device=x.device).unsqueeze(0).repeat(T, 1)[None, None, :]  # (1, 1, T, T_cached+T)
        padding_ends = T_pad[:, None, None, None]  # (B, 1, 1, 1)
        mask[t_idx < padding_ends] = 0  # set first T_pad[b] columns to 0
        mask.diagonal(offset=T_cached, dim1=-2, dim2=-1).fill_(1)  # set diagonals back to 1
        
        # (B, n_groups, T_max, d_head)
        # Propagate through blocks
        for i, block in enumerate(self.blocks):
            if use_cache:
                x = block(x, rope_cos=self.rope_cos, rope_sin=self.rope_sin, 
                    mask=mask, T_pad=T_pad, T_cached=T_cached, K_cache=K_cache[i], V_cache=V_cache[i])
            else:
                x = block(x, rope_cos=self.rope_cos, rope_sin=self.rope_sin, mask=mask, T_pad=T_pad)
        x = x[:, T_logits_from:] # (B, T-T_logits_from = usually T_right, d_model)
        x = self.norm(x) 
        logits = self.unembedding(x) # (B, T, V)
        return logits, K_cache, V_cache


class TransformerBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        
        # Layers
        self.norm1 = nn.RMSNorm([self.spec.d_model], eps=1e-6)
        self.gqa = GQA(spec)
        self.norm2 = nn.RMSNorm([self.spec.d_model], eps=1e-6)
        self.fcn1 = nn.Linear(self.spec.d_model, self.spec.d_linear, bias=False)
        self.fcn2 = nn.Linear(self.spec.d_model, self.spec.d_linear, bias=False)
        self.fcn3 = nn.Linear(self.spec.d_linear, self.spec.d_model, bias=False)
    
    def forward(self, x, *, rope_cos, rope_sin, mask=None,
                T_pad, T_cached: int = 0, K_cache=None, V_cache=None):  # (B, T, d_model)
        #if cache is not None: assert type(cache) == tuple or type(cache) == list, (cache, type(cache))
        pre_block = x
        x = self.norm1(x)
        x = self.gqa(x, mask=mask, rope_cos=rope_cos, rope_sin=rope_sin, 
                T_pad=T_pad, T_cached=T_cached, K_cache=K_cache, V_cache=V_cache)
        x = x + pre_block
        x_rms2 = self.norm2(x)
        x = self.fcn3(F.silu(self.fcn1(x_rms2)) * self.fcn2(x_rms2)) + x
        return x
    
    
class GQA(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.d_model = self.spec.d_model
        self.d_head = self.spec.d_head
        self.n_heads = self.spec.n_heads
        self.n_groups = self.spec.n_groups
        self.group_size = self.spec.group_size
        
        # Matrices and mixing layers and norms
        self.Wq = nn.Linear(self.d_model, self.d_head * self.n_heads, bias=False)
        self.Wk = nn.Linear(self.d_model, self.d_head * self.n_groups, bias=False)
        self.Wv = nn.Linear(self.d_model, self.d_head * self.n_groups, bias=False)
        self.Wo = nn.Linear(self.d_head * self.n_heads, self.d_model, bias=False)
        self.qnorm = nn.RMSNorm(self.d_head, eps=1e-6)
        self.knorm = nn.RMSNorm(self.d_head, eps=1e-6)
    
    def _rotate(self, x, *, rope_sin, rope_cos, pos):  # (B, n_heads, T, d_head)
        """Apply RoPE
                    
        Requires:
            x: (B, n_heads, T, d_head)
                the query or key in question
            rope_sin/rope_cos: (tokens, d_head)
            pos: (B, T)
                pos[b, t] = T_cached + t - T_pad[b] is the position used for token (b, t)
    
        Returns:
            out: (B, n_heads, T, d_head)
                like x
        """
        x1, x2 = x[..., :self.d_head//2], x[..., self.d_head//2:]
        x90 = torch.cat([-x2, x1], dim=-1)
        out = x * rope_cos[pos].unsqueeze(1) + x90 * rope_sin[pos].unsqueeze(1)
        return out
        
    def forward(self, x, *, rope_cos, rope_sin, mask, T_pad, T_cached: int = 0, K_cache=None, V_cache=None):  # (B, T, d_model) -> (B, T, d_model)
        B, T, _ = x.shape
        
        Q = self.Wq(x)  # (B, T, d_head * n_heads)
        K = self.Wk(x)  # (B, T, d_head * n_groups)
        V = self.Wv(x)  # (B, T, d_head * n_groups)
        
        # Q   -> (B, T, n_heads, d_head)  -> (B, n_heads, T, d_head)
        # K,V -> (B, T, n_groups, d_head) -> (B, n_groups, T, d_head)
        Q = Q.view(B, T, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        K = K.view(B, T, self.n_groups, self.d_head).permute(0, 2, 1, 3)
        V = V.view(B, T, self.n_groups, self.d_head).permute(0, 2, 1, 3)
        
        # QK Norm
        Q = self.qnorm(Q.float())
        K = self.knorm(K.float())
        
        # RoPE
        t_idx = torch.arange(T, dtype=torch.long, device=x.device)[None, :]  # (1, T)
        paddings = (T_cached-T_pad).unsqueeze(1)  # (B, 1)
        pos = t_idx + paddings
        Q = self._rotate(Q, rope_cos=rope_cos, rope_sin=rope_sin, pos=pos)
        K = self._rotate(K, rope_cos=rope_cos, rope_sin=rope_sin, pos=pos)
        
        # Cache
        # (B, n_groups, T_max, d_head)
        assert (K_cache is not None) == (V_cache is not None), f"{K_cache} and {V_cache}"
        use_cache = K_cache is not None
        if use_cache: 
            K_cache[:, :, T_cached:T_cached+T] = K
            V_cache[:, :, T_cached:T_cached+T] = V
        
        # Attention
        # (B, n_heads, T_max, d_head)
        if use_cache:
            A = F.scaled_dot_product_attention(
                Q, K_cache[:, :, :T_cached+T], V_cache[:, :, :T_cached+T], mask, enable_gqa=True)
        else:
             A = F.scaled_dot_product_attention(Q, K, V, mask, enable_gqa=True) 
        
        # Mix the heads
        A = A.permute(0, 2, 1, 3)   # (B, T, n_heads, d_head)
        A = A.reshape(B, T, -1)     # (B, T, n_heads * d_head) not view because permute removed contiguity
        A = self.Wo(A)              # (B, T, d_model)
        
        return A
