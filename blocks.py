import torch
import torch.nn as nn
import torch.nn.functional as F


class RoPE(nn.Module):
    def __init__(self, d_model, block_size):
        super().__init__()
        assert d_model % 2 == 0

        self.d_model = d_model
        self.block_size = block_size

        half_dim = d_model // 2
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim)
        ).unsqueeze(0)  # 1, k // 2

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        angles = self._get_angles(block_size)  # block_size, k //2

        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x):
        b, h, T, k = x.shape
        assert k % 2 == 0, f"Expected even embedding dim, got {k}"
        x_reshaped = x.view(b, h, T, k // 2, 2)
        x1 = x_reshaped[..., 0]
        x2 = x_reshaped[..., 1]
        if T <= self.block_size:
            cos = self.cos[:T].unsqueeze(0).unsqueeze(0)
            sin = self.sin[:T].unsqueeze(0).unsqueeze(0)
        else:
            cos, sin = self._recompute_cossin(T, x.device)

        rotated = torch.stack([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], dim=-1)
        return rotated.reshape(b, h, T, k)

    def _get_angles(self, N, device=None):
        positions = torch.arange(N, dtype=torch.float32, device=device).unsqueeze(1)
        # N, 1
        return positions @ self.inv_freq  # N, k //2

    def _recompute_cossin(self, N, device=None):
        angles = self._get_angles(N, device)
        return torch.cos(angles), torch.sin(angles)


class GQARope(nn.Module):
    def __init__(self, k, heads=16, groups=2, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.groups = groups
        self.head_dim = k // heads

        self.q = nn.Linear(k, k, bias=False)
        self.kv = nn.Linear(k, 2 * k // groups, bias=False)

        self.unify_heads = nn.Linear(k, k)

        self.dropout_p = dropout

    def forward(self, x, context=None, rope=None, is_causal=True):
        b, T, k = x.shape
        h, groups = self.heads, self.groups
        hg = h // groups  # kv_heads = h / g
        kh = k // h  # head_dim = k / h

        # Q: b, T, k
        # K, V: b, T, k/g
        Q = self.q(x)
        if context is None:
            context = x
        K, V = torch.split(self.kv(context), [k // groups, k // groups], dim=-1)

        # Q: b, h, T, k/h
        Q = Q.view(b, T, h, kh).transpose(1, 2)
        # K, V: b, h/g, T, k/h
        K = K.reshape(b, T, hg, kh).transpose(1, 2).repeat_interleave(groups, dim=1)
        V = V.reshape(b, T, hg, kh).transpose(1, 2).repeat_interleave(groups, dim=1)

        # Q: b, h, T, k/h
        # K: b, h/g, T, k/h (Applied efficiently to fewer heads)
        if rope is not None:
            Q, K = rope(Q), rope(K)

        # Implicit broadcasting: K/V (h/g heads) match Q (h heads)
        out = F.scaled_dot_product_attention(
            Q,
            K,
            V,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
        )

        # out: b, T, k
        out = out.transpose(1, 2).reshape(b, T, k)
        return self.unify_heads(out)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        # x: (..., dim)
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps)


class SwiGLU(nn.Module):
    def forward(self, x):
        # x: (..., 2 * d)
        x1, x2 = x.chunk(2, dim=-1)
        return F.silu(x2) * x1


class TinyAttentionBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: int = 4, heads: int = 2):
        super().__init__()
        inner_dim = dim * hidden_mult
        self.norm1 = RMSNorm(dim)
        self.rope = RoPE(dim // heads, 200)
        self.fc1 = GQARope(dim, heads=heads, groups=1)
        self.norm2 = RMSNorm(dim)
        self.fc2 = nn.Sequential(
            nn.Linear(dim, 2 * inner_dim, bias=False),
            SwiGLU(),
            nn.Linear(inner_dim, dim, bias=False),
        )

    def forward(self, x):
        h = self.norm1(x + self.fc1(x, rope=self.rope))
        out = self.norm2(h + self.fc2(h))
        return out


class TinyMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: int = 4):
        super().__init__()
        inner_dim = dim * hidden_mult
        self.norm1 = RMSNorm(dim)
        self.fc1 = nn.Sequential(
            nn.Linear(dim, 2 * inner_dim, bias=False),
            SwiGLU(),
            nn.Linear(inner_dim, dim, bias=False),
        )
        self.norm2 = RMSNorm(dim)
        self.fc2 = nn.Sequential(
            nn.Linear(dim, 2 * inner_dim, bias=False),
            SwiGLU(),
            nn.Linear(inner_dim, dim, bias=False),
        )

    def forward(self, x):
        h = self.norm1(x + self.fc1(x))
        out = self.norm2(h + self.fc2(h))
        return out


class ReasoningNet(nn.Module):
    def __init__(self, dim: int, depth: int = 2, hidden_mult: int = 4):
        super().__init__()
        self.layers = nn.ModuleList(
            [TinyAttentionBlock(dim, hidden_mult=hidden_mult) for _ in range(depth)]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
