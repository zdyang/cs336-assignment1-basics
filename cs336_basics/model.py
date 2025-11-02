from __future__ import annotations

import math

import torch
from einops import einsum, rearrange, reduce
from jaxtyping import Bool, Float, Int
from torch import Tensor, nn


class Linear(nn.Module):
    weight: Float[Tensor, "d_out d_in"]

    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        """a linear layer

        Args:
            in_features (int): input dimension
            out_features (int): output dimension
            device (optional): target device. Defaults to None.
            dtype (optional): data type. Defaults to None.
        """
        super().__init__()
        data: Tensor = torch.empty(size=(out_features, in_features), device=device, dtype=dtype)
        init_mean: float = 0.0
        init_std: float = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(
            data, mean=init_mean, std=init_std, a=init_mean - 3 * init_std, b=init_mean + 3 * init_std
        )
        self.weight = nn.Parameter(data=data)

    def forward(self, x: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


class Embeding(nn.Module):
    weight: Float[Tensor, "vocab_size d_model"]

    def __init__(self, d_model: int, vocab_size: int, device=None, dtype=None):
        """a embeding layer"""
        super().__init__()
        data = torch.empty((vocab_size, d_model), device=device, dtype=dtype)
        nn.init.trunc_normal_(data, mean=0, std=1, a=-3, b=3)
        self.weight = nn.Parameter(data=data)

    def forward(self, token_ids: Int[Tensor, " ... "]) -> Float[Tensor, "... d_model"]:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    weight: Float[Tensor, " d_model"]
    eps: float

    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """a rms norm layer

        Args:
            d_model (int): model dimension
            eps (float, optional): eps hyper parameter in RMS norm. Defaults to 1e-5.
            device (optional): target device. Defaults to None.
            dtype (optional): data type. Defaults to None.
        """
        super().__init__()
        data = torch.ones((d_model,), device=device, dtype=dtype)
        self.weight = nn.Parameter(data)
        self.eps = eps

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        x_square = x * x
        x_square_sum_root = torch.sqrt(reduce(x_square, "... d_model -> ...", "mean") + self.eps)
        result = x / rearrange(x_square_sum_root, "... -> ... 1") * rearrange(self.weight, "d_model -> 1 d_model")

        return result.to(in_dtype)


class SwiGLU(nn.Module):
    w1: Linear
    w2: Linear
    w3: Linear

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device=None,
        dtype=None,
    ):
        """a swiglu layer

        Args:
            d_model (int):  model dimension
            d_ff (int): inner dimension in feed forward
            device (optional): target device. Defaults to None.
            dtype (optional): data type. Defaults to None.
        """
        super().__init__()

        self.w1 = Linear(in_features=d_model, out_features=d_ff)
        self.w2 = Linear(in_features=d_ff, out_features=d_model)
        self.w3 = Linear(in_features=d_model, out_features=d_ff)

    def forward(self, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "... d_model"]:
        w1x = self.w1.forward(x)
        silu = w1x * torch.sigmoid(w1x)
        w3x = self.w3.forward(x)
        inner = silu * w3x
        return self.w2.forward(inner)


class RotaryPositionalEmbedding(nn.Module):
    sine_mat: Float[Tensor, "max_seq_len d_k"]
    cosine_mat: Float[Tensor, "max_seq_len d_k"]

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None):
        super().__init__()

        vec_seq = torch.empty(size=(max_seq_len,), device=device, dtype=dtype)
        for i in range(max_seq_len):
            vec_seq[i] = i
        vec_dk_base = torch.ones((d_k,), device=device, dtype=dtype) * theta
        vec_dk_exponent = torch.empty((d_k,), device=device, dtype=dtype)
        for k in range(d_k // 2):
            vec_dk_exponent[2 * k] = 2.0 * k / d_k
            vec_dk_exponent[2 * k + 1] = 2.0 * k / d_k
        vec_dk = 1.0 / torch.float_power(vec_dk_base, vec_dk_exponent)
        angle_mat: Float[Tensor, "max_seq_len d_k"] = einsum(vec_seq, vec_dk, "max_seq_len, d_k -> max_seq_len d_k")
        cosine_mat = torch.cos(angle_mat)
        sine_mat = torch.sin(angle_mat)
        self.register_buffer("cosine_mat", cosine_mat, persistent=False)
        self.register_buffer("sine_mat", sine_mat, persistent=False)

    def forward(
        self,
        x: Float[Tensor, " ... sequence_length d_k"],
        token_positions: Int[Tensor, " ... sequence_length"],
    ) -> Float[Tensor, " ... sequence_length d_k"]:
        # construct matrixs, final result is self.cosine_mat * q + self.sine_mat * q'
        dtype = x.dtype
        cos: Float[Tensor, "sequence_length d_k"] = self.cosine_mat[token_positions]
        sin: Float[Tensor, "sequence_length d_k"] = self.sine_mat[token_positions]

        x_prime: Float[Tensor, " ... sequence_length d_k"] = torch.empty_like(x)
        # all even rows (counting from 0)
        x_prime[..., ::2] = -x[..., 1::2]
        # all odd rows
        x_prime[..., 1::2] = x[..., ::2]

        return (x * cos + x_prime * sin).to(dtype=dtype)


def Softmax(x: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    max_val: Tensor = torch.max(x, dim=dim, keepdim=True).values
    x = x - max_val
    exp_x = torch.exp(x)
    exp_x_sum = torch.sum(exp_x, dim=dim, keepdim=True)
    return exp_x / exp_x_sum


def ScaledDotProductAttention(
    Q: Float[Tensor, " ... n d_k"],
    K: Float[Tensor, " ... m d_k"],
    V: Float[Tensor, " ... m d_v"],
    mask: Bool[Tensor, " ... n m"] | None = None,
) -> Float[Tensor, " ... n d_v"]:
    d_k_sqrt = math.sqrt(Q.shape[-1])
    dot_product: Float[Tensor, "... n m"] = einsum(Q, K, " ... n d_k, ... m d_k -> ... n m") / d_k_sqrt
    if mask is not None:
        dot_product = dot_product.masked_fill(~mask, -torch.inf)
    dot_product_softmax: Float[Tensor, "... n m"] = Softmax(dot_product, dim=-1)
    return einsum(dot_product_softmax, V, "... n m, ... m d_v -> ... n d_v")


class MultiHeadSelfAttention(nn.Module):
    d_model: int
    num_heads: int
    max_seq_len: int | None
    theta: float | None
    q_proj: Linear
    k_proj: Linear
    v_proj: Linear
    output_proj: Linear
    rope: RotaryPositionalEmbedding | None

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        self.rope = rope

    def forward(
        self,
        in_features: Float[Tensor, " ... sequence_length d_in"],
        token_positions: Int[Tensor, " ... sequence_length"] | None = None,
    ) -> Float[Tensor, " ... sequence_length d_out"]:
        seq_len = in_features.shape[-2]

        q: Float[Tensor, " ... head sequence_length d_kk"] = rearrange(
            self.q_proj.forward(in_features),
            "... sequence_length (head d_kk) -> ... head sequence_length d_kk",
            head=self.num_heads,
        )

        k: Float[Tensor, " ... head sequence_length d_kk"] = rearrange(
            self.k_proj.forward(in_features),
            "... sequence_length (head d_kk) -> ... head sequence_length d_kk",
            head=self.num_heads,
        )

        if (self.rope is not None) and (token_positions is not None):
            q: Float[Tensor, " ... head sequence_length d_kk"] = self.rope.forward(q, token_positions=token_positions)
            k: Float[Tensor, " ... head sequence_length d_kk"] = self.rope.forward(k, token_positions=token_positions)

        v: Float[Tensor, " ... head sequence_length d_vv"] = rearrange(
            self.v_proj.forward(in_features),
            "... sequence_length (head d_vv) -> ... head sequence_length d_vv",
            head=self.num_heads,
        )

        mask: Bool[Tensor, " sequence_length sequence_length"] = (
            torch.triu(torch.ones((seq_len, seq_len)), diagonal=1) < 0.5
        )

        attn: Float[Tensor, " ... sequence_length d_v"] = rearrange(
            ScaledDotProductAttention(q, k, v, mask),
            " ... head sequence_length d_vv -> ... sequence_length (head d_vv)",
        )

        result = self.output_proj.forward(attn)

        return result


class TransformerBlock(nn.Module):
    ln1: RMSNorm
    ln2: RMSNorm
    attn: MultiHeadSelfAttention
    ffn: SwiGLU

    def __init__(self, d_model: int, num_heads: int, d_ff: int, rope: RotaryPositionalEmbedding) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model=d_model)
        self.ln2 = RMSNorm(d_model=d_model)
        self.attn = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads, rope=rope)
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff)

    def forward(
        self,
        x: Float[Tensor, " batch sequence_length d_model"],
        token_positions: Int[Tensor, " ... sequence_length"],
    ) -> Float[Tensor, " batch sequence_length d_model"]:
        x_ffn = self.attn.forward(self.ln1.forward(x), token_positions=token_positions) + x
        return self.ffn.forward(self.ln2.forward(x_ffn)) + x_ffn


class TransformerLm(nn.Module):
    token_embeddings: Embeding
    rope: RotaryPositionalEmbedding
    layers: nn.ModuleList
    ln_final: RMSNorm
    lm_head: Linear

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: str | None,
    ) -> None:
        super().__init__()
        torch.set_default_device(device=device)
        self.token_embeddings = Embeding(vocab_size=vocab_size, d_model=d_model)
        self.rope = RotaryPositionalEmbedding(theta=rope_theta, d_k=d_model // num_heads, max_seq_len=context_length)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, rope=self.rope)
            self.layers.append(layer)
        self.ln_final = RMSNorm(d_model=d_model)
        self.lm_head = Linear(in_features=d_model, out_features=vocab_size)

    def forward(
        self, x: Float[Tensor, "batch_size sequence_length"]
    ) -> Float[Tensor, "batch_size sequence_length vocab_size"]:
        seq_len = x.shape[-1]
        token_pos = torch.arange(0, seq_len)
        x = self.token_embeddings.forward(x)
        for _, layer in enumerate(self.layers):
            x = layer.forward(x, token_pos)
        x = self.ln_final.forward(x)
        return self.lm_head.forward(x)
