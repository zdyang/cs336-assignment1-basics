from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from typing import Any, overload

import torch
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor
from torch.nn import Parameter


def CrossEntropy(
    inputs: Float[Tensor, "... sequence_length vocab_size"], targets: Int[Tensor, "... sequence_length"]
) -> Float[Tensor, ""]:
    max_val: Tensor = torch.max(inputs, dim=-1, keepdim=True).values
    x: Float[Tensor, "... sequence_length vocab_size"] = inputs - max_val
    indexs: Float[Tensor, "... sequence_length 1"] = rearrange(targets, "... -> ... 1")
    logits: Float[Tensor, "... sequence_length"] = rearrange(torch.gather(x, dim=-1, index=indexs), "... 1 -> ...")
    logsumexp: Float[Tensor, "... sequence_length"] = torch.logsumexp(x, dim=-1)

    return torch.mean(logsumexp - logits)


class AdmaW(torch.optim.Optimizer):
    def __init__(
        self, params: Iterator[Parameter], lr: float, weight_decay: float, betas: tuple[float, float], eps: float = 1e-8
    ) -> None:
        defaults: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay, "betas": betas, "eps": eps}
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = ...) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 1)
                grad: torch.Tensor = p.grad.data
                m: torch.Tensor = state.get("m", torch.zeros_like(grad))
                v: torch.Tensor = state.get("v", torch.zeros_like(grad))

                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * (grad * grad)
                alpha = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)
                p.data -= alpha * m / (torch.sqrt(v) + eps)
                p.data -= lr * weight_decay * p.data

                state["t"] = t + 1
                state["m"] = m
                state["v"] = v
        return loss


def CosineLearningRate(
    it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int
):
    if it < warmup_iters:
        return it * max_learning_rate / warmup_iters
    if it <= cosine_cycle_iters:
        cosine = math.cos(float(it - warmup_iters) / float(cosine_cycle_iters - warmup_iters) * math.pi)
        return min_learning_rate + (1 + cosine) / 2 * (max_learning_rate - min_learning_rate)
    return min_learning_rate


def GradientClipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    eps = 1e-6
    l2_norm: Tensor = torch.zeros(size=(1,), dtype=torch.float32)

    for p in parameters:
        if p.grad is not None:
            squared = p.grad * p.grad
            l2_norm += torch.sum(squared)
    l2_norm = torch.sqrt(l2_norm)

    if l2_norm > max_l2_norm:
        factor = max_l2_norm / (l2_norm + eps)
        print(f"factor: {factor}")
        for p in parameters:
            if p.grad is not None:
                p.grad = p.grad * factor
