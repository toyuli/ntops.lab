import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

def arrangement(x, residual, gamma, beta, out, hidden):
    gamma = gamma[None, :].expand((x.shape[0], -1))
    beta = beta[None, :].expand((x.shape[0], -1))
    return x.tile((1, hidden.value)), residual.tile((1, hidden.value)), gamma.tile((1, hidden.value)), beta.tile((1, hidden.value)), out.tile((1, hidden.value)), hidden

def application(x, residual, gamma, beta, out, hidden):
    y = x + residual
    mean = ntl.sum(y, axis=1) / hidden
    centered = y - mean[:, None]
    var = ntl.sum(centered * centered, axis=1) / hidden
    value = centered * ntl.rsqrt(var[:, None] + 1.0e-5) * gamma + beta
    out = ntl.where(value > 0.5, value - 0.5, ntl.where(value < -0.5, value + 0.5, 0.0))

@functools.cache
def _kernel(hidden):
    _num_warps = 1 if hidden <= 64 else 4
    # 窄行单 warp：tile 是 (1, N) 的窄行时，Triton 默认 num_warps=4（128 线程）会浪费在极窄的行上；
    # max_num_configs=1 又关掉了自动调参，无法自行纠正。行宽 <= 64 时固定 1 个 warp，
    # 更宽的行保持默认值 4（无损回退）。行宽由 _kernel 的编译期实参给出。
    hidden_tensor = Tensor(0, constexpr=True, value=hidden, name="hidden")
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(2), Tensor(1), Tensor(1), Tensor(2), hidden_tensor),
        kernel_name=f"ntops_lab_add_layer_norm_softshrink_h{hidden}", max_num_configs=1, num_warps=_num_warps,
    )

def run(*inputs):
    x, residual, gamma, beta = inputs
    out = torch.empty_like(x)
    hidden = x.shape[-1]
    _kernel(hidden)(x, residual, gamma, beta, out, hidden)
    return out
