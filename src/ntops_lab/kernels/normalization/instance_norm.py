import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


def arrangement(x, out, dim):
    return x.tile((1, 1, dim.value)), out.tile((1, 1, dim.value)), dim


def application(x, out, dim):
    mean = ntl.sum(x, axis=2) / dim
    mean_square = ntl.sum(x * x, axis=2) / dim
    var = mean_square - mean * mean
    out = (x - mean[:, :, None]) * ntl.rsqrt(var[:, :, None] + 1.0e-5)


@functools.cache
def _kernel(dim):
    _num_warps = 1 if dim <= 64 else 4
    # 窄行单 warp：tile 是 (1, N) 的窄行时，Triton 默认 num_warps=4（128 线程）会浪费在极窄的行上；
    # max_num_configs=1 又关掉了自动调参，无法自行纠正。行宽 <= 64 时固定 1 个 warp，
    # 更宽的行保持默认值 4（无损回退）。行宽由 _kernel 的编译期实参给出。
    dim_tensor = Tensor(0, constexpr=True, value=dim, name="dim")
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(3), Tensor(3), dim_tensor),
        kernel_name=f"ntops_lab_instance_norm_d{dim}",
        max_num_configs=1, num_warps=_num_warps,
    )


def run(*inputs):
    x, = inputs
    out = torch.empty_like(x)
    dim = x.shape[-1]
    _kernel(dim)(x, out, dim)
    return out
