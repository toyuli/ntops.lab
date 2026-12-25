import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@functools.cache
def _kernel(classes):
    _num_warps = 1 if classes <= 64 else 4
    # 窄行单 warp：tile 是 (1, N) 的窄行时，Triton 默认 num_warps=4（128 线程）会浪费在极窄的行上；
    # max_num_configs=1 又关掉了自动调参，无法自行纠正。行宽 <= 64 时固定 1 个 warp，
    # 更宽的行保持默认值 4（无损回退）。行宽由 _kernel 的编译期实参给出。
    def arrangement(x_for_logsumexp, x_for_gather, target_ids, class_ids, out):
        return x_for_logsumexp.tile((1, classes)), x_for_gather.tile((1, classes)), target_ids.tile((1, classes)), class_ids.tile((1, classes)), out.tile((1,))

    def application(x_for_logsumexp, x_for_gather, target_ids, class_ids, out):
        maximum = ntl.max(x_for_logsumexp, axis=1)
        log_z = maximum + ntl.log(ntl.sum(ntl.exp(x_for_logsumexp - maximum[:, None]), axis=1))
        selected = ntl.sum(ntl.where(target_ids == class_ids, x_for_gather, 0.0), axis=1)
        out = log_z - selected

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2, other=float("-inf")), Tensor(2), Tensor(2), Tensor(2), Tensor(1)),
        kernel_name=f"ntops_lab_cross_entropy_c{classes}",
        max_num_configs=1, num_warps=_num_warps,
    )


def run(*inputs):
    x, target = inputs
    classes = x.shape[1]
    target_ids = target.view(-1, 1).repeat(1, classes)
    class_ids = torch.arange(classes, device=target.device, dtype=target.dtype).view(1, classes).repeat(x.shape[0], 1)
    out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
    _kernel(classes)(x, x, target_ids, class_ids, out)
    return out
