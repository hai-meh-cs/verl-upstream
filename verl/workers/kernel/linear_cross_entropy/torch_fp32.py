# Copyright 2026 Amazon.com Inc and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Opt-in FP32 head computation using PyTorch's chunked cross-entropy."""

import torch
import torch.nn.functional as F


def linear_cross_entropy(
    hidden, weight, labels, temperature=1.0, reduction="none", dist_process_group=None, bias=None, softcap=None
):
    if not hasattr(F, "linear_cross_entropy") or not hasattr(torch.nn, "LinearCrossEntropyOptions"):
        raise RuntimeError("The 'torch_fp32' backend requires PyTorch 2.14+ linear_cross_entropy.")
    if dist_process_group is not None:
        raise NotImplementedError("The 'torch_fp32' backend does not support vocabulary tensor parallelism.")
    if bias is not None or softcap is not None or temperature != 1.0:
        raise NotImplementedError("The 'torch_fp32' backend requires unit temperature, no bias and no softcap.")
    if hidden.device.type not in ("cpu", "cuda"):
        raise NotImplementedError("The 'torch_fp32' backend supports CPU and CUDA only.")
    if labels.numel() != hidden.numel() // hidden.shape[-1]:
        raise ValueError("The 'torch_fp32' backend only supports one label per token.")
    if labels.dtype not in (torch.int32, torch.int64):
        raise TypeError("The 'torch_fp32' backend requires integer labels.")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("The 'torch_fp32' backend requires reduction='none', 'sum', or 'mean'.")

    # The head entry point has already applied its input/weight dtype policy.
    # Disable autocast here so GEMM and dlogits retain FP32, including backward.
    # Operands and accumulation are both FP32; compact avoids an extra
    # weight-sized accumulator without lowering the accumulation precision.
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        loss = F.linear_cross_entropy(
            hidden.reshape(-1, hidden.shape[-1]).float(),
            weight.float(),
            labels.reshape(-1).long(),
            reduction=reduction,
            options=torch.nn.LinearCrossEntropyOptions(acc_policy="compact", acc_dtype=torch.float32),
        )
    log_probs = -loss.reshape(labels.shape) if reduction == "none" else -loss
    return log_probs, None
