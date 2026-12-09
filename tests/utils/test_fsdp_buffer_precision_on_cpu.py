# Copyright 2026 Amazon.com, Inc. or its affiliates.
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

import pytest
import torch
from torch import nn

from verl.workers.engine.fsdp.utils.fsdp_utils import cast_module_to_dtype_keeping_fp32_modules


@pytest.mark.parametrize("declared_keep", [False, True])
def test_fp32_buffer_policy_does_not_round_through_parameter_dtype(declared_keep):
    model = nn.Linear(2, 2, bias=False)
    if declared_keep:
        model._keep_in_fp32_modules_strict = ["sensitive"]
    model.register_buffer("inv_freq", torch.tensor([0.01001, 0.000101]), persistent=False)
    model.register_buffer("sensitive", torch.tensor([0.1001]))
    model.register_buffer("positions", torch.tensor([0, 1]))
    original = {name: value.clone() for name, value in model.named_buffers()}

    cast_module_to_dtype_keeping_fp32_modules(model, torch.bfloat16, buffer_dtype=torch.float32)

    assert model.weight.dtype == torch.bfloat16
    for name, value in model.named_buffers():
        assert value.dtype == original[name].dtype
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


def test_explicit_bf16_buffer_policy_retains_strict_fp32_exception():
    model = nn.Linear(2, 2, bias=False)
    model._keep_in_fp32_modules_strict = ["sensitive"]
    model.register_buffer("ordinary", torch.tensor([0.01001]))
    model.register_buffer("sensitive", torch.tensor([0.1001]))
    original = model.sensitive.clone()

    cast_module_to_dtype_keeping_fp32_modules(model, torch.bfloat16, buffer_dtype=torch.bfloat16)

    assert model.ordinary.dtype == torch.bfloat16
    assert model.sensitive.dtype == torch.float32
    torch.testing.assert_close(model.sensitive, original, rtol=0, atol=0)
