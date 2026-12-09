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

import copy
from functools import partial
from types import MethodType

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict
from transformers import Qwen2Config, Qwen2ForCausalLM

from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import FSDPEngineConfig
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.models.fused_kernel import patch_forward_with_backends
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.kernel.linear_cross_entropy import linear_cross_entropy
from verl.workers.utils.losses import sft_loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_projection_and_gradients(dtype, reduction):
    torch.manual_seed(19)
    hidden = torch.randn(2, 17, 8, dtype=dtype, requires_grad=True)
    weight = torch.randn(43, 8, dtype=dtype, requires_grad=True)
    labels = torch.randint(43, (2, 17))
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual, entropy = linear_cross_entropy(hidden, weight, labels, reduction=reduction, impl_backend="torch_fp32")
    with torch.autocast("cpu", enabled=False):
        logits = F.linear(reference_hidden.float(), reference_weight.float())
        expected = -F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction=reduction)
        if reduction == "none":
            expected = expected.reshape_as(labels)
    assert entropy is None
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    # Nonuniform upstream gradients exercise per-token masking, not just a mean.
    multiplier = torch.linspace(0, 2, actual.numel()).reshape_as(actual) if reduction == "none" else 1.0
    (actual * multiplier).sum().backward()
    (expected * multiplier).sum().backward()
    for observed, reference in [(hidden.grad, reference_hidden.grad), (weight.grad, reference_weight.grad)]:
        torch.testing.assert_close(observed, reference, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize(
    "option",
    [
        {"temperature": 0.5},
        {"softcap": 5.0},
        {"bias": torch.zeros(13)},
        {"dist_process_group": object()},
    ],
)
def test_unsupported_head_options(option):
    with pytest.raises(NotImplementedError, match="torch_fp32"):
        linear_cross_entropy(
            torch.ones(2, 4), torch.ones(13, 4), torch.zeros(2, dtype=torch.long), impl_backend="torch_fp32", **option
        )


def test_missing_torch_api(monkeypatch):
    monkeypatch.delattr(F, "linear_cross_entropy")
    with pytest.raises(RuntimeError, match="PyTorch 2.14"):
        linear_cross_entropy(
            torch.ones(2, 4), torch.ones(13, 4), torch.zeros(2, dtype=torch.long), impl_backend="torch_fp32"
        )


def make_engine(module, autocast_dtype=torch.float32):
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.engine_config = FSDPEngineConfig(strategy="fsdp2")
    engine.ulysses_sequence_parallel_size = 1
    engine.use_ulysses_sp = False
    engine.ulysses_device_mesh = None
    engine.pad_to_length = False
    engine.pad_to_length_bucket = 1024
    engine.pass_packed_cu_seqlens = False
    engine._autocast_dtype = autocast_dtype
    engine.module = module
    return engine


def make_batch(*, fused, empty=False, entropy=False):
    def jagged(rows):
        return torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)

    batch = TensorDict(
        {
            "input_ids": jagged([[1, 3, 4, 5], [2, 7, 8], [13]]),
            "position_ids": jagged([[0, 1, 2, 3], [0, 1, 2], [0]]),
            "loss_mask": jagged(
                [[0.0] * 4, [0.0] * 3, [0.0]] if empty else [[0.0, 0.5, 1.0, 1.0], [0.0, 2.0, 1.0], [0.0]]
            ),
        },
        batch_size=[3],
    )
    tu.assign_non_tensor(
        batch, temperature=1.0, batch_num_tokens=23, dp_size=2, use_fused_kernels=fused, calculate_entropy=entropy
    )
    return batch


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("forward_only", [False, True])
@pytest.mark.parametrize("autocast_dtype", [torch.float32, torch.bfloat16])
def test_packed_engine_loss_and_gradients(monkeypatch, empty, forward_only, autocast_dtype):
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(transformer_impl, "get_device_name", lambda: "cpu")
    torch.manual_seed(19)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    config._attn_implementation = "sdpa"
    ordinary = Qwen2ForCausalLM(config)
    fused = copy.deepcopy(ordinary)

    # The reference keeps the backbone's autocast policy and explicitly
    # projects rounded head operands in FP32, as required by this backend.
    # Qwen2's ordinary BF16 head has a different numerical contract.
    def reference_head(head, hidden):
        operand_dtype = autocast_dtype if autocast_dtype != torch.float32 else head.weight.dtype
        with torch.autocast("cpu", enabled=False):
            return F.linear(hidden.to(operand_dtype).float(), head.weight.to(operand_dtype).float())

    ordinary.lm_head.forward = MethodType(reference_head, ordinary.lm_head)
    patch_forward_with_backends(fused, use_fused_kernels=True, fused_kernels_backend="torch_fp32")
    context = torch.no_grad() if forward_only else torch.enable_grad()
    with context:
        expected, _ = make_engine(ordinary, autocast_dtype).forward_step(
            make_batch(fused=False, empty=empty), partial(sft_loss, config=None), forward_only=forward_only
        )
        actual, output = make_engine(fused, autocast_dtype).forward_step(
            make_batch(fused=True, empty=empty), partial(sft_loss, config=None), forward_only=forward_only
        )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert set(output["model_output"]) == {"log_probs"}
    if not forward_only:
        expected.backward()
        actual.backward()
        for (_, observed), (_, reference) in zip(fused.named_parameters(), ordinary.named_parameters(), strict=True):
            torch.testing.assert_close(observed.grad, reference.grad, atol=2e-6, rtol=2e-6)
    with pytest.raises(NotImplementedError, match="does not provide entropy"):
        make_engine(fused, autocast_dtype).forward_step(
            make_batch(fused=True, entropy=True), partial(sft_loss, config=None), forward_only=forward_only
        )
