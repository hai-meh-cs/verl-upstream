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

"""Loss-only SFT semantics; distributed construction is covered by the integration fixture."""

import copy
import inspect
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config import FSDPEngineConfig
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.utils.losses import sft_loss


def _case():
    """Build a forward-only test fixture, without claiming FSDP construction coverage."""
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.engine_config = FSDPEngineConfig(strategy="fsdp2", use_model_sft_loss=True)
    engine.ulysses_sequence_parallel_size = 1
    engine._autocast_dtype = torch.float32
    engine.module = SimpleNamespace(config=SimpleNamespace(model_type="ergo"), forward=lambda skip_logits=False: None)
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    mask = torch.nested.as_nested_tensor([torch.tensor([0, 0, 1, 1, 1])], layout=torch.jagged)
    batch = TensorDict({"loss_mask": mask}, batch_size=[1])
    tu.assign_non_tensor(batch, batch_num_tokens=7, dp_size=2)
    inputs = {"input_ids": ids, "attention_mask": None, "position_ids": torch.arange(5).unsqueeze(0)}
    output_args = {"pad_size": 0, "temperature_is_one": True, "input_ids_rmpad_rolled": ids.roll(-1, 1).squeeze(0)}
    return engine, batch, inputs, output_args


@pytest.mark.parametrize(
    "key",
    [
        "use_fused_kernels",
        "calculate_entropy",
        "calculate_sum_pi_squared",
        "distillation_use_topk",
        "distillation_only",
        "score_centering",
        "return_model_output",
    ],
)
def test_rejects_requests_requiring_token_outputs(key):
    engine, batch, inputs, output_args = _case()
    tu.assign_non_tensor(batch, **{key: True})
    with pytest.raises(ValueError, match=key):
        engine._prepare_sft_loss_inputs(batch, inputs, output_args, partial(sft_loss, config=None))


@pytest.mark.parametrize(
    "unsupported",
    ["sp", "padding", "temperature", "custom_loss", "old_transformers", "empty", "weighted_mask", "fsdp1"],
)
def test_rejects_unsupported_loss_semantics(unsupported):
    engine, batch, inputs, output_args = _case()
    loss_function = partial(sft_loss, config=None)
    if unsupported == "sp":
        engine.ulysses_sequence_parallel_size = 2
    elif unsupported == "padding":
        output_args["pad_size"] = 1
    elif unsupported == "temperature":
        output_args["temperature_is_one"] = False
    elif unsupported == "custom_loss":
        loss_function = lambda **kwargs: None
    elif unsupported == "old_transformers":
        engine.module.forward = lambda: None
    elif unsupported == "weighted_mask":
        batch["loss_mask"] = torch.nested.as_nested_tensor([torch.full((5,), 0.5)], layout=torch.jagged)
    elif unsupported == "fsdp1":
        engine.engine_config = FSDPEngineConfig(strategy="fsdp", use_model_sft_loss=True)
    else:
        tu.assign_non_tensor(batch, batch_num_tokens=0)
    with pytest.raises(ValueError):
        engine._prepare_sft_loss_inputs(batch, inputs, output_args, loss_function)


@pytest.mark.parametrize("empty_local", [False, True])
@pytest.mark.parametrize("forward_only", [False, True])
def test_loss_and_all_gradients_match_global_token_normalization(monkeypatch, empty_local, forward_only):
    modeling = pytest.importorskip("transformers.models.ergo.modeling_ergo")
    if "skip_logits" not in inspect.signature(modeling.ErgoForCausalLM.forward).parameters:
        pytest.skip("Requires Transformers Ergo skip_logits API")
    config = modeling.ErgoConfig(
        vocab_size=16,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=2,
        num_experts_per_tok=1,
        first_dense_intermediate_size=16,
        num_dense_blocks=1,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        max_position_embeddings=32,
        sliding_window=16,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(123)
    model = modeling.ErgoForCausalLM(config)
    reference = copy.deepcopy(model)
    engine, batch, inputs, output_args = _case()
    engine.module = model
    engine.prepare_model_inputs = lambda micro_batch: (inputs, output_args)
    if empty_local:
        batch["loss_mask"] = torch.nested.as_nested_tensor([torch.zeros(5)], layout=torch.jagged)
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(transformer_impl, "get_device_name", lambda: "cpu")
    actual, metadata = engine.forward_step(batch, partial(sft_loss, config=None), forward_only=forward_only)
    mask = batch["loss_mask"].values().roll(-1)
    logits = reference(**inputs, use_cache=False).logits.squeeze(0)
    per_token = torch.nn.functional.cross_entropy(
        logits.float(), output_args["input_ids_rmpad_rolled"], reduction="none"
    )
    expected = (per_token * mask).sum() / 7 * 2
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    if not forward_only:
        actual.backward()
        expected.backward()
        for name, parameter in model.named_parameters():
            expected_parameter = dict(reference.named_parameters())[name]
            assert (parameter.grad is None) == (expected_parameter.grad is None), name
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=1e-4, atol=1e-6, msg=name)
    assert metadata["model_output"] == {}
    assert metadata["loss"] == actual.detach().item()
