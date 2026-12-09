Chunked FP32 loss prototype
===========================

Last updated: 12/09/2026.

The opt-in ``model.fused_kernel_options.impl_backend=torch_fp32`` backend
uses PyTorch 2.14+'s chunked linear cross-entropy through the existing
``model.use_fused_kernels=true`` path. It returns per-token log probabilities,
so stock SFT retains its existing masking and global-token normalization.
It needs no new Transformers loss API.

This backend is for SFT only; PPO/GRPO requires entropy, which it cannot
provide. It computes FP32 projection and loss on operands rounded by the
existing fused head dtype policy. Under BF16 autocast, even FP32 head weights
are rounded to BF16 before the FP32 computation. It therefore does not preserve
the numerical contract of every model's ordinary head.
The default backend is unchanged.

This prototype supports CPU/CUDA, one label per token, unit temperature,
and heads without bias or softcapping. Vocabulary tensor parallelism and
entropy are unsupported. Weighted SFT masks are applied by the existing
loss function. Globally empty batches follow the existing trainer's
supervision checks; the backend does not change that policy.

Memory savings and runtime depend on the vocabulary, hidden width and token
count. Chunking avoids retaining the full token-by-vocabulary logits, but FP32
weight copies and gradients can outweigh that saving for short inputs.
FP32 computation can be slower than the other fused backends.

Validation covers FSDP2 with native SDPA on a tiny Ergo whose ordinary head
already projects rounded operands in FP32. FSDP1, VeOmni, tied embeddings,
LoRA and other attention backends have not been qualified. Megatron is
unsupported. These checks do not establish full-model performance or quality.
