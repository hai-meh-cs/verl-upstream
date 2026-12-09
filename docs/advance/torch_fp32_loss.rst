Chunked FP32 loss prototype
==========================

Last updated: 12/09/2026.

The opt-in ``model.fused_kernel_options.impl_backend=torch_fp32`` backend
uses PyTorch 2.14+'s chunked linear cross-entropy through the existing
``model.use_fused_kernels=true`` path. It returns per-token log probabilities,
so stock SFT retains its existing masking and global-token normalization.
It needs no new Transformers loss API.

This is a precision/memory alternative to the existing Triton, TileLang and
Liger backends. Head inputs follow the existing fused head dtype policy;
projection and cross-entropy then run in FP32 with autocast disabled.
That is not the same numerical contract as every model's ordinary head.
The default backend is unchanged.

This prototype supports CPU/CUDA, one label per token, unit temperature,
and heads without bias or softcapping. Vocabulary tensor parallelism and
entropy are unsupported. Weighted SFT masks are applied by the existing
loss function. Globally empty batches follow the existing trainer's
supervision checks; the backend does not change that policy.

Memory savings and runtime depend on the vocabulary, hidden width and token
count. FP32 computation can be slower than the other fused backends.
Only explicitly recorded tests qualify a model, precision policy or
distributed configuration.
