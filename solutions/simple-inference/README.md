# Simple Inference (LeetGPU #41)

Upstream this challenge is PyTorch-only (`solve(input, model, output)` with
`nn.Linear` — no CUDA starter exists because the signature carries
`torch.Tensor`/`nn.Module` which ctypes cannot marshal).

Site-side solution (PyTorch track):

```python
def solve(input: torch.Tensor, model: nn.Module, output: torch.Tensor):
    output.copy_(model(input))
```

This directory holds the CUDA-equivalent computation (linear forward pass,
optional bias) verified locally on the GB10 via
`harness/specs/simple-inference.cu` against a CPU reference.
