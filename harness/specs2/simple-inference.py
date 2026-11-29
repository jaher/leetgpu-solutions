# Phase-2 spec: simple-inference (LeetGPU #41).
# output = model(input) for an nn.Linear(in, out) model; output pre-filled
# with 777, atol=rtol=1e-5. Perf: Linear(512, 256) at batch 1000.
import torch


def _mk(in_f, out_f, batch, bias=True, scale_w=1.0, scale_b=1.0):
    model = torch.nn.Linear(in_f, out_f, bias=bias)
    model.weight.data = torch.randn((out_f, in_f), device="cuda") * scale_w
    if bias:
        model.bias.data = torch.randn(out_f, device="cuda") * scale_b
    inp = torch.randn((batch, in_f), device="cuda")
    out = torch.full((batch, out_f), 777.0, device="cuda")
    return (inp, model, out)


def cases():
    cases = [
        # statement example: fixed weights
        (torch.tensor([[1.0, 2.0]], device="cuda"),
         _fixed_linear([[0.5, 1.0], [1.5, 0.5]], [0.1, 0.2]),
         torch.full((1, 2), 777.0, device="cuda")),
        _mk(1, 1, 3, scale_w=2.0, scale_b=0.0),
        _mk(3, 2, 2, bias=False),
        _mk(4, 3, 8, scale_w=0.5, scale_b=0.1),
        _mk(10, 5, 16, scale_w=0.3, scale_b=0.2),
        _mk(20, 1, 1, scale_w=0.05, scale_b=0.0),
        _mk(512, 256, 1000, scale_w=0.1, scale_b=0.05),
    ]
    # fix case 0 weights to the statement's fixed values
    cases[0] = (cases[0][0], _fixed_linear([[0.5, 1.0], [1.5, 0.5]], [0.1, 0.2]), cases[0][2])
    return cases


def _fixed_linear(w, b):
    model = torch.nn.Linear(len(w[0]), len(w))
    model.weight.data = torch.tensor(w, device="cuda")
    model.bias.data = torch.tensor(b, device="cuda")
    return model


def check(args):
    inp, model, out = args
    with torch.no_grad():
        ref = model(inp)
    return torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
