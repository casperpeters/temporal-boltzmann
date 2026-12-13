"""Deterministic CPU/CUDA checks with common weights. No stochastic draws compared."""

import argparse
import ast
import copy
import json
from pathlib import Path

import torch

import temporal_boltzmann as tb


def catalogue():
    p = Path(__file__).resolve().parents[2] / "tests/test_public_api.py"
    values = {}
    for node in ast.parse(p.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("GENERATORS", "OTHERS"):
                values[name] = ast.literal_eval(node.value)
    return values["GENERATORS"], values["OTHERS"]


def cases():
    g, o = catalogue()
    return list(g) + o + ["GatedSCRBM.input", "DReLU", "RTDFHead"]


def make(name, dtype):
    torch.manual_seed(243)
    x = torch.randn(5, 6, 4, dtype=dtype)
    bits = (x > 0).to(dtype)
    genes, _ = catalogue()
    c = {}
    if name in genes:
        cls, opts = genes[name]
        a = {
            "RTMRBM": ((2, 2), 2),
            "TransferRTRBM": (torch.randn(2, 4) * 0.2,),
            "HDRBM": (4, 2, 1),
        }.get(cls, (4, 2))
        m = getattr(tb, cls)(*a, **opts)
        if m.visible == "bernoulli":
            x = bits
        if m.visible == "categorical":
            x = torch.nn.functional.one_hot(bits[:, :, :2].long(), 2).flatten(-2).to(dtype)
        if cls == "HDRBM":
            c = {"covariates": torch.randn(len(x), 1, dtype=dtype)}
            with torch.no_grad():
                m.interaction.normal_(0, 0.1)
    elif name == "DReLU":
        m = tb.DReLU(4)
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(0, 0.25)
    elif name == "RTDFHead":
        m = tb.RTDFHead([0, 0, 1, 1], 2, 3)
        x = torch.stack([x, -x], -1)
        c = {"affinity": torch.rand(5, 6, 4, 4, dtype=dtype)}
        with torch.no_grad():
            m.pairwise.normal_(0, 0.2)
    elif name.endswith("DBN"):
        m = getattr(tb, name)(4, [3, 2])
        x = bits
    elif name == "TRBM":
        m = tb.TRBM(4, 3)
        x = bits
    elif name == "ARTRBM":
        m = tb.ARTRBM(tb.RTRBM(4, 3), 3, 2)
        x = bits
    elif name == "GatedSCRBM.input":
        m = tb.GatedSCRBM(4, 3, 2, gate="input")
    else:
        m = getattr(tb, name)(4, 3, 2)
    return m.to(dtype=dtype), x, c


def trial(m, x, c, name):
    if name == "DReLU":
        return m.mean(x), m.log_partition(x).mean()
    y = m(x, **c)
    if isinstance(m, tb.RTRBM):
        loss = m.loss(x, method="exact", **c)
    elif name == "TRBM":
        loss = m.loss(x)
    elif name.endswith("DBN"):
        loss = (m.reconstruct(x) - x).square().mean()
    elif name == "RTDFHead":
        loss = m.loss(x, (x[..., 0] > 0).long(), **c)
    else:
        labels = (x[..., 0] > 0).long()
        loss = m.loss(x, labels[:, 0] if name == "ARTRBM" else labels)
    return y, loss


def compare(name, dtype, device):
    m, x, cond = make(name, dtype)
    n = copy.deepcopy(m).to(device)
    a, f = trial(m, x, cond, name)
    b, g = trial(n, x.to(device), {k: v.to(device) for k, v in cond.items()}, name)
    f.backward()
    g.backward()
    # Absolute + relative tolerance per element, not merely a global norm check.
    atol, rtol = (1e-5, 1e-4) if dtype == torch.float32 else (1e-10, 1e-9)

    def delta(p, q):
        x0, y0 = p.detach().cpu(), q.detach().cpu()
        if not (torch.isfinite(x0).all() and torch.isfinite(y0).all()):
            raise FloatingPointError(name)
        checks.append(torch.allclose(y0, x0, atol=atol, rtol=rtol))
        return float((x0 - y0).abs().max())

    checks = []
    forward = delta(a, b)
    loss = delta(f, g)
    grads = {}
    for (k, p), (l, q) in zip(m.named_parameters(), n.named_parameters(), strict=True):
        if k != l or (p.grad is None) != (q.grad is None):
            raise ValueError("inconsistent gradient paths")
        if p.grad is not None:
            grads[k] = delta(p.grad, q.grad)
    for network in (m, n):
        torch.optim.SGD(network.parameters(), lr=0.01, foreach=False).step()
    update = max(delta(p, q) for p, q in zip(m.parameters(), n.parameters(), strict=True))
    return {
        "name": name,
        "dtype": str(dtype),
        "forward": forward,
        "loss": loss,
        "gradients": len(grads),
        "worst_parameter": max(grads, key=grads.get),
        "gradient": max(grads.values()),
        "update": update,
        "atol": atol,
        "rtol": rtol,
        "pass": all(checks),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; no stand-in results")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    rows = [
        compare(key, dtype, "cuda") for dtype in (torch.float32, torch.float64) for key in cases()
    ]
    result = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "cases": rows,
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(len(rows), "cases;", sum(r["pass"] for r in rows), "within tolerance")
    if not all(r["pass"] for r in rows):
        raise SystemExit([r for r in rows if not r["pass"]])
