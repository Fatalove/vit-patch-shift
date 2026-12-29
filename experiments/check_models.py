"""Offline checks in the actual PyTorch runtime. Synthetic tensors only."""
import json, platform, sys
from pathlib import Path
import numpy as np
import torch
from vit.models import TinyViT, NAMES, to_tiles, from_tiles
from vit.protocol import macs, translate, offsets
from verify_protocol import check


def run():
    check()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(7)
    x = torch.randn(3, 3, 32, 32)
    assert torch.equal(from_tiles(to_tiles(x), 3), x)
    for m, _, _, dy, dx in offsets():
        assert np.array_equal(translate(x, m, dy, dx).numpy(), translate(x.numpy(), m, dy, dx))
    torch.manual_seed(42)
    a = TinyViT("M1")
    torch.manual_seed(42)
    b = TinyViT("M2")
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    with torch.no_grad():
        boundary = []
        for net in (a, b):
            for layer in (net.local[0], net.embed):
                layer.weight.fill_(0.05)
                layer.bias.zero_()
        z = torch.zeros(1, 3, 32, 32)
        for (i, j), ids in [((1, 4), [0, 1]), ((4, 1), [0, 8]), ((4, 4), [0, 1, 8, 9])]:
            q = z.clone()
            q[0, 0, i, j] = 1

            def changed(net):
                return torch.where((net.tokens(q) - net.tokens(z)).abs().amax(-1)[0] > 1e-7)[
                    0
                ].tolist()

            left, right = changed(a), changed(b)
            assert left == [(i // 4) * 8 + j // 4] and right == ids
            boundary.append(dict(pixel=[i, j], M1=left, M2=right))
        center = z.clone()
        center[0, 0, 1, 1] = 1
        torch.testing.assert_close(a.tokens(center), b.tokens(center))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    info = dict(
        python=sys.version,
        platform=platform.platform(),
        torch=str(torch.__version__),
        device=dev,
        gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None,
        cuda=torch.version.cuda,
        numpy=np.__version__,
        is_synthetic=True,
        models={},
        pre_attention_impulses=boundary,
    )
    for name in NAMES:
        net = TinyViT(name).to(dev)
        inp = x.to(dev)
        assert net.tokens(inp).shape == (3, 64, 128)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        y = net(inp)
        assert y.shape == (3, 10) and torch.isfinite(y).all()
        loss = torch.nn.functional.cross_entropy(y, torch.arange(3, device=dev))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        w = net.head.weight.detach().clone()
        opt.step()
        assert not torch.equal(w, net.head.weight)
        net.eval()
        with torch.no_grad():
            torch.testing.assert_close(net(inp), net(inp))
        info["models"][name] = {
            "params": sum(p.numel() for p in net.parameters()),
            "mac": macs(name),
        }
    assert info["models"]["M1"] == info["models"]["M2"]
    info["passed"] = [
        "tiling",
        "shifts",
        "boundary_horizontal_vertical_corner",
        "token_shape",
        "finite_gradients",
        "optimizer_step",
        "eval_repeatability",
        "M1_M2_budget",
        "M1_M2_init",
    ]
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/checks.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(target, info)


if __name__ == "__main__":
    run()
