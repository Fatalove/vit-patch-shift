"""Deterministic NumPy reference. No training, no accuracy estimates."""
import numpy as np
from vit.protocol import translate, offsets, metrics, split_indices, macs


def check():
    y = np.random.default_rng(1).permutation(np.repeat(np.arange(10), 5000))
    t, v = split_indices(y)
    assert len(t) == 45000 and len(v) == 5000 and len(np.unique(np.r_[t, v])) == 50000
    assert (np.bincount(y[t[:5000]]) == 500).all() and (np.bincount(y[v]) == 500).all()
    assert all(np.array_equal(i, j) for i, j in zip((t, v), split_indices(y)))
    x = np.arange(1, 1025).reshape(1, 1, 32, 32)
    assert len(set(offsets())) == 33
    for m, _, d, dy, dx in offsets():
        ref = np.zeros_like(x)
        for i in range(32):
            for j in range(32):
                if m != "mean_pad" or (0 <= i - dy < 32 and 0 <= j - dx < 32):
                    ref[0, 0, i, j] = x[0, 0, (i - dy) % 32, (j - dx) % 32]
        assert np.array_equal(translate(x, m, dy, dx), ref)
    r = metrics([1, 2, 3, 4], [1, 2, 3, 0], [1, 2, 1, 0])
    assert (r["acc_pct"], r["consistency_pct"], r["drop_pp"]) == (50, 75, 25)
    assert metrics([0, 1], [1, 0], [0, 1])["drop_pp"] == -100

    # An impulse in the next patch reaches the target only in full-image convolution.
    def local(a):
        return np.lib.stride_tricks.sliding_window_view(np.pad(a, 1), (3, 3)).sum((-1, -2))

    p = np.zeros((32, 32))
    p[1, 4] = 1

    def tiles(a):
        return a.reshape(8, 4, 8, 4).transpose(0, 2, 1, 3).reshape(64, 4, 4)

    def join(a):
        return a.reshape(8, 8, 4, 4).transpose(0, 2, 1, 3).reshape(32, 32)

    assert np.array_equal(join(tiles(x[0, 0])), x[0, 0])
    assert local(p)[1, 3] == 1 and join(np.stack([local(a) for a in tiles(p)]))[1, 3] == 0
    assert macs("M1") == macs("M2") and macs("M4") - macs("M2") == macs("M3") - macs("M0")
    print(
        "PASS NumPy reference: stratified indices, 33 shift conditions, hand-checked metrics, tiling, boundary impulse, MAC identities."
    )
    print("Analytical MAC/image:", {f"M{i}": macs(f"M{i}") for i in range(5)})


if __name__ == "__main__":
    check()
