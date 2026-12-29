"""Run one new trial using the same deterministic settings as the frozen trials."""
import os

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O or PYTHONOPTIMIZE.")
    import torch
    from vit.experiment import main

    torch.use_deterministic_algorithms(True)
    main()
