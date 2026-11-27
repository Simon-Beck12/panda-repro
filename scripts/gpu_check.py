"""GPU sanity check: EfficientNet-B0 AMP forward/backward at 1536x1536.

Usage: uv run python scripts/gpu_check.py [--out docs/gpu_check.json]
"""

import argparse
import json
import time

import timm
import torch


IMG = 1536
NUM_CLASSES = 5


def make_model():
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=NUM_CLASSES)
    return model.cuda().to(memory_format=torch.channels_last).train()


def train_steps(model, opt, scaler, batch, steps):
    x = torch.randn(batch, 3, IMG, IMG, device="cuda").to(memory_format=torch.channels_last)
    y = torch.randint(0, 2, (batch, NUM_CLASSES), device="cuda").float()
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loss = None
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    return loss


def fits(batch):
    """Return (ok, peak_mem_GiB) for one AMP train step at this batch size."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    try:
        loss = train_steps(model, opt, scaler, batch, steps=2)
        ok = bool(torch.isfinite(loss).item())
        peak = torch.cuda.max_memory_allocated() / 2**30
    except torch.OutOfMemoryError:
        ok, peak = False, None
    del model, opt, scaler
    torch.cuda.empty_cache()
    return ok, peak


def throughput(batch, warmup=3, steps=10):
    torch.cuda.empty_cache()
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    train_steps(model, opt, scaler, batch, warmup)
    t0 = time.perf_counter()
    train_steps(model, opt, scaler, batch, steps)
    dt = time.perf_counter() - t0
    del model, opt, scaler
    torch.cuda.empty_cache()
    return batch * steps / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    info = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "sm_120_in_arch_list": "sm_120" in torch.cuda.get_arch_list(),
        "total_mem_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "model": "timm efficientnet_b0 (random init)",
        "input": f"{IMG}x{IMG}, AMP fp16 + GradScaler, Adam, channels_last",
    }

    # Step 8: one AMP forward/backward at batch 1
    ok, peak = fits(1)
    info["amp_fwd_bwd_batch1_ok"] = ok
    info["batch1_peak_mem_GiB"] = round(peak, 2) if peak else None
    print(json.dumps(info, indent=2), flush=True)
    if not ok:
        raise SystemExit("AMP forward/backward failed at batch 1")

    # Step 9: max batch size (doubling then binary search)
    probe = {}
    lo, hi = 1, 2
    while True:
        ok, peak = fits(hi)
        probe[hi] = round(peak, 2) if ok else "OOM"
        print(f"batch {hi}: {probe[hi]}", flush=True)
        if not ok:
            break
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ok, peak = fits(mid)
        probe[mid] = round(peak, 2) if ok else "OOM"
        print(f"batch {mid}: {probe[mid]}", flush=True)
        lo, hi = (mid, hi) if ok else (lo, mid)
    info["max_batch"] = lo
    info["probe_peak_mem_GiB"] = {str(k): probe[k] for k in sorted(probe)}

    # Throughput (train step: fwd + bwd + optimizer)
    tp = {}
    for b in sorted({1, 4, 8, lo}):
        if b <= lo:
            tp[str(b)] = round(throughput(b), 2)
            print(f"throughput batch {b}: {tp[str(b)]} img/s", flush=True)
    info["train_img_per_s"] = tp

    print(json.dumps(info, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
