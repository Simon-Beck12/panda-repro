"""Isolate the numeric effect of channels_last from run-to-run randomness (Model 2 final_1 code).

1) fixed weights, fixed inputs: logits of NCHW vs channels_last (eval mode; fp32 and AMP fp16), same batches
2) one training step with identical batch and dropout seed: loss and gradient differences (AMP fp16)
3) NCHW vs NCHW repeated: baseline (should be identical with deterministic on)
4) is the augmentation RNG reproducible? same global seeds, transform built twice

Output (refuses to overwrite): outputs/model2/cl_check.json
Usage: uv run python scripts/check_channels_last.py
"""

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from panda_repro.dataset_m2 import M2Dataset, final1_transform, load_rows, prepare_batch, split_fold
from panda_repro.train_m2_lib import Model2Net, isup_from_logits

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "outputs" / "model2" / "cl_check.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    rows = load_rows(ROOT / "data" / "cache", ROOT / "data" / "train.csv")
    _, va = split_fold(rows, 0)
    va = va.sample(60, random_state=0).reset_index(drop=True)
    dl = DataLoader(M2Dataset(ROOT / "data" / "cache", va, fixed_mode=0), batch_size=6, num_workers=4)
    batches = [b for b in dl]
    w = ROOT / "outputs" / "model2" / "final1_fold0_seed1222_ep30" / "model_latest.pth"
    state = torch.load(w, map_location=device)

    def model_for(cl):
        m = Model2Net(pretrained=False).to(device)
        m.load_state_dict(state)
        return m.to(memory_format=torch.channels_last) if cl else m

    @torch.no_grad()
    def logits(cl, amp):
        m = model_for(cl).eval()
        o = []
        for b in batches:
            x, _ = prepare_batch(b, device, cl)
            if amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    o.append(m(x).float().cpu().numpy())
            else:
                o.append(m(x).cpu().numpy())
        return np.concatenate(o)

    res = {}
    for name, amp in (("fp32", False), ("amp_fp16", True)):
        a, b, a2 = logits(False, amp), logits(True, amp), logits(False, amp)
        ra, pa = isup_from_logits(a); rb, pb = isup_from_logits(b)
        res[f"eval_{name}"] = {"max_abs_logit_diff_cl_vs_nchw": float(np.abs(a - b).max()),
                               "max_abs_logit_diff_nchw_vs_nchw": float(np.abs(a - a2).max()),
                               "max_abs_raw_diff_cl_vs_nchw": float(np.abs(ra - rb).max()),
                               "changed_isup_pred": int((pa != pb).sum()), "n": len(a)}

    def step(cl):
        m = model_for(cl).train()
        torch.manual_seed(0); torch.cuda.manual_seed(0)
        x, y = prepare_batch(batches[0], device, cl)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = nn.BCEWithLogitsLoss()(m(x).float(), y)
        loss.backward()
        g = torch.cat([p.grad.detach().float().flatten() for p in m.parameters() if p.grad is not None])
        return float(loss.item()), g
    l1, g1 = step(False); l2, g2 = step(True); l3, g3 = step(False)
    res["train_step_amp"] = {"loss_nchw": l1, "loss_channels_last": l2, "loss_nchw_repeat": l3,
                             "grad_rel_diff_cl_vs_nchw": float((g1 - g2).norm() / g1.norm()),
                             "grad_rel_diff_nchw_repeat": float((g1 - g3).norm() / g1.norm())}

    img = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    def aug_once():
        np.random.seed(0); random.seed(0); torch.manual_seed(0)
        t = final1_transform()
        return t(image=img)["image"]
    same = [bool((aug_once() == aug_once()).all()) for _ in range(5)]
    res["augmentation_rng"] = {"identical_outputs_with_same_global_seeds": same}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
