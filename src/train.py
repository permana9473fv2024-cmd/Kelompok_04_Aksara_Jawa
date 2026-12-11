"""
Tahap 3: pelatihan & komparasi 2 arsitektur (Custom CNN vs MobileNetV2 transfer learning)
disertai eksperimen hyperparameter (learning rate).

Contoh:  python src/train.py --model all --epochs 40 --lrs 1e-3 3e-4
Keluaran: models/custom_best.pth, models/mobilenet_best.pth, models/best_model.pth,
          results/hparam_search.csv, results/<model>_curves.png
"""
import argparse
import copy
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from config import MODELS_DIR, NUM_CLASSES, IMG_SIZE, RESULTS_DIR, SEED
from dataset import AksaraDataset
from models import build_model, count_params, save_checkpoint


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    if train and getattr(model, "backbone_frozen", False):
        model.features.eval()                    # BN backbone beku ikut dibekukan
    tot_loss, ys, ps = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot_loss += loss.item() * len(y)
            ys.append(y.cpu().numpy()); ps.append(out.argmax(1).cpu().numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    return tot_loss / len(ys), float((ys == ps).mean()), float(f1_score(ys, ps, average="macro", zero_division=0))


def latency_ms(model, n=50):
    model = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)
    with torch.inference_mode():
        for _ in range(5): model(x)
        t = time.perf_counter()
        for _ in range(n): model(x)
    return (time.perf_counter() - t) / n * 1000


def train_one(name, lr, args, device, out_path, loaders):
    tr, va = loaders
    model = build_model(name, NUM_CLASSES).to(device)
    if name == "mobilenet":
        model.freeze_backbone(args.freeze_epochs > 0)
        groups = [{"params": model.features.parameters(), "lr": lr * 0.1},   # backbone: lr kecil
                  {"params": model.head.parameters(), "lr": lr}]
    else:
        groups = [{"params": model.parameters(), "lr": lr}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w = getattr(args, "class_weights", None)
    crit = nn.CrossEntropyLoss(weight=None if w is None else w.to(device), label_smoothing=0.05)

    hist, best, best_state, bad = [], (-1, 0), None, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        if name == "mobilenet" and ep == args.freeze_epochs + 1 and args.freeze_epochs > 0:
            model.freeze_backbone(False)                                    # fase 2: fine-tuning penuh
        tl, ta, _ = run_epoch(model, tr, crit, device, opt)
        vl, vacc, vf1 = run_epoch(model, va, crit, device)
        sched.step()
        hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=vacc, val_f1=vf1))
        print(f"[{name} lr={lr:g}] ep{ep:03d} loss {tl:.3f}/{vl:.3f} acc {ta:.3f}/{vacc:.3f} f1 {vf1:.3f}")
        if vacc > best[0]:
            best, best_state, bad = (vacc, vf1), copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping"); break
    model.load_state_dict(best_state)
    save_checkpoint(out_path, model, name, val_acc=best[0], val_f1=best[1], lr=lr)

    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h.train_loss, label="train"); ax[0].plot(h.val_loss, label="val"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(h.train_acc, label="train"); ax[1].plot(h.val_acc, label="val"); ax[1].set_title("Akurasi"); ax[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS_DIR / f"{name}_lr{lr:g}_curves.png", dpi=120); plt.close(fig)
    return dict(model=name, lr=lr, params=count_params(model), epochs_run=len(hist), val_acc=best[0],
                val_macro_f1=best[1], train_time_s=round(time.time() - t0, 1),
                cpu_latency_ms=round(latency_ms(model), 2), path=str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["custom", "mobilenet", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4])
    ap.add_argument("--freeze-epochs", type=int, default=3, help="epoch awal backbone MobileNet dibekukan")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--balance", action="store_true", help="bobot kelas (untuk kelas yang jumlahnya timpang)")
    args = ap.parse_args()

    set_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True); RESULTS_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = DataLoader(AksaraDataset("train", augment=True), args.batch_size, shuffle=True, num_workers=args.workers)
    va = DataLoader(AksaraDataset("val"), args.batch_size, num_workers=args.workers)
    print(f"device={device} | train={len(tr.dataset)} val={len(va.dataset)}")
    args.class_weights = None
    if args.balance:
        cnt = np.bincount([y for _, y in tr.dataset.items], minlength=NUM_CLASSES).astype(np.float32)
        args.class_weights = torch.tensor(cnt.sum() / (NUM_CLASSES * np.maximum(cnt, 1)))
        print("bobot kelas aktif; jumlah train per kelas:", cnt.astype(int).tolist())

    rows = []
    for name in (["custom", "mobilenet"] if args.model == "all" else [args.model]):
        best = None
        for lr in args.lrs:
            tmp = MODELS_DIR / f"_tmp_{name}_{lr:g}.pth"
            res = train_one(name, lr, args, device, tmp, (tr, va))
            rows.append(res)
            if best is None or res["val_acc"] > best["val_acc"]:
                best = res
        shutil.copy(best["path"], MODELS_DIR / f"{name}_best.pth")
        for r in rows:
            if r["model"] == name:
                p = MODELS_DIR / f"_tmp_{name}_{r['lr']:g}.pth"
                p.unlink(missing_ok=True)

    log = RESULTS_DIR / "hparam_search.csv"                  # gabungkan dengan hasil sebelumnya
    new = pd.DataFrame(rows).drop(columns="path")
    if log.exists():
        new = pd.concat([pd.read_csv(log), new]).drop_duplicates(["model", "lr"], keep="last")
    new.to_csv(log, index=False)
    print(pd.DataFrame(rows).drop(columns="path").to_string(index=False))

    # pilih model terbaik keseluruhan dari semua *_best.pth yang ada
    cands = {}
    for n in ("custom", "mobilenet"):
        p = MODELS_DIR / f"{n}_best.pth"
        if p.exists():
            cands[n] = torch.load(p, map_location="cpu")["val_acc"]
    champ = max(cands, key=cands.get)
    shutil.copy(MODELS_DIR / f"{champ}_best.pth", MODELS_DIR / "best_model.pth")
    print(f"\nModel terbaik (val acc): {champ} -> models/best_model.pth  {cands}")


if __name__ == "__main__":
    main()
