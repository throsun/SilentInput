"""轻量学生模型蒸馏（ShuffleNet 式深度可分离前端 + DS-TCN + CTC 头）。

教师：冻结 CNVSR-284M 的三取景 log 概率（cache_teacher.py 预先缓存）。
学生：深度可分离 CNN 前端（5 帧灰度堆叠，5 次 stride-2 → 3x3 空间网格）+ 残差 DS-TCN（膨胀 1..16）+ 线性 CTC 头。
损失：CTC 硬标签 + KL(教师 softmax || 学生 softmax) 帧级蒸馏（温度 T）。
用法：python test/distill.py --tag v1 --epochs 30
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import engine_path  # noqa
from engine_path import DATA
from cache_mouths import CACHE, load_index
from cnvsr import VOCAB_SIZE, WIDTH, load_tokens
from setup_models import CHECKPOINTS

STUDENT_DIR = DATA / "student"


# ---------------------------------------------------------------- model
class DSBlock(nn.Module):
    """Depthwise separable conv block with optional residual."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.skip = stride == 1 and cin == cout

    def forward(self, x):
        y = self.act(self.bn1(self.dw(x)))
        y = self.bn2(self.pw(y))
        if self.skip:
            y = y + x
        return self.act(y)


class Frontend(nn.Module):
    """[B*T, 5, 88, 88] normalized windows -> [B*T, feat] spatial pooled."""

    def __init__(self, width=1.0, out_dim=256):
        super().__init__()
        c = [max(8, int(round(w * width))) for w in (32, 64, 128, 192, 256)]
        self.stem = nn.Sequential(
            nn.Conv2d(5, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True),
            DSBlock(c[0], c[0], 1),
        )
        self.stages = nn.Sequential(DSBlock(c[0], c[1], 2), DSBlock(c[1], c[2], 2), DSBlock(c[2], c[3], 2), DSBlock(c[3], c[4], 2))
        self.out = nn.Sequential(nn.Flatten(1), nn.Linear(c[4] * 9, out_dim), nn.LayerNorm(out_dim))
        self.channels = c[-1]

    def forward(self, x):
        x = self.stages(self.stem(x))
        return self.out(x)


class TCNBlock(nn.Module):
    """Residual depthwise-separable temporal block with GLU (DS-TCN)."""

    def __init__(self, dim, dilation, kernel=3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dw = nn.Conv1d(dim, dim, kernel, padding=dilation * (kernel - 1) // 2, dilation=dilation, groups=dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.pw2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x):  # x [B, T, D]
        h = self.norm(x).transpose(1, 2)
        h = self.dw(h)
        h = F.glu(self.pw1(h), dim=1)
        h = self.pw2(h).transpose(1, 2)
        return x + h


class LipStudent(nn.Module):
    def __init__(self, width=1.0, dim=256, dilations=(1, 2, 4, 8, 16), vocab=VOCAB_SIZE):
        super().__init__()
        self.frontend = Frontend(width, dim)
        self.tcn = nn.ModuleList([TCNBlock(dim, d) for d in dilations])
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(dim, vocab)
        self.dim = dim
        self.dilations = tuple(dilations)

    def forward(self, x):  # x [B, T, 88, 88] normalized float
        b, t = x.shape[:2]
        # 与教师 _visual_map 相同的 5 帧窗口（前后各 pad 2 帧零）；显式 cat/stack 便于 ONNX 导出
        z = x.new_zeros(b, 2, x.shape[2], x.shape[3])
        xp = torch.cat([z, x, z], dim=1)
        w = torch.stack([xp[:, i : i + t] for i in range(5)], dim=2)  # [B,T,5,H,W]
        w = w.reshape(b * t, 5, x.shape[2], x.shape[3])
        feat = self.frontend(w).view(b, t, self.dim)
        for blk in self.tcn:
            feat = blk(feat)
        return self.head(self.drop(feat)).log_softmax(-1)


# ---------------------------------------------------------------- data
def load_rows(folder_name, tokens):
    index = load_index(folder_name)
    if index is None:
        raise SystemExit(f"missing cache index for {folder_name}; run cache_mouths.py")
    lookup = {c: i for i, c in enumerate(tokens) if 2 <= i < len(tokens) - 1}
    rows = []
    for r in index:
        stem = Path(r["file"]).stem
        tpath = CACHE / folder_name / "teacher" / f"{stem}.npy"
        if not tpath.is_file():
            raise SystemExit(f"missing teacher cache {tpath}; run cache_teacher.py")
        if any(c not in lookup for c in r["text"]):
            continue
        rows.append({"stem": stem, "mouth": r["npy"], "text": r["text"], "teacher": str(tpath),
                     "ids": [lookup[c] for c in r["text"]]})
    return rows


def load_mouth_float(path, augment=False, rng=None):
    mouth = np.load(path)  # [T,96,96] uint8
    if augment and rng is not None and rng.random() < 0.5:
        x = mouth.astype(np.float32)
        x = (x - x.mean()) * rng.uniform(0.9, 1.1) + x.mean() + rng.uniform(-6, 6)
        mouth = np.clip(x + 0.5, 0, 255).astype(np.uint8)
    start = (mouth.shape[1] - 88) // 2
    roi = mouth[:, start:start + 88, start:start + 88]
    return (torch.from_numpy(np.ascontiguousarray(roi)).float() / 255 - 0.421) / 0.165


def collate(batch, augment=False, rng=None):
    tmax = max(len(r["ids"]) and np.load(r["mouth"], mmap_mode="r").shape[0] for r in batch)
    xs = torch.zeros(len(batch), tmax, 88, 88)
    ys = torch.zeros(len(batch), tmax, VOCAB_SIZE, dtype=torch.float16)
    mask = torch.zeros(len(batch), tmax)
    labels = []
    for i, r in enumerate(batch):
        m = load_mouth_float(r["mouth"], augment, rng)
        t = len(m)
        xs[i, :t] = m
        ys[i, :t] = torch.from_numpy(np.load(r["teacher"]).astype(np.float16))
        mask[i, :t] = 1
        labels.append(torch.tensor(r["ids"], dtype=torch.long))
    return xs, ys, mask, labels


def decode_greedy(logp):
    """logp: [T, V] -> token id list (collapse repeats, drop blank/unk)."""
    ids = logp.argmax(-1)
    out, prev = [], -1
    for i in ids.tolist():
        if i != prev:
            if i not in (0, 1):
                out.append(i)
            prev = i
    return out


def edit_distance(a, b):
    n, m = len(a), len(b)
    if not n:
        return m
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def cer_stats(refs, hyps):
    errs = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    chars = sum(len(r) for r in refs)
    exact = sum(r == h for r, h in zip(refs, hyps))
    return {"n": len(refs), "chars": chars, "errors": errs,
            "cer_percent": round(errs * 100 / max(chars, 1), 2),
            "exact": exact}


@torch.inference_mode()
def evaluate(model, rows, tokens, device, batch_size=4):
    model.eval()
    if device != "cpu":
        torch.cuda.empty_cache()
    hyps = []
    order = sorted(range(len(rows)), key=lambda i: np.load(rows[i]["mouth"], mmap_mode="r").shape[0])
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        xs, _, _, _ = collate([rows[i] for i in idx])
        logp = model(xs.to(device))
        for j, i in enumerate(idx):
            t = np.load(rows[i]["mouth"], mmap_mode="r").shape[0]
            ids = decode_greedy(logp[j, :t].float().cpu())
            hyps.append("".join(tokens[k] for k in ids))
        del logp, xs
    out = {i: hyps[j] for j, i in enumerate(order)}
    return [out[i] for i in range(len(rows))]


@torch.inference_mode()
def evaluate_teacher(rows, tokens, batch_size=12):
    """Greedy CTC CER of cached teacher logits (sanity / upper bound reference)."""
    hyps = []
    for r in rows:
        logp = np.load(r["teacher"]).astype(np.float32)
        hyps.append("".join(tokens[k] for k in decode_greedy(logp)))
    return hyps


# ---------------------------------------------------------------- train
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", default="v1")
    cli.add_argument("--width", type=float, default=1.0)
    cli.add_argument("--dim", type=int, default=256)
    cli.add_argument("--dilations", default="1,2,4,8,16")
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--lr", type=float, default=1e-3)
    cli.add_argument("--min-lr", type=float, default=1e-5)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--kd-weight", type=float, default=1.0)
    cli.add_argument("--blank-weight", type=float, default=1.0)
    cli.add_argument("--ctc-weight", type=float, default=1.0)
    cli.add_argument("--temp", type=float, default=1.0)
    cli.add_argument("--train-folder-name", default="video_train")
    cli.add_argument("--eval-folder-name", default="video_eval")
    cli.add_argument("--viseme-smooth", type=float, default=0.0, help="视位模糊适配：把教师非blank分布在同视位组内平滑的比例 ε")
    cli.add_argument("--viseme-weight", type=float, default=0.0, help="视位模糊适配：额外视位组级分布 CE 权重（组由声母视位归类）")
    cli.add_argument("--augment", action="store_true")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--eval-every", type=int, default=5)
    cli.add_argument("--workers", type=int, default=0)
    args = cli.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    tokens = load_tokens(CHECKPOINTS / "char_units.txt")
    train_rows = load_rows(args.train_folder_name, tokens)
    eval_rows = load_rows(args.eval_folder_name, tokens)
    print(f"train={len(train_rows)} eval={len(eval_rows)} device={device} tokens={len(tokens)}", flush=True)
    # 视位组映射（声母视位归类：b/p/m、z/c/s/zh/ch/sh/j/q/x 等，见 viseme.COARSE）
    vis_ids = None
    vis_size = None
    if args.viseme_smooth > 0 or args.viseme_weight > 0:
        from pypinyin import Style, lazy_pinyin
        import viseme as vs
        groups = {}
        ids = torch.full((VOCAB_SIZE,), -1, dtype=torch.long)
        for i in range(2, len(tokens) - 1):
            init = lazy_pinyin(tokens[i], style=Style.INITIALS, strict=False)[0]
            g = vs.COARSE.get(init, "Y")
            if g not in groups:
                groups[g] = len(groups)
            ids[i] = groups[g]
        extra = len(groups)
        ids[1] = extra
        ids[len(tokens) - 1] = extra
        nb = ids[1:].clone()
        nb[nb < 0] = extra
        vis_ids = nb.to(device)
        vis_size = torch.bincount(vis_ids, minlength=extra + 1).float().to(device)
        print(f"viseme groups={extra+1} sizes={vis_size.int().tolist()} names={groups}", flush=True)

    dilations = tuple(int(x) for x in args.dilations.split(","))
    model = LipStudent(args.width, args.dim, dilations).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"student params={nparams/1e6:.2f}M fp32={nparams*4/1e6:.1f}MB int8={nparams/1e6:.1f}MB", flush=True)

    refs = [r["text"] for r in eval_rows]
    t0 = time.time()
    teacher_hyps = evaluate_teacher(eval_rows, tokens)
    print("teacher greedy:", json.dumps(cer_stats(refs, teacher_hyps), ensure_ascii=False), flush=True)
    print(f"teacher eval {time.time()-t0:.1f}s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch_size)
    warmup = max(1, steps_per_epoch // 2)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))

    STUDENT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = STUDENT_DIR / f"student-{args.tag}.pt"
    report = STUDENT_DIR / f"report-{args.tag}.json"
    rng = np.random.default_rng(args.seed)
    log = {"tag": args.tag, "args": vars(args), "params": nparams, "history": [], "teacher_eval": cer_stats(refs, teacher_hyps)}
    best = 1e9
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(rng.permutation(len(train_rows)))
        order.sort(key=lambda i: np.load(train_rows[i]["mouth"], mmap_mode="r").shape[0])
        ids_shuffled = order[:]
        batches = [ids_shuffled[s:s + args.batch_size] for s in range(0, len(ids_shuffled), args.batch_size)]
        rng.shuffle(batches)
        agg = {"loss": 0.0, "ctc": 0.0, "kd": 0.0, "bce": 0.0, "vis": 0.0, "n": 0}
        for idxs in batches:
            batch = [train_rows[i] for i in idxs]
            xs, ys, mask, labels = collate(batch, args.augment, rng)
            xs, ys, mask = xs.to(device), ys.to(device, non_blocking=True), mask.to(device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            logp = model(xs)  # [B,T,V]
            lengths = mask.sum(1).long().cpu()
            # hard-label CTC
            ctc = F.ctc_loss(
                logp.transpose(0, 1).float(), torch.cat(labels),
                lengths, torch.tensor([len(l) for l in labels]),
                blank=0, zero_infinity=True,
            )
            # frame-level distillation on the NON-BLANK character distribution:
            # a full-vocab KL lets the always-dominant blank class collapse the student to all-blank.
            T = args.temp
            tp = F.softmax(ys[..., 1:].float() / T, dim=-1)
            t_group = None
            if vis_ids is not None:
                t_group = torch.zeros(*tp.shape[:-1], int(vis_size.numel()), device=device)
                t_group.index_add_(-1, vis_ids, tp)
                if args.viseme_smooth > 0:
                    spread = t_group.index_select(-1, vis_ids) / vis_size[vis_ids]
                    tp = (1.0 - args.viseme_smooth) * tp + args.viseme_smooth * spread
                    tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-8)
            log_sp = F.log_softmax(logp[..., 1:] / T, dim=-1)
            kd = -(tp * log_sp).sum(-1)
            kd = (kd * mask).sum() / mask.sum()
            vloss = torch.zeros((), device=device)
            if vis_ids is not None and args.viseme_weight > 0:
                q_g = t_group / t_group.sum(-1, keepdim=True).clamp_min(1e-8)
                p_s = torch.exp(logp[..., 1:].float())
                s_group = torch.zeros_like(q_g)
                s_group.index_add_(-1, vis_ids, p_s)
                s_group = s_group / s_group.sum(-1, keepdim=True).clamp_min(1e-8)
                vloss = -(q_g * torch.log(s_group.clamp_min(1e-8))).sum(-1)
                vloss = (vloss * mask).sum() / mask.sum()
            # blank/non-blank timing: BCE between teacher and student non-blank probability per frame
            q_t = torch.exp(torch.logsumexp(ys[..., 1:].float(), dim=-1))            # teacher P(non-blank)
            log_q_s = torch.logsumexp(logp[..., 1:], dim=-1)                        # student log P(non-blank)
            log_1mq_s = logp[..., 0]                                                 # student log P(blank)
            bce = -(q_t * log_q_s + (1 - q_t) * log_1mq_s)
            bce = (bce * mask).sum() / mask.sum()
            loss = args.ctc_weight * ctc + args.kd_weight * (T * T) * kd + args.blank_weight * bce + args.viseme_weight * vloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            agg["loss"] += float(loss.detach()); agg["ctc"] += float(ctc.detach()); agg["kd"] += float(kd.detach()); agg["bce"] += float(bce.detach()); agg["vis"] += float(vloss.detach()); agg["n"] += 1
        msg = {"epoch": epoch, "loss": round(agg["loss"] / agg["n"], 4), "ctc": round(agg["ctc"] / agg["n"], 4),
               "kd": round(agg["kd"] / agg["n"], 4), "bce": round(agg["bce"] / agg["n"], 4),
               "vis": round(agg["vis"] / agg["n"], 4), "lr": round(lr_at(step - 1), 6)}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            # CPU 上评估副本：避免与 GPU 训练显存碎片/峰值冲突（PyTorch 缓存在 8GB 卡上反复 OOM）
            import copy as _copy
            t0 = time.time()
            eval_model = _copy.deepcopy(model)
            eval_model.to("cpu").eval()
            hyps = evaluate(eval_model, eval_rows, tokens, "cpu", batch_size=8)
            del eval_model
            stats = cer_stats(refs, hyps)
            msg["eval"] = stats
            msg["examples"] = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[:5]]
            msg["eval_s"] = round(time.time() - t0, 1)
            if stats["cer_percent"] < best:
                best = stats["cer_percent"]
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": vars(args), "epoch": epoch}, STUDENT_DIR / f"student-{args.tag}-best.pt")
                msg["saved_best"] = True
        # 每轮覆盖保存最新权重，防 OOM/中断丢进度
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"state_dict": sd, "config": vars(args), "epoch": epoch}, ckpt)
        log["history"].append(msg)
        print(json.dumps(msg, ensure_ascii=False), flush=True)
        report.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"final best_eval_cer={best}% ckpt={ckpt} report={report}", flush=True)


if __name__ == "__main__":
    main()
