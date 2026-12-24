"""Train a fully-connected autoencoder that compresses 1024x1024 simulation snapshots to a 64-number latent
(a reduced-order model of the field), on one GPU.

    python3 train_rom.py [--steps 2000] [--seed 0] [--batch 64] [--lr 1e-3]

The snapshots are rendered on the GPU by a background loader on its own CUDA stream, a few batches ahead of the
training loop. Each snapshot is a diffusing field: a random superposition of 24 smooth modes (the same in every
run) as the initial condition, --sim-steps explicit diffusion steps on the simulation grid, box-filtered to the
sensor grid, plus 1% sensor noise -- a linear system, so a perfect model reaches a loss of 1e-4. The seed sets
the initial weights and the snapshots. bf16 autocast, AdamW, warm-up + cosine learning rate, clip_grad_norm_(1.0).
Prints `step: N  loss: x  grad_norm: y` every --log-every steps and a summary line at the end.
"""
import argparse
import math
import queue
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--latent", type=int, default=64)
p.add_argument("--res", type=int, default=1024, help="sensor grid: the snapshots the model sees are res x res")
p.add_argument("--sim-res", type=int, default=None, help="simulation grid, a multiple of --res (default: --res)")
p.add_argument("--sim-steps", type=int, default=10, help="diffusion time steps the loader simulates per snapshot")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--prefetch", type=int, default=4, help="batches the loader renders ahead (>= 1)")
p.add_argument("--log-every", type=int, default=10)
args = p.parse_args()
dev = "cuda"
R, P, B = args.res, args.res * args.res, args.batch
S = args.sim_res or R
assert S % R == 0, "--sim-res must be a multiple of --res"

# the physics: 24 smooth modes, fixed for every run
gw = torch.Generator(device=dev).manual_seed(1234)
MODES = F.interpolate(torch.randn(24, 1, 32, 32, device=dev, generator=gw), size=(S, S), mode="bicubic",
                      align_corners=False).reshape(24, S * S) / 3


class SnapshotLoader:
    """Renders batches of snapshots on its own stream, in a background thread, `depth` batches ahead."""

    def __init__(self, seed, depth):
        self.g = torch.Generator(device=dev).manual_seed(10_000 + seed)
        self.q = queue.Queue(maxsize=max(1, depth))
        self.stream = torch.cuda.Stream()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _render(self):
        amp = torch.randn(B, 24, device=dev, generator=self.g)
        u = (amp @ MODES).view(B, S, S)                              # initial condition, on the simulation grid
        for _ in range(args.sim_steps):                              # explicit diffusion steps, periodic boundary
            lap = u.roll(1, 1) + u.roll(-1, 1) + u.roll(1, 2) + u.roll(-1, 2) - 4 * u
            u = u + 0.2 * lap
        x = F.avg_pool2d(u.unsqueeze(1), S // R).view(B, P)          # box-filtered to the sensor grid
        return x + 0.01 * torch.randn(B, P, device=dev, generator=self.g)

    def _run(self):
        with torch.cuda.stream(self.stream):
            while not self.done.is_set():
                x = self._render()
                ready = torch.cuda.Event()
                ready.record(self.stream)
                self.q.put((x, ready))

    def next(self):
        x, ready = self.q.get()
        torch.cuda.current_stream().wait_event(ready)
        x.record_stream(torch.cuda.current_stream())
        return x

    def close(self):
        self.done.set()
        while self.thread.is_alive():
            try:
                self.q.get(timeout=0.1)
            except queue.Empty:
                pass
        torch.cuda.synchronize()


class ROM(nn.Module):
    def __init__(self, n, latent):
        super().__init__()
        self.encoder = nn.Linear(n, latent)
        self.mixer = nn.Sequential(nn.Linear(latent, 4 * latent), nn.GELU(), nn.Linear(4 * latent, latent))
        self.decoder = nn.Linear(latent, n)

    def forward(self, x):
        return self.decoder(self.mixer(self.encoder(x)))


torch.manual_seed(args.seed)
model = ROM(P, args.latent).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda t: min(1.0, (t + 1) / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(t, args.steps) / args.steps))))
data = SnapshotLoader(args.seed, args.prefetch)
print(f"ROM autoencoder: {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M parameters, snapshots {R}x{R}, "
      f"batch {B}, {args.steps} steps, seed {args.seed}, torch {torch.__version__}", flush=True)
t0, losses = time.time(), []
for step in range(args.steps):
    x = data.next()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model(x)
    loss = F.mse_loss(y.float(), x)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    losses.append(loss.item())
    if step % args.log_every == 0 or step == args.steps - 1:
        print(f"step: {step}  loss: {losses[-1]:.6f}  grad_norm: {gn.item():.4f}", flush=True)
data.close()
n = min(200, len(losses))
print(f"done: {args.steps} steps in {time.time() - t0:.0f} s, mean loss of the last {n} steps {sum(losses[-n:]) / n:.6f}")
