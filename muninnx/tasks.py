"""Task layer: one object that makes every experiment script backbone- and data-agnostic.

A Task bundles a velocity model acting on FLAT states (B, D), the noise shape, and the paper's
deviation metric d(a, b) = ||a - b||_F / sqrt(H). Point-based code (solvers, Muninn controller,
calibration, extrapolation policies, FewSteps samplers) then runs unchanged on:
  - 2D toys        (VelocityMLP checkpoints, D = 2, H = 1)
  - trajectory toy (muninnx.models.traj_backbones checkpoints, D = H * dim)
  - later Maze2D   (same interface)
"""
from dataclasses import dataclass

import torch
from torch.utils.flop_counter import FlopCounterMode

from muninnx.models.flat import CondFlatWrapper, FlatWrapper, flat_distance
from muninnx.models.mlp import VelocityMLP
from muninnx.models.traj_backbones import load_traj_model
from muninnx.utils.misc import load_checkpoint


@dataclass
class Task:
    model: torch.nn.Module  # flat velocity model: (B, D), t -> (B, D)
    D: int
    H: int
    name: str
    Dx: int = None            # conditional tasks: the first Dx coordinates are the plan, the rest the condition
    context: object = None    # conditional tasks: context(n, generator) -> (n, D - Dx) conditions

    def noise(self, n, device, generator=None):
        """Initial states. For conditional tasks: Gaussian noise for the plan, a random context (from the
        data) for the frozen condition coordinates, so every script gets conditioned samples unchanged."""
        if self.context is None:
            return torch.randn(n, self.D, device=device, generator=generator)
        x = torch.randn(n, self.Dx, device=device, generator=generator)
        return torch.cat([x, self.context(n, generator)], dim=1)

    def dist(self, a, b):
        if self.Dx is not None:
            a, b = a[:, : self.Dx], b[:, : self.Dx]
        return flat_distance(a, b, self.H)

    @torch.no_grad()
    def probe_cost(self, n=256):
        """Probe cost as a fraction of one forward pass (FLOP count)."""
        dev = next(self.model.parameters()).device
        g = torch.Generator(device=dev).manual_seed(12345)  # private RNG: must not shift the global stream
        x, t = self.noise(n, dev, generator=g), torch.rand(n, device=dev, generator=g)
        flops = []
        for fn in (lambda: self.model.probe(x, t) if hasattr(self.model, "probe")
                   else self.model.stem(self.model.embed_input(x, t)), lambda: self.model(x, t)):
            with FlopCounterMode(display=False) as fc:
                fn()
            flops.append(fc.get_total_flops())
        return flops[0] / flops[1]


def load_task(ckpt, device):
    cfg = torch.load(ckpt, map_location="cpu")["cfg"]
    if "arch" in cfg and cfg["model"].get("cond_dim", 0):  # conditional Maze2D planner
        from muninnx.data.maze2d import Maze2DWindows, window_context
        model, cfg = load_traj_model(ckpt, device)
        ds = Maze2DWindows(cfg["dataset"].split("-")[1], H=model.H, device=device)
        ctx = lambda n, g=None: window_context(ds.sample(n, generator=g))
        Dx = model.H * model.dim
        flat = CondFlatWrapper(model).eval()
        if cfg.get("objective") == "ddpm_x0":   # clean-sample predictor: shown to the VP samplers as eps (clipped x0)
            from muninnx.diffusion.ddpm import X0AsEps, cosine_alphabar
            flat = X0AsEps(flat, cosine_alphabar(cfg.get("T", 100)), Dx).to(device).eval()
        return Task(flat, D=Dx + model.cond_dim, H=model.H,
                    name=f"{cfg['dataset']}_{cfg['arch']}_cond", Dx=Dx, context=ctx)
    if "arch" in cfg:  # trajectory backbone
        model, cfg = load_traj_model(ckpt, device)
        return Task(FlatWrapper(model).eval(), D=model.H * model.dim, H=model.H, name=f"traj_{cfg['arch']}")
    model, cfg = load_checkpoint(ckpt, VelocityMLP, device)
    return Task(model.eval(), D=cfg["model"]["dim"], H=1, name=f"toy_{cfg.get('dataset', 'unknown')}")
