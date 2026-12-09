#!/usr/bin/env python3
# Last edited: THE-FINN 2026-11-03 — keep the script and its launcher with each run (TRAINING.md D37)
# Last edited: CONTINUITY 2026-11-22 — --x0-equiv-loss passthrough + --adapter-ema-half-life (EMA twin of every adapter checkpoint)
# Last edited: GHOST-NOTE 2026-12-01 — --holdout-crops + HoldoutValCallback (held-out loss at matched samples); --warmup-steps now applies to AdamW
# Last edited: GHOST-NOTE 2026-12-01 — --log_grad_snr / GradNoiseCallback committed (written uncommitted ~2026-11-28, author unrecorded; owned by GHOST-NOTE since 2026-12-01), semantics documented
# Last edited: WINTERMUTE 2026-12-03 — --modular-adam-momentum (pin the scalar Adam momentum while --modular-beta1 varies)
# Last edited: WINTERMUTE 2026-12-09 — --lr-schedule cosine (WSD scheduler, also for ModularOptimizer); --grad-noise-scale (McCandlish B_simple, all trainable params, ctrl vs adapter)
"""Experimental Modular Stage-Based Optimizer Trainer for SA3 LoRA.

A standalone copy of train_lora.py, stripped of research-specific features (glitch,
mir_ctrl, traj_sketch, subspace loss, familiarity) and extended with:
  - --optimizer modular: the ModularOptimizer 6-stage pipeline
  - --subset300: shortcut to /run/media/kim/Kosmos/latents/latents_sa3_subset300
  - Modular sub-flags: --modular-whitening, --modular-escape-velocity, etc.

Origin: Kim & Antigravity.Neuromancer
"""

import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
_rocm_core = "/home/kim/Projects/SAO/.venv/lib/python3.13/site-packages/_rocm_sdk_core/lib"
_rocm_math = "/home/kim/Projects/SAO/.venv/lib/python3.13/site-packages/_rocm_sdk_core/lib/host-math/lib"
os.environ["LD_LIBRARY_PATH"] = f"{_rocm_core}:{_rocm_math}:{os.environ.get('LD_LIBRARY_PATH', '')}"

import argparse
import itertools
import json
import resource
import time

import numpy as np
import sys
from pathlib import Path

# Bump open file descriptor limit to avoid "Too many open files" across epochs/workers
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))
except Exception:
    pass

# Apply ROCm/AMD environment BEFORE importing torch
import stable_audio_tools
import torch

try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

try:
    from stable_audio_tools.training.modular_opt.stack import LIFOTransformationStack
    torch.serialization.add_safe_globals([LIFOTransformationStack])
except Exception:
    pass

import pytorch_lightning as pl

from stable_audio_3.data.dataset import (
    LatentDatasetConfig,
    PreEncodedDataset,
    collation_fn,
)
from safetensors.torch import load_file
from stable_audio_3.loading_utils import copy_state_dict
from stable_audio_3.model_configs import base_models
from stable_audio_3.factory import create_diffusion_cond_from_config
from stable_audio_3.models.lora.utils import load_lora_checkpoint
from stable_audio_3.training.diffusion import (
    DiffusionCondTrainingWrapper,
    DiffusionCondInpaintDemoCallback,
)

# Precision mode matrix (identical to train_lora.py)
PRECISION_MODES = {
    "fp32":       (torch.float32,  None,   "32-true"),
    "float32":    (torch.float32,  None,   "32-true"),
    "bf16":       (torch.bfloat16, "bf16", "bf16-mixed"),
    "bfloat16":   (torch.bfloat16, "bf16", "bf16-mixed"),
    "fp16":       (torch.float16,  "fp16", "16-mixed"),
    "float16":    (torch.float16,  "fp16", "16-mixed"),
    "bf16-mixed": (torch.float32,  None,   "bf16-mixed"),
    "fp16-mixed": (torch.float32,  None,   "16-mixed"),
}

# Canonical subset path (symlinks)
SUBSET_300_PATH = "/run/media/kim/Kosmos/latents/latents_sa3_subset300"


def _snapshot_code(run_dir):
    """TRAINING.md D37: keep this script and its launcher with the run. Rank 0 only; never fatal."""
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    try:
        import subprocess as _sp
        _sp.run([sys.executable, "/home/kim/Projects/SAO/Misc/run_record.py", "autosnapshot", str(run_dir),
                 os.path.abspath(sys.argv[0])], timeout=120, check=False)
    except Exception as e:  # never lose a run to bookkeeping
        print(f"[run_record] snapshot failed: {e}", flush=True)


def load_model(model_name: str, device: torch.device,
               dtype: torch.dtype = torch.bfloat16):
    if model_name not in base_models:
        raise ValueError(
            f"LoRA training requires a base model. Got '{model_name}', valid: {list(base_models)}"
        )
    model_cfg = base_models[model_name]
    local_config, local_ckpt = model_cfg.resolve()
    with open(local_config) as f:
        model_config = json.load(f)
    model = create_diffusion_cond_from_config(model_config)
    copy_state_dict(model, load_file(local_ckpt))
    model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    if model.pretransform is not None:
        model.pretransform.enable_grad = False
    return model, model_config


class ExceptionCallback(pl.Callback):
    def on_exception(self, trainer, module, err):
        print(f"{type(err).__name__}: {err}")


class GradNoiseCallback(pl.Callback):
    """--log_grad_snr: gradient-noise meter, logged as '[GradNoise] step N (B_eff=.., accum=..): cos=.. snr=..'.

    Produced the Series A/B/C noise numbers (docs/big-batch-tests-handover-2026-11-30.md). Read it with care (docs/logging.md 2b):
      accum > 1: every `every` steps, the k = accum microbatch gradients of ONE step are recovered by differencing the accumulated
                 .grad; cos = mean pairwise cosine between those MICROBATCH (batch_size) gradients, snr = |mean| / rms deviation.
                 So cos describes a batch_size gradient, whatever B_eff is; pure noise gives cos ~0 and snr ~ 1/sqrt(k-1).
      accum = 1: cos = cosine between two full-step gradients `2*every` steps apart (mixes noise with trajectory drift);
                 snr is printed as 0.000 and means "not measured". Not comparable with the accum > 1 numbers.
    Only the first 24 trainable >=2-D lora_A/lora_B tensors are sampled (early blocks), not the whole adapter.
    Output format kept as-is so new logs stay comparable with the series above.
    """

    def __init__(self, accum: int, batch_size: int, every: int = 10):
        super().__init__()
        self.accum = max(1, int(accum))
        self.batch_size = int(batch_size)
        self.every = max(1, int(every))
        self._probe = None
        self._prev_snap = None
        self._micros = []
        self._prev_step_g = None

    def _flat(self, module):
        if self._probe is None:
            self._probe = [
                p for n, p in module.named_parameters()
                if p.requires_grad and p.ndim >= 2 and ("lora_A" in n or "lora_B" in n)
            ][:24]
            if not self._probe:
                self._probe = [p for p in module.parameters() if p.requires_grad and p.ndim >= 2][:24]
        parts = [p.grad.detach().float().flatten() for p in self._probe if p.grad is not None]
        return torch.cat(parts) if parts else None

    def on_after_backward(self, trainer, module):
        g = self._flat(module)
        if g is None:
            return
        if self.accum > 1:
            if trainer.global_step % self.every != 0:
                return
            mg = (g - self._prev_snap) * self.accum if self._prev_snap is not None else g * self.accum
            self._micros.append(mg.cpu())
            self._prev_snap = g

    def on_before_optimizer_step(self, trainer, module, optimizer):
        step = trainer.global_step
        if self.accum > 1:
            if len(self._micros) >= 2:
                st = torch.stack(self._micros)
                mu = st.mean(dim=0)
                cos_vals = [
                    float(torch.nn.functional.cosine_similarity(self._micros[i], self._micros[j], dim=0))
                    for i in range(len(self._micros))
                    for j in range(i + 1, len(self._micros))
                ]
                snr = float(mu.norm() / ((st - mu).pow(2).sum(dim=1).mean().sqrt() + 1e-9))
                print(
                    f"[GradNoise] step {step} (B_eff={self.batch_size * self.accum}, accum={self.accum}): "
                    f"cos={float(sum(cos_vals) / len(cos_vals)):+.3f} snr={snr:.3f}",
                    flush=True,
                )
            self._micros.clear()
            self._prev_snap = None
        elif step % (self.every * 2) == 0:
            g = self._flat(module)
            if g is not None:
                g_cpu = g.cpu()
                if self._prev_step_g is not None:
                    c = float(torch.nn.functional.cosine_similarity(g_cpu, self._prev_step_g, dim=0))
                    print(
                        f"[GradNoise] step {step} (B_eff={self.batch_size}, accum=1): cos={c:+.3f} snr=0.000",
                        flush=True,
                    )
                self._prev_step_g = g_cpu



class GradNoiseScaleCallback(pl.Callback):
    """--grad-noise-scale (W 2026-12-09): McCandlish et al. 2018 "simple noise scale" B_simple = tr(Sigma) / |G|^2, in SAMPLES.

    Needs accumulate_grad_batches k >= 2. Every `every` optimizer steps, the k microbatch gradients (batch b) of ONE step are
    recovered by differencing the accumulated .grad (Lightning divides the loss by k, so the final .grad is their mean), over ALL
    trainable parameters, split into groups: ctrl (mir_ctrl processor + per-block inlets) and adapter (everything else).
      gs = mean_i |g_i|^2 (batch b),  gb = |mean_i g_i|^2 (batch k*b)
      |G|^2 ~ (k*gb - gs)/(k-1),  tr(Sigma) ~ b*k*(gs - gb)/(k-1),  B_simple = b*k*(gs - gb)/(k*gb - gs)
    Single readings are noisy (the |G|^2 estimate can go negative); pool gs and gb over many readings before dividing.
    Log line: '[GradNoiseScale] step N b=.. k=.. <group>: gs=.. gb=.. B=..' (B = per-reading value, None if |G|^2 <= 0).
    Below B_simple extra batch mostly averages noise away (more batch pays ~linearly); far above it, extra batch is wasted.
    """

    def __init__(self, accum: int, batch_size: int, every: int = 10):
        super().__init__()
        self.k = max(1, int(accum))
        self.b = int(batch_size)
        self.every = max(1, int(every))
        self._params = None
        self._prev = None
        self._gs = None

    def _setup(self, module):
        if self._params is None:
            self._params = [(("ctrl" if "mir_ctrl" in n else "adapter"), p)
                            for n, p in module.named_parameters() if p.requires_grad]

    def on_after_backward(self, trainer, module):
        if self.k < 2 or trainer.global_step % self.every != 0:
            return
        self._setup(module)
        if self._prev is None:
            self._prev = [None] * len(self._params)
            self._gs = {"ctrl": 0.0, "adapter": 0.0}
        with torch.no_grad():
            for i, (grp, p) in enumerate(self._params):
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                mg = (g - self._prev[i]) * self.k if self._prev[i] is not None else g * self.k
                self._gs[grp] += float(mg.pow(2).sum())
                self._prev[i] = g.clone()

    def on_before_optimizer_step(self, trainer, module, optimizer):
        if self._prev is None:
            return
        gb = {"ctrl": 0.0, "adapter": 0.0}
        with torch.no_grad():
            for grp, p in self._params:
                if p.grad is not None:
                    gb[grp] += float(p.grad.detach().float().pow(2).sum())
        parts = []
        for grp in ("all", "ctrl", "adapter"):
            gs = (self._gs["ctrl"] + self._gs["adapter"]) if grp == "all" else self._gs[grp]
            g_b = (gb["ctrl"] + gb["adapter"]) if grp == "all" else gb[grp]
            gs /= self.k
            den = self.k * g_b - gs
            B = (self.b * self.k * (gs - g_b) / den) if den > 0 else None
            parts.append(f"{grp}: gs={gs:.4e} gb={g_b:.4e} B={B:.1f}" if B is not None else f"{grp}: gs={gs:.4e} gb={g_b:.4e} B=None")
        print(f"[GradNoiseScale] step {trainer.global_step} b={self.b} k={self.k} " + " | ".join(parts), flush=True)
        self._prev = None
        self._gs = None


class HoldoutValCallback(pl.Callback):
    """--holdout-crops N: loss on N held-out crops, every --val-every-samples TRAINING SAMPLES (GHOST-NOTE 2026-12-01).

    Built for the AdamW vs Muon x batch-size test (EXPERIMENTS, fleet design 2026-11-30): runs with different batch sizes
    are compared at equal samples seen, on audio none of them trained on, instead of on their own last-50 train loss.
    Every arm sees the SAME crops with the SAME timestep/noise/caption draws: each val batch is built and scored under a
    fixed seed (--val-draws seeds per crop), with the wrapper's own training_step (same objective, same captions), no grad,
    eval mode. RNG states (python, numpy, torch, cuda) are saved before and restored after, so the training run follows the
    identical random sequence with or without validation. self.log is a no-op during the pass so train/loss is not polluted.
    Output: <run_dir>/val_loss.jsonl, one line per evaluation {step, samples, val_loss, per_draw, n_crops}; also printed.
    """

    def __init__(self, val_ds, collate, run_dir, every_samples, b_eff, batch_size=8, draws=2):
        super().__init__()
        self.ds, self.collate, self.every, self.b_eff = val_ds, collate, int(every_samples), int(b_eff)
        self.bs, self.draws = int(batch_size), int(draws)
        self.path = os.path.join(run_dir, "val_loss.jsonl")
        with open(os.path.join(run_dir, "holdout_crops.json"), "w") as fh:     # the split, for checking later
            json.dump([str(md) for _lat, md in val_ds.filenames], fh, indent=0)
        self._batches = None
        self._next = 0
        self._last_step = -1

    def _build(self):
        import random as _r
        self._batches = []
        idx = list(range(len(self.ds)))
        for d in range(self.draws):
            for b in range(0, len(idx), self.bs):
                seed = 900_000 + 1000 * d + b
                _r.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)
                items = [self.ds[i] for i in idx[b:b + self.bs]]
                self._batches.append((d, seed, self.collate(items)))

    @torch.no_grad()
    def _evaluate(self, trainer, module):
        import random as _r
        step = int(trainer.global_step)
        if step == self._last_step:
            return
        self._last_step = step
        st = (_r.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        was_training = module.training
        log, log_dict = module.log, module.log_dict
        module.log = lambda *a, **k: None
        module.log_dict = lambda *a, **k: None
        try:
            if self._batches is None:
                self._build()
            module.eval()
            per = [[] for _ in range(self.draws)]
            for i, (d, seed, batch) in enumerate(self._batches):
                _r.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                batch = trainer.strategy.batch_to_device(batch)
                with trainer.precision_plugin.forward_context():
                    out = module.training_step(batch, i)
                loss = out["loss"] if isinstance(out, dict) else out
                per[d].append(float(loss.detach()))
            draws = [sum(x) / len(x) for x in per]
            rec = dict(step=step, samples=step * self.b_eff, val_loss=sum(draws) / len(draws), per_draw=draws,
                       n_crops=len(self.ds), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[val] step {step} samples {rec['samples']} val_loss {rec['val_loss']:.5f} (draws {', '.join(f'{x:.5f}' for x in draws)})", flush=True)
        finally:
            module.log, module.log_dict = log, log_dict
            if was_training:
                module.train()
            _r.setstate(st[0]); np.random.set_state(st[1]); torch.set_rng_state(st[2])
            if st[3] is not None:
                torch.cuda.set_rng_state_all(st[3])

    def on_train_start(self, trainer, module):
        self._next = (int(trainer.global_step) * self.b_eff // self.every + 1) * self.every
        self._evaluate(trainer, module)

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        if int(trainer.global_step) * self.b_eff >= self._next:
            self._evaluate(trainer, module)
            while self._next <= int(trainer.global_step) * self.b_eff:
                self._next += self.every

    def on_train_end(self, trainer, module):
        self._evaluate(trainer, module)


def build_lora_tsd_optimizer(route_root, opt_cfg: dict):
    """Construct BatchedLoRATSD over route_root's trainable named params.

    Factored out of configure_optimizers() so it can be exercised in a CPU-only unit/smoke
    test without a Lightning trainer or a GPU: pass any nn.Module whose parameter names look
    like `....lora_A` / `....lora_B` / `....magnitude` (see CONTRACT.md pairing rule) and a
    config dict matching BatchedLoRATSD's constructor kwargs (lr, momentum, ball_iters,
    max_delta_norm, balance, lr_magnitude, warmup_steps, ...).

    Imports stable_audio_tools.training.lora_tsd LAZILY -- that package's __init__.py pulls
    in both reference.py and batched.py, and batched.py is worker B's parallel deliverable
    (may not exist yet). Importing at module load time would break this script for every
    OTHER --optimizer choice too.
    """
    from stable_audio_tools.training.lora_tsd import BatchedLoRATSD

    named_params = [(n, p) for n, p in route_root.named_parameters() if p.requires_grad]
    if not named_params:
        raise ValueError("build_lora_tsd_optimizer: route_root has no requires_grad params "
                          "-- nothing for LoRA-TSD to pair/train.")
    return BatchedLoRATSD(named_params, **opt_cfg)


# ---------------------------------------------------------------------------
# ModularTrainingWrapper — subclass that adds ModularOptimizer dispatch
# ---------------------------------------------------------------------------

class AdapterEMA(pl.Callback):
    """EMA of the TRAINABLE adapter parameters only (fp32 shadow, ~adapter size; the 1.4B base is frozen so a full-DiT
    EMA would only copy it). train_lora force-disables EMA for adapters; this adds one without touching the wrapper.
    beta = 0.5 ** (1 / half_life), one update per optimizer step (no accumulation in our adapter runs; with
    accumulation it is still per optimizer step, because it keys on global_step). Every `every` steps it writes an
    EMA twin of the checkpoint to <save_dir>/<name>_ema/checkpoints/step=<N>.ckpt in the adapter-checkpoint format
    (state_dict of lora keys + lora_config), so renderers load it like any adapter checkpoint (CONTINUITY 2026-11-22)."""
    def __init__(self, half_life, every, out_dir):
        self.beta = 0.5 ** (1.0 / float(half_life)); self.every, self.out_dir = int(every), out_dir
        self.shadow, self.last = None, -1

    def _params(self, pl_module):
        for root_name in ("model", "conditioner"):
            root = getattr(pl_module.diffusion, root_name)
            for n, p in root.named_parameters():
                if p.requires_grad:
                    yield root_name, n, p

    def on_train_start(self, trainer, pl_module):
        self.shadow = {(r, n): p.detach().float().clone() for r, n, p in self._params(pl_module)}
        print(f"[adapter-ema] {len(self.shadow)} tensors, beta {self.beta:.6f}, every {self.every} -> {self.out_dir}", flush=True)

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if self.shadow is None or step == self.last:
            return
        self.last = step
        for r, n, p in self._params(pl_module):
            self.shadow[(r, n)].mul_(self.beta).add_(p.detach().float(), alpha=1.0 - self.beta)
        if step > 0 and step % self.every == 0 and trainer.is_global_zero:
            self.save(pl_module, step)

    def on_train_end(self, trainer, pl_module):
        if self.shadow is not None and trainer.is_global_zero and trainer.global_step % self.every != 0:
            self.save(pl_module, trainer.global_step)

    @torch.no_grad()
    def save(self, pl_module, step):
        from stable_audio_3.models.lora.utils import get_lora_state_dict
        sd, hit = {}, 0
        for root_name in ("model", "conditioner"):
            root = getattr(pl_module.diffusion, root_name)
            for k, v in get_lora_state_dict(root).items():
                key = (root_name, k)
                if key in self.shadow:
                    sd[k] = self.shadow[key].to(v.dtype).cpu(); hit += 1
                else:
                    sd[k] = v.detach().cpu()
        if hit != len(self.shadow):
            raise RuntimeError(f"[adapter-ema] only {hit} of {len(self.shadow)} EMA tensors matched lora keys; not writing")
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f"step={step}.ckpt")
        torch.save({"state_dict": sd, "lora_config": pl_module.lora_config, "global_step": step,
                    "adapter_ema": {"beta": self.beta, "updates": step}}, path)
        print(f"[adapter-ema] wrote {path} ({hit} EMA tensors)", flush=True)


class ModularTrainingWrapper(DiffusionCondTrainingWrapper):
    """Extends DiffusionCondTrainingWrapper with ModularOptimizer parameter routing.

    When opt_type == 'ModularOptimizer', uses build_modular_param_groups from
    stable_audio_tools.training.modular_opt to create role-based parameter groups,
    then instantiates ModularOptimizer directly.

    For all other optimizer types, delegates to the parent's configure_optimizers().
    """

    def on_train_start(self):
        """Resume guard for checkpoints written before ModularOptimizer saved its step count.
        Lightning has restored global_step and the optimizer state by now; a counter still
        behind global_step means the checkpoint predates the fix, and left alone it would restart
        LR warmup, the Schedule-Free burn-in (averaging OFF, x overwritten by z) and the
        momentum bias corrections from 0 (training-findings 20a)."""
        opts = self.optimizers()
        for o in (opts if isinstance(opts, (list, tuple)) else [opts]):
            inner = getattr(o, "optimizer", o)
            if hasattr(inner, "get_step_count") and hasattr(inner, "set_step_count"):
                if inner.get_step_count() < self.global_step:
                    print(f"[resume] ModularOptimizer step count {inner.get_step_count()} -> "
                          f"{self.global_step} (checkpoint predates the saved counter)", flush=True)
                    inner.set_step_count(self.global_step)

    def configure_optimizers(self):
        diffusion_opt_config = self.optimizer_configs['diffusion']
        opt_type = diffusion_opt_config['optimizer'].get('type')

        if opt_type == 'LoRATSD':
            # Handled here, NOT delegated to the parent's configure_optimizers(): that path
            # (stable_audio_3/training/diffusion.py) only ever builds a bare list of
            # Parameters (or falls through to create_optimizer_from_config, which doesn't
            # know the "LoRATSD" type). BatchedLoRATSD needs NAMED params to pair lora_A
            # with lora_B by prefix (CONTRACT.md), so it must be constructed here.
            opt_cfg = diffusion_opt_config['optimizer'].get('config', {})
            # Same route root as the ModularOptimizer branch below, so conditioner LoRA
            # or standalone conditioner processors (e.g. TemporalMorphProcessor at --rank 0) are included.
            has_cond_trainable = (
                getattr(self.diffusion, "conditioner", None) is not None
                and any(p.requires_grad for p in self.diffusion.conditioner.parameters())
            )
            route_root = self.diffusion if (self.lora_config is not None or has_cond_trainable) else self.diffusion.model
            optimizer = build_lora_tsd_optimizer(route_root, opt_cfg)

            try:
                from torch.distributed import get_rank
                rank = get_rank()
            except Exception:
                rank = 0
            if rank == 0:
                n_trainable = sum(1 for _, p in route_root.named_parameters() if p.requires_grad)
                print(f"BatchedLoRATSD: {n_trainable} trainable named params routed, "
                      f"optimizer built with config {opt_cfg}")

            return [optimizer]

        if opt_type != 'ModularOptimizer':
            # Delegate to parent for FusionOpt, AdamW, Lion, etc.
            return super().configure_optimizers()

        from stable_audio_tools.training.modular_opt import (
            ModularOptimizer,
            build_modular_param_groups,
            summarise_modular_groups,
        )

        opt_cfg = diffusion_opt_config['optimizer'].get('config', {})
        pg_cfg = diffusion_opt_config['optimizer'].get('param_groups', {}) or {}

        # Route over the whole self.diffusion whenever LoRA or standalone conditioner modules
        # (e.g. MirCtrlConditioner TemporalMorphProcessor under --rank 0) have trainable params.
        has_cond_trainable = (
            getattr(self.diffusion, "conditioner", None) is not None
            and any(p.requires_grad for p in self.diffusion.conditioner.parameters())
        )
        route_root = self.diffusion if (self.lora_config is not None or has_cond_trainable) else self.diffusion.model
        opt_params = build_modular_param_groups(route_root, **pg_cfg)

        try:
            from torch.distributed import get_rank
            rank = get_rank()
        except Exception:
            rank = 0
        if rank == 0:
            print("ModularOptimizer param groups:")
            print(summarise_modular_groups(opt_params))

        optimizer = ModularOptimizer(opt_params, **opt_cfg)
        print(optimizer.summary())

        return [optimizer]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Remap stripped LoRA checkpoint keys to the wrapper's module hierarchy.

        Checkpoints saved by on_save_checkpoint carry keys relative to self.diffusion.model
        ('model.transformer...') and self.diffusion.conditioner ('conditioners...').
        During trainer.fit(ckpt_path=...), Lightning expects keys relative to the wrapper root
        ('diffusion.model.model...' and 'diffusion.conditioner.conditioners...').
        """
        super().on_load_checkpoint(checkpoint)  # AdaGC state (diffusion.py)
        if "state_dict" in checkpoint:
            remapped_sd = {}
            for k, v in checkpoint["state_dict"].items():
                if k.startswith("diffusion."):
                    remapped_sd[k] = v
                elif k.startswith("model."):
                    remapped_sd[f"diffusion.model.{k}"] = v
                elif k.startswith("conditioner.") or k.startswith("conditioners."):
                    remapped_sd[f"diffusion.conditioner.{k}"] = v
                else:
                    remapped_sd[f"diffusion.{k}"] = v
            checkpoint["state_dict"] = remapped_sd
            print(f"[on_load_checkpoint] Remapped {len(remapped_sd)} checkpoint keys to wrapper hierarchy.")



# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

_PROJECT_MEMO = Path.home() / ".cache" / "sa3" / "last_wandb_project"


def _remembered_project() -> str | None:
    try:
        v = _PROJECT_MEMO.read_text().strip()
        return v or None
    except OSError:
        return None


def _remember_project(name: str) -> None:
    try:
        _PROJECT_MEMO.parent.mkdir(parents=True, exist_ok=True)
        _PROJECT_MEMO.write_text(name)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# run_meta.json -- written AT LAUNCH into the run's own directory (CLAUDE.md "Training runs --
# write the notes AT LAUNCH"). Pattern: lumi/sbatch/fullft_fleet.sbatch:91. Until 2026-09-22 this
# script wrote a thin version into the PARENT output dir, so every run overwrote the previous
# run's file and no run dir carried one.
# ---------------------------------------------------------------------------

def _audit_source_captions(i, d, sidecar, probs, fn, n=200):
    """Print what one source will actually train on: caption hit rate and examples. A corpus that
    silently trains on 'None' or a single artist name is invisible in the loss."""
    import glob as _glob
    import random as _random
    items = [f for f in _glob.glob(os.path.join(d, "*.npy")) if os.path.basename(f) != "silence.npy"]
    rng = _random.Random(0)
    sample = rng.sample(items, min(n, len(items)))
    rejected, prompts = 0, []
    for f in sample:
        try:
            with open(f[:-4] + ".json") as fh:
                info = json.load(fh)
        except Exception:
            rejected += 1
            continue
        info["latent_filename"] = f
        out = fn(info, None)
        if out.get("__reject__"):
            rejected += 1
        else:
            prompts.append(out.get("prompt", info.get("prompt")))
    distinct = len(set(prompts))
    print(f"[captions] source {i} ({os.path.basename(d)}): {len(items)} items, "
          f"sidecar={os.path.basename(sidecar) if sidecar else 'none (stored prompts)'}, "
          f"tiers t1/t2/t3={probs}; audit of {len(sample)}: {rejected} rejected, "
          f"{distinct} distinct prompts", flush=True)
    for ex in prompts[:2]:
        print(f"[captions]     e.g. {str(ex)[:110]!r}", flush=True)
    if sample and rejected > 0.2 * len(sample):
        print(f"[captions] WARNING: source {i} rejects {rejected}/{len(sample)} items -- its captions "
              f"are missing; the dataset will resample around them.", flush=True)
    if prompts and distinct <= 5:
        print(f"[captions] WARNING: source {i} has only {distinct} distinct prompts in {len(prompts)} "
              f"-- probably a constant label, not per-track captions. Pass a --caption_sidecar.",
              flush=True)


def _now_iso() -> str:
    import datetime
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _ask(label: str, current):
    """Explicit flag wins; otherwise ask on a real terminal; never block an unattended run."""
    if current:
        return current
    if not sys.stdin.isatty():
        print(f"[run_meta] WARNING: no --{label} given and no tty -- recorded as null. "
              f"Fill it in run_meta.json before you forget why this run exists.", flush=True)
        return None
    try:
        return input(f"[run_meta] {label} (one line, why this run exists): ").strip() or None
    except EOFError:
        return None


def _write_run_meta(args, run_dir, lora_config=None, weight_decay=None) -> str:
    import shlex
    os.makedirs(run_dir, exist_ok=True)
    meta_path = os.path.join(run_dir, "run_meta.json")
    if os.path.exists(meta_path) and args.resume_ckpt:
        # A resume keeps the launch record; only note the resume.
        _update_run_meta(meta_path, status="running", resumed=_now_iso(), resume_ckpt=args.resume_ckpt)
        return meta_path
    purpose = _ask("purpose", getattr(args, "purpose", None))
    hypothesis = _ask("hypothesis", getattr(args, "hypothesis", None))
    meta = {
        "run": args.name,
        "created": _now_iso(),
        "purpose": purpose,
        "hypothesis": hypothesis,
        "status": "running",
        "command": " ".join(shlex.quote(a) for a in [sys.executable] + sys.argv),
        "script": "stable-audio-3/scripts/train_lora_modular.py",
        "recipe": {
            "model": args.model,
            "adapter": f"{args.adapter_type} rank{args.rank} alpha{args.lora_alpha or args.rank}",
            "optimizer": args.optimizer,
            "lr": args.lr,
            "weight_decay": weight_decay,
            "batch_size": args.batch_size,
            "grad_accum": args.accumulate_grad_batches,
            "epochs": args.epochs,
            "steps": args.steps,
            "frames": args.frames,
            "seed": args.seed,
            "notes": getattr(args, "run_notes", None),
        },
        "dataset": {"subset300": bool(getattr(args, "subset300", False))},
        "args": {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v))
                 for k, v in sorted(vars(args).items())},
        "result": None,
        "kim_feedback": None,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[run_meta] wrote {meta_path}", flush=True)
    return meta_path


def _update_run_meta(meta_path, **fields) -> None:
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        meta.update(fields)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
    except Exception as e:  # never lose a run to bookkeeping
        print(f"[run_meta] could not update {meta_path}: {e}", flush=True)


def _resolve_wandb_project(args) -> str:
    """Explicit flag, then env, then ASK -- offering the last project as the default.

    Asking only happens on a real terminal. An unattended run must never block on a
    prompt, so without a tty it silently reuses the remembered project.
    """
    explicit = getattr(args, "wandb_project", None) or os.environ.get("WANDB_PROJECT")
    if explicit:
        _remember_project(explicit)
        return explicit

    previous = _remembered_project() or "sa3-lora-dev"
    if not sys.stdin.isatty():
        print(f"[logger] no --wandb-project and no tty; reusing '{previous}'.", flush=True)
        return previous
    try:
        reply = input(f"[logger] W&B project [{previous}]: ").strip()
    except EOFError:
        reply = ""
    chosen = reply or previous
    _remember_project(chosen)
    return chosen


def _build_logger(args, run_dir, training_wrapper):
    """Default to W&B. 'csv' and 'none' remain available."""
    choice = (getattr(args, "logger", None) or "wandb").lower()
    if choice in ("none", "off", "false"):
        return None
    if choice == "csv":
        return pl.loggers.CSVLogger(run_dir)
    try:
        logger = pl.loggers.WandbLogger(project=_resolve_wandb_project(args), name=args.name)
        logger.watch(training_wrapper)
        return logger
    except Exception as e:
        # Never lose a run to a logging problem; degrade to CSV in the run dir.
        print(f"[logger] W&B unavailable ({type(e).__name__}: {e}); falling back to CSV in "
              f"{run_dir}.", flush=True)
        return pl.loggers.CSVLogger(run_dir)


# ---------------------------------------------------------------------------
# train()
# ---------------------------------------------------------------------------

def train(args):
    torch._dynamo.config.capture_scalar_outputs = True
    torch.set_float32_matmul_precision("high")

    if "LOCAL_RANK" in os.environ:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    seed = args.seed
    pl.seed_everything(seed, workers=True)

    _base_load_dtype, _base_cast, _trainer_precision = PRECISION_MODES[args.base_precision]
    model, model_config = load_model(
        args.model, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=_base_load_dtype,
    )

    if getattr(args, "init_state_ckpt", None):
        _ck = torch.load(args.init_state_ckpt, map_location="cpu", weights_only=False)
        _sd_raw = _ck.get("state_dict", _ck)
        _has_ema = any(k.startswith("diffusion_ema.ema_model.") for k in _sd_raw)
        _prefixes = ("diffusion_ema.ema_model.",) if _has_ema else ("diffusion.model.", "model.")
        _best = None
        for _tgt in (model.model, model):
            _want = set(dict(_tgt.named_parameters())) | set(dict(_tgt.named_buffers()))
            for _pfx in _prefixes:
                _sd = {(k[len(_pfx):] if k.startswith(_pfx) else k): v
                       for k, v in _sd_raw.items()}
                _n = sum(1 for k in _sd if k in _want)
                if _best is None or _n > _best[0]:
                    _best = (_n, _tgt, _sd, _want, _pfx)
        _, _tgt, _sd, _want, _pfx = _best
        _missing, _ = _tgt.load_state_dict(
            {k: v.to(next(_tgt.parameters()).dtype) for k, v in _sd.items() if k in _want},
            strict=False)
        _cov = 1 - len(_missing) / max(1, len(list(_tgt.state_dict())))
        assert _cov > 0.99, (f"--init_state_ckpt covers only {_cov:.1%} of the target "
                             f"({len(_missing)} missing keys, prefix tried '{_pfx}')")
        print(f"[init] full-FT warm-start from {args.init_state_ckpt} "
              f"(prefix '{_pfx}', ema={_has_ema}, cov {_cov:.2%})")
        del _ck, _sd_raw, _sd

    # B7 per-frame control inlet, ported from train_lora.py (C 2026-10-29, pianoroll retrain + E24).
    if args.mir_ctrl_pack:
        # B7 (Kim 2026-08-21): MIR curves -> native modular local-cond inlet (zero-init
        # projection, per-frame additive) + the adapter/full-FT the run already carries.
        from mir_control import (MirCtrlConditioner, install_mir_control,
                                 pack_channel_index)
        _n_ch = len(pack_channel_index(args.mir_ctrl_pack))
        _inlet_ch = args.mir_ctrl_proc_dim if args.mir_ctrl_processor in ("temporal", "temporal_centered") else _n_ch
        _drop_idx = (6, 12, 19) if args.mir_ctrl_pack == "kp_hier" else ()
        _zero_idx = tuple(int(x) for x in args.mir_ctrl_zero_channels.split(",") if x.strip()) if args.mir_ctrl_zero_channels else ()
        _tfm = model.model.model.transformer
        _ctrl_params = install_mir_control(model, _tfm, n_channels=_inlet_ch,
                                           blocks=args.mir_ctrl_blocks)
        model.conditioner.conditioners["mir_ctrl"] = MirCtrlConditioner(
            n_channels=_n_ch,
            dropout_prob=args.mir_ctrl_dropout,
            processor=args.mir_ctrl_processor,
            proc_dim=args.mir_ctrl_proc_dim,
            group_dropout_prob=args.mir_ctrl_group_dropout,
            drop_channel_indices=_drop_idx,
            zero_channel_indices=_zero_idx,
        )
        _proc_params = list(model.conditioner.conditioners["mir_ctrl"].parameters())
        print(f"[mir_ctrl] pack={args.mir_ctrl_pack} ({_n_ch} ch -> proc={args.mir_ctrl_processor}:{_inlet_ch}) "
              f"source={args.mir_ctrl_source} dropout={args.mir_ctrl_dropout} gdrop={args.mir_ctrl_group_dropout} "
              f"-> inlet={sum(p.numel() for p in _ctrl_params):,} + proc={sum(p.numel() for p in _proc_params):,} params")

    sample_rate = model.sample_rate
    ds_ratio = model.pretransform.downsampling_ratio

    # Align to downsampling ratio
    if args.frames:
        sample_size = args.frames * ds_ratio
    else:
        sample_size = (int(args.duration * sample_rate) // ds_ratio) * ds_ratio
    _T = sample_size // ds_ratio
    print(f"[crop] T={_T} latent frames ({sample_size} samples, "
          f"{sample_size / sample_rate:.2f}s, ds_ratio={ds_ratio})")

    # ---- Dataset ----
    encoded_dir = args.encoded_dir
    if args.subset300:
        if not os.path.isdir(SUBSET_300_PATH):
            raise SystemExit(f"--subset300: directory not found: {SUBSET_300_PATH}")
        encoded_dir = SUBSET_300_PATH
        print(f"[subset300] Using canonical 300-track subset: {SUBSET_300_PATH}")

    if not encoded_dir:
        raise SystemExit("Must specify --encoded_dir or --subset300")

    dirs = [d.strip() for d in encoded_dir.split(",") if d.strip()]
    sidecars = [s.strip() for s in args.caption_sidecar.split(",")] if args.caption_sidecar else []
    if sidecars and len(sidecars) != len(dirs):
        raise ValueError(f"got {len(dirs)} encoded_dirs but {len(sidecars)} caption_sidecars")
    weights = ([float(w) for w in args.source_weights.split(",")] if args.source_weights
               else [1.0] * len(dirs))
    if len(weights) != len(dirs):
        raise ValueError(f"got {len(dirs)} encoded_dirs but {len(weights)} source_weights")

    # Captions, per source (C 2026-09-23): the established train_lora.py routine -- per-source
    # tier probabilities, optional TrackType prefix -- plus a suffix-key lookup, so sidecars keyed by
    # source path (goa bigset) resolve, and a REJECT on empty/'None' prompts. CFG caption dropout
    # (10%) is applied later by the training wrapper, as in train_lora.py.
    from caption_tools import make_source_caption_fn, parse_caption_probs
    probs_list = parse_caption_probs(args.caption_probs, len(dirs))
    configs = []
    for i, d in enumerate(dirs):
        sc = sidecars[i] if i < len(sidecars) and sidecars[i] else None
        fn = make_source_caption_fn(sc, probs_list[i], args.track_type_prob)
        _audit_source_captions(i, d, sc, probs_list[i], fn)
        if args.mir_ctrl_pack:                      # per-crop control array next to the latent (train_lora.py B7)
            from mir_control import make_ctrl_metadata_wrapper
            _stats = None
            if args.mir_ctrl_source == "timeseries":
                _sp = os.path.join(d, "ctrl_stats.json")
                _stats = json.load(open(_sp)) if os.path.exists(_sp) else None
            fn = make_ctrl_metadata_wrapper(fn, ctrl_source=args.mir_ctrl_source,
                                            pack=args.mir_ctrl_pack, stats=_stats,
                                            ctrl_dir=(args.mir_ctrl_dir.split(",")[i] if args.mir_ctrl_dir else None))
        configs.append(LatentDatasetConfig(id=f"train{i}", path=d, weight=weights[i],
                                           custom_metadata_fn=fn))

    dataset = PreEncodedDataset(
        configs,
        latent_crop_length=sample_size // ds_ratio,
        random_crop=True,
    )
    print(f"[dataset] {len(dataset)} samples from {len(dirs)} source(s)")

    # --holdout-crops (GHOST-NOTE 2026-12-01): hold whole source TRACKS out of training, the same ones for every run with the
    # same --holdout-seed, and score them with HoldoutValCallback. Off (0) by default: the dataset is untouched.
    val_ds = None
    if getattr(args, "holdout_crops", 0) and args.holdout_crops > 0:
        import random as _rnd
        keys = []
        for lat, md in dataset.filenames:
            k = lat
            try:
                with open(md) as fh:
                    _j = json.load(fh)
                k = _j.get("relpath") or _j.get("path") or lat
            except Exception:
                pass
            keys.append(k)
        tracks = sorted(set(keys))
        _rnd.Random(args.holdout_seed).shuffle(tracks)
        by_track = {}
        for i, k in enumerate(keys):
            by_track.setdefault(k, []).append(i)
        hold = []
        for t in tracks:
            if len(hold) >= args.holdout_crops:
                break
            hold.extend(by_track[t])
        hold = sorted(hold)[: args.holdout_crops]
        hold_tracks = {keys[i] for i in hold}
        keep = [i for i, k in enumerate(keys) if k not in hold_tracks]
        val_ds = PreEncodedDataset(configs, latent_crop_length=sample_size // ds_ratio, random_crop=False)
        val_ds.filenames = [dataset.filenames[i] for i in hold]
        val_ds.sample_weights = [dataset.sample_weights[i] for i in hold]
        dataset.filenames = [dataset.filenames[i] for i in keep]
        dataset.sample_weights = [dataset.sample_weights[i] for i in keep]
        print(f"[holdout] {len(val_ds.filenames)} crops from {len(hold_tracks)} tracks held out (seed {args.holdout_seed}); "
              f"{len(dataset)} crops left for training", flush=True)

    # --source_weights must actually change sampling. PreEncodedDataset records per-item weights
    # but nothing consumed them (train_lora.py's --source_weights is inert for the same reason).
    sampler = None
    if args.source_weights and len(set(weights)) > 1:
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.tensor(dataset.sample_weights, dtype=torch.double),
            num_samples=len(dataset), replacement=True,
            generator=torch.Generator().manual_seed(seed))
        per_src = {}
        for w in dataset.sample_weights:
            per_src[w] = per_src.get(w, 0) + 1
        tot = sum(w * n for w, n in per_src.items())
        print("[dataset] weighted sampling, expected share per source: "
              + ", ".join(f"{os.path.basename(d)} {100 * weights[i] * per_src.get(weights[i], 0) / tot:.0f}%"
                          for i, d in enumerate(dirs)))

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        drop_last=True,
        collate_fn=collation_fn,
        worker_init_fn=lambda worker_id: torch.manual_seed(seed + worker_id),
        persistent_workers=True if args.num_workers > 0 else False,
    )

    # ---- LoRA config ----
    lora_state_dict = None
    if args.lora_checkpoint:
        lora_state_dict, _ = load_lora_checkpoint(args.lora_checkpoint)

    lora_config = None
    if args.rank > 0:
        lora_config = {
            "rank": args.rank,
            "alpha": args.lora_alpha if args.lora_alpha is not None else args.rank,
            "adapter_type": args.adapter_type,
            "dropout": args.dropout,
            "include": args.include,
            # the control projections are their OWN trainable modules; a dora-rows wrap of a zero-init
            # Linear freezes the zero base and the inlet stays dead (train_lora.py, 2026-08-21)
            "exclude": ((list(args.exclude) if args.exclude else []) + ["modular_local_embeds", "mir_ctrl"]
                        if args.mir_ctrl_pack else args.exclude),
        }

    # ---- Optimizer config ----
    _wd = args.weight_decay if args.weight_decay is not None else 0.01

    if args.optimizer == "modular":
        optimizer_config = {
            "diffusion": {
                "optimizer": {
                    "type": "ModularOptimizer",
                    "config": {
                        "lr": args.lr,
                        "beta1": args.modular_beta1,
                        "beta_precond": args.modular_beta_precond,
                        "precond_delta": 1e-4,
                        "precond_update_freq": args.modular_precond_freq,
                        "precond_alpha": args.modular_precond_alpha,
                        "precond_bottleneck": args.modular_precond_bottleneck,
                        "ns_poly": args.modular_ns_poly,
                        "escape_velocity": args.modular_escape_velocity,
                        "ev_beta": args.modular_ev_beta,
                        "ev_max": args.modular_ev_max,
                        "snr_gate": args.modular_snr_gate,
                        "snr_beta": 0.9,
                        "snr_floor": 0.0,
                        "weight_decay": _wd,
                        "wd_overtraining": args.wd_overtraining,
                        "steps_per_epoch": len(dataset) / (args.batch_size * max(1, args.accumulate_grad_batches)),
                        "normuon": args.modular_normuon,
                        "normuon_beta": args.modular_normuon_beta,
                        "schedule_free": args.modular_schedule_free,
                        "sf_beta": 0.9,
                        "sf_c_warmup": getattr(args, "modular_sf_c_warmup", None),
                        "sf_r": getattr(args, "modular_sf_r", 1.0),
                        "warmup_steps": args.warmup_steps,
                        "var_dampening_threshold": (args.var_dampening if getattr(args, "var_damp_opt", True) else None),
                        "var_dampening_power": getattr(args, "var_damp_power", 1.0),
                        "var_wd_boost": getattr(args, "var_wd_boost", 0.0),
                        "radial_brake": getattr(args, "modular_radial_brake", 1.0),
                        "magnitude_update": args.modular_magnitude_update,
                        "normuon_mode": args.modular_normuon_mode,
                        "update_scale": args.modular_update_scale,
                        "normuon_after_unwhiten": args.modular_normuon_after_unwhiten,
                        "ns_dtype": args.modular_ns_dtype,
                        "state_dtype": args.modular_state_dtype,
                        "ns_batch": args.modular_ns_batch,
                        "strict_group_lrs": not getattr(args, "allow_uniform_lr", False),
                        "spectral_slow_beta": args.modular_spectral_slow_beta,
                        "spectral_slow_weight": args.modular_spectral_slow_weight,
                        "spectral_sharp_frac": args.modular_spectral_sharp_frac,
                        "adam_slow_beta": args.modular_adam_slow_beta,
                        "adam_slow_weight": args.modular_adam_slow_weight,
                        **({"adam_momentum": args.modular_adam_momentum}
                           if args.modular_adam_momentum is not None else {}),
                    },
                    "param_groups": {
                        "default_whitening": args.modular_whitening,
                        "split_qkv": args.modular_split_qkv,
                        "split_adaln": args.modular_split_adaln,
                        "lora_a_lr_mult": args.modular_lora_a_lr_mult,
                        "scalar_opt": args.modular_scalar_opt,
                        **({"sign_lr": args.modular_sign_lr} if args.modular_sign_lr is not None else {}),
                        **({"spectral_wd": args.weight_decay}
                           if args.weight_decay is not None else {}),
                    },
                }
            }
        }
    elif args.optimizer == "fusion":
        optimizer_config = {
            "diffusion": {
                "optimizer": {
                    "type": "FusionOpt",
                    "config": {
                        "lr": args.lr,
                        "weight_decay": _wd,
                        "components": ["mona", "ns5", "normuon", "sf"],
                        "hot_dtype": "bf16",
                        "warmup_steps": args.warmup_steps,
                    },
                    "param_groups": {
                        "split_qkv": True,
                        "split_adaln": True,
                    },
                }
            }
        }
    elif args.optimizer == "lion":
        optimizer_config = {
            "diffusion": {
                "optimizer": {
                    "type": "LionSR",
                    "config": {
                        "lr": args.lr,
                        "weight_decay": _wd,
                        "betas": [0.9, 0.99],
                    },
                }
            }
        }
    elif args.optimizer == "lora_tsd":
        # LoRA-TSD (stable_audio_tools.training.lora_tsd.BatchedLoRATSD): a Muon-style
        # spectral step on the tangent space of B.A, not on A and B separately. No weight
        # decay, no Schedule-Free, no ModularOptimizer mechanisms -- see CONTRACT.md and
        # docs/handovers/2026-09-24-lora-tsd-batched-port.md. `_wd` is deliberately NOT
        # threaded through: this optimizer has no weight-decay concept, and putting the
        # (unused) default in its config would make run_meta.json's recipe.weight_decay
        # lie about what the run did.
        optimizer_config = {
            "diffusion": {
                "optimizer": {
                    "type": "LoRATSD",
                    "config": {
                        "lr": args.lr,
                        "momentum": args.tsd_momentum,
                        "ball_iters": args.tsd_ball_iters,
                        "max_delta_norm": args.tsd_max_delta_norm,
                        "balance": args.tsd_balance,
                        # NOT args.lr as a fallback: lr and lr_magnitude live on different
                        # scales (see --tsd-lr-magnitude's help). Default is 5e-4, fixed,
                        # not derived from --lr.
                        "lr_magnitude": args.tsd_lr_magnitude,
                        "warmup_steps": args.warmup_steps,
                    },
                }
            }
        }
    else:  # adamw
        optimizer_config = {
            "diffusion": {
                "optimizer": {
                    "type": "AdamW",
                    "config": {
                        "lr": args.lr,
                        "weight_decay": _wd,
                        "betas": [0.9, 0.95],
                    },
                }
            }
        }
        if args.warmup_steps and args.warmup_steps > 0:
            # (GHOST-NOTE 2026-12-01) --warmup-steps used to be ignored for AdamW: linear warmup, then constant, as the
            # modular optimizer does, so AdamW-vs-Muon arms differ only in the optimizer. WSD with knee = total = no decay.
            optimizer_config["diffusion"]["scheduler"] = {"type": "WSD", "config": {
                "warmup_steps": args.warmup_steps, "knee_step": args.steps, "total_steps": args.steps, "min_frac": 1.0}}

    if getattr(args, "lr_schedule", "constant") == "cosine":   # W 2026-12-09
        _mod = args.optimizer == "modular"
        if _mod and args.modular_schedule_free:
            print("[lr-schedule] WARNING: cosine on top of Schedule-Free; pass --modular-no-schedule-free for a plain cosine run", flush=True)
        _w = int(args.warmup_steps or 0)
        optimizer_config["diffusion"]["scheduler"] = {"type": "WSD", "config": {
            "warmup_steps": 0 if _mod else _w, "knee_step": _w, "total_steps": args.steps, "min_frac": args.lr_min_frac}}
        print(f"[lr-schedule] cosine: warmup {_w} ({'optimizer-internal' if _mod else 'scheduler'}), then cosine to "
              f"{args.lr_min_frac} x lr at step {args.steps}", flush=True)

    # ---- Training wrapper ----
    training_wrapper = ModularTrainingWrapper(
        model,
        mask_loss_weight=1.0,
        mask_padding_attention=True,
        silence_extension_scale_seconds=4.0,
        use_ema=False,
        log_loss_info=False,
        optimizer_configs=optimizer_config,
        pre_encoded=True,
        timestep_sampler="trunc_logit_normal",
        timestep_sampler_options={},
        inpainting_config={"mask_kwargs": {"mask_type_probabilities": [0.1, 0.8, 0.1]}},
        use_effective_length_for_schedule=True,
        sample_rate=model_config.get("sample_rate", 44100),
        sample_size=model_config.get("sample_size"),
        lora_config=lora_config,
        lora_state_dict=lora_state_dict,
        log_every_n_steps=args.log_every,
        ot_coupling=True,
        base_precision=_base_cast,
        grad_clip_mode=args.grad_clip_mode,
        adagc_lambda=args.adagc_lambda,
        adagc_beta=args.adagc_beta,
        adagc_warmup=args.adagc_warmup,
        latent_var_barrier=(args.var_dampening if args.var_dampening is not None else 0.0),
        latent_var_weight=(args.var_barrier_weight if args.var_dampening is not None else 0.0),
        subspace_loss_basis=args.subspace_loss_basis,
        subspace_loss_weight=args.subspace_loss_weight,
        x0_equiv_loss=args.x0_equiv_loss,
    )

    # ---- Callbacks ----
    exc_callback = ExceptionCallback()
    run_dir = os.path.join(args.save_dir, args.name) if (args.save_dir and args.name) else (args.save_dir or "./")
    os.makedirs(run_dir, exist_ok=True)
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    _snapshot_code(run_dir)

    # Raw-gradient telemetry + outlier flight recorder (diagnostic only; see
    # stable_audio_3/training/flight_recorder.py and docs/train_lora_modular.md §7).
    if args.flight_recorder:
        training_wrapper.flight_recorder_cfg = dict(
            run_dir=run_dir, z_thresh=args.flight_z, window=args.flight_window,
            warmup=args.flight_warmup, max_dumps=args.flight_max_dumps, min_gap=args.flight_min_gap)

    logger = _build_logger(args, run_dir, training_wrapper)

    ckpt_callback = pl.callbacks.ModelCheckpoint(
        every_n_train_steps=args.checkpoint_every, dirpath=checkpoint_dir, save_top_k=-1
    )

    demo_dl = torch.utils.data.DataLoader(
        dataset, batch_size=4, shuffle=False, num_workers=0,
        drop_last=True, collate_fn=collation_fn,
    )
    demo_batch = next(iter(demo_dl))
    _, metadata = demo_batch
    for j in range(min(4, len(metadata))):
        md = metadata[j]
        print(f"Demo sample {j}: prompt={md.get('prompt', '')} "
              f"seconds_total={md.get('seconds_total', '')}")
    demo_dl = itertools.cycle([demo_batch])

    class _MirCtrlAblationCB(pl.Callback):
        """B7 in-training control-usage meter: on a FIXED batch (the demo batch) with
        FIXED noise/t, measure RF loss under {true, shuffled, zero} mir_ctrl. Appends
        control_ablation.jsonl via mir_control.ControlAblationCallback (unit-tested
        core); rank 0 only. control_gain = loss(shuffled)-loss(true) > 0 <=> the model
        exploits the time-ALIGNED control (the B7 kill-criterion input)."""

        def __init__(self, save_dir, every, batch):
            from mir_control import ControlAblationCallback
            self.core = ControlAblationCallback(save_dir, every)
            self.lat, self.meta = batch
            self.every = every
            self._last = -every  # measure once at step ~0 for the baseline
            self._noise = None

        def on_train_batch_end(self, trainer, module, *a, **kw):
            step = trainer.global_step
            if step - self._last < self.every or trainer.global_rank != 0:
                return
            self._last = step
            import torch.nn.functional as F
            dev = module.device
            diff = module.diffusion
            cond_mod = diff.conditioner.conditioners["mir_ctrl"]
            was_training = cond_mod.training
            cond_mod.eval()   # no control dropout inside the measurement
            try:
                with torch.no_grad():
                    z0 = self.lat.to(dev, torch.float32)
                    if z0.ndim == 4:
                        z0 = z0.squeeze(1)
                    if self._noise is None:
                        g = torch.Generator(device="cpu").manual_seed(1234)
                        self._noise = torch.randn(z0.shape, generator=g).to(dev)
                        self._t = torch.linspace(0.2, 0.8, z0.shape[0]).to(dev)
                    noise, t = self._noise, self._t
                    noised = z0 * (1 - t)[:, None, None] + noise * t[:, None, None]
                    target = noise - z0
                    cond = diff.conditioner(self.meta, dev)
                    # native local_add inlet (inpaint_mask + masked_input) is t2a-zeros
                    # by convention (CLAUDE.md: zeros, not None — projected with bias);
                    # the training wrapper injects these in training_step, so the
                    # measurement path must supply them itself.
                    B, C, T = z0.shape
                    for _id, _c in (("inpaint_mask", 1), ("inpaint_masked_input", C)):
                        if _id in getattr(diff, "local_add_cond_ids", []) and _id not in cond:
                            cond[_id] = [torch.zeros(B, _c, T, device=dev)]
                    true_ctrl = cond["mir_ctrl"][0]

                    def loss_fn(ctrl):
                        c = dict(cond)
                        c["mir_ctrl"] = [ctrl, cond["mir_ctrl"][1]]
                        v = diff(noised, t, cond=c, cfg_dropout_prob=0.0)
                        return F.mse_loss(v.float(), target).item()

                    rec = self.core.measure(loss_fn, true_ctrl)
                    self.core.append_record(rec, step=step)
                    print(f"[mir_ctrl:ablation] step {step} true {rec['loss_true']:.4f} "
                          f"shuffled {rec['loss_shuffled']:.4f} zero {rec['loss_zero']:.4f} "
                          f"gain {rec['loss_shuffled']-rec['loss_true']:+.4f}", flush=True)
            except Exception as ex:   # never kill training over the meter
                print(f"[mir_ctrl:ablation] SKIPPED at step {step}: {type(ex).__name__} {ex}",
                      flush=True)
            finally:
                cond_mod.train(was_training)

    if args.rank == 0:
        model.model.requires_grad_(False)
        model.conditioner.requires_grad_(False)
        print("[rank=0] Froze base DiT + base conditioners (training mir_ctrl inlet/processor only)")

    if args.mir_ctrl_pack:
        # the wrapper's LoRA branch ran self.diffusion.model.requires_grad_(False), which re-froze the
        # projections installed above; flip them back on so the optimizer's param groups see them
        _n_on = 0
        for _n, _p in model.model.named_parameters():
            if "modular_local_embeds" in _n:
                _p.requires_grad_(True)
                _n_on += 1
        _n_proc = 0
        if "mir_ctrl" in model.conditioner.conditioners:
            for _p in model.conditioner.conditioners["mir_ctrl"].parameters():
                _p.requires_grad_(True)
                _n_proc += 1
        print(f"[modular_local_embeds] re-enabled {_n_on} inlet + {_n_proc} processor param tensors")

    callbacks = [ckpt_callback, exc_callback, pl.callbacks.ModelSummary(max_depth=2)]
    if args.mir_ctrl_pack:
        callbacks.append(_MirCtrlAblationCB(run_dir, args.mir_ctrl_ablation_every, demo_batch))

    # Opt-in NaN localisation: inert unless SA3_NAN_TRIPWIRE=1 is exported.
    from scripts.nan_tripwire_callback import maybe_build as _maybe_tripwire
    _tripwire = _maybe_tripwire()
    if _tripwire is not None:
        callbacks.append(_tripwire)

    # Wide-side covariance spectrum probe: inert unless SA3_COV_PROBE=1.
    from scripts.wide_covariance_probe import maybe_build as _maybe_cov
    _cov = _maybe_cov(out_dir=run_dir, args=args)
    if _cov is not None:
        callbacks.append(_cov)

    # Mechanism audit: report which optimizer mechanisms actually affect the run.
    # ON by default (print-only, reads already-computed telemetry); SA3_MECHANISM_AUDIT=0 silences.
    from scripts.mechanism_audit import maybe_build as _maybe_audit
    _audit = _maybe_audit(args, report_every=max(500, (args.log_every or 1) * 10))
    if _audit is not None:
        callbacks.append(_audit)

    if args.eval_demos:
        from scripts.eval_demo_callback import ModularDemoAndLossGuardCallback
        eval_cb = ModularDemoAndLossGuardCallback(
            save_dir=run_dir,
            loss_guard_threshold=args.loss_guard_threshold,
            step_milestones=tuple(args.eval_milestones) if args.eval_milestones else (100, 300, 600, 1200, 1800, 2400, 3000),
            demo_steps=24,
            demo_cfg=7.0,
            frames_native=args.frames if args.frames else 512,
            render_continuations=getattr(args, "eval_continuations", False),
            num_prompts=getattr(args, "eval_num_prompts", 3),
            cfg_rescale=getattr(args, "demo_cfg_rescale", 0.0),
            max_latent_std=getattr(args, "demo_latent_clamp", None),
            render_inline=getattr(args, "inline_demos", True),
        )
        callbacks.append(eval_cb)
        args.no_demos = True

    if not args.no_demos:
        demo_callback = DiffusionCondInpaintDemoCallback(
            demo_every=args.demo_every,
            sample_size=model_config.get("sample_size"),
            sample_rate=model_config.get("sample_rate"),
            demo_steps=50,
            num_demos=4,
            demo_cfg_scales=[2, 4, 7],
            demo_dl=demo_dl,
        )
        callbacks.append(demo_callback)

    # ---- Trainer ----
    if not hasattr(args, "gradient_clip_val") or args.gradient_clip_val == 0:
        args.gradient_clip_val = None

    if args.adapter_ema_half_life and args.adapter_ema_half_life > 0:
        callbacks.append(AdapterEMA(args.adapter_ema_half_life, args.checkpoint_every,
                                    os.path.join(args.save_dir, args.name + "_ema", "checkpoints")))
    if getattr(args, "log_grad_snr", False):
        callbacks.append(GradNoiseCallback(args.accumulate_grad_batches, args.batch_size, every=10))
    if getattr(args, "grad_noise_scale", 0):
        callbacks.append(GradNoiseScaleCallback(args.accumulate_grad_batches, args.batch_size, every=args.grad_noise_scale))
    if val_ds is not None:
        callbacks.append(HoldoutValCallback(val_ds, collation_fn, run_dir, args.val_every_samples,
                                            args.batch_size * args.accumulate_grad_batches,
                                            batch_size=args.val_batch_size, draws=args.val_draws))
    trainer = pl.Trainer(
        devices="auto",
        accelerator="auto",
        strategy="auto",
        precision=_trainer_precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=1,
        max_steps=(-1 if args.epochs else args.steps),
        max_epochs=(args.epochs if args.epochs else None),
        default_root_dir=args.save_dir,
        gradient_clip_val=args.gradient_clip_val,
        reload_dataloaders_every_n_epochs=0,
        num_sanity_val_steps=0,
    )

    # LoRA-TSD has no weight-decay concept -- recording _wd here would put a value in
    # run_meta.json's recipe.weight_decay that was never applied to a single step.
    _recorded_wd = None if args.optimizer == "lora_tsd" else _wd
    meta_path = _write_run_meta(args, run_dir, lora_config=lora_config, weight_decay=_recorded_wd)

    if args.resume_ckpt:
        training_wrapper.strict_loading = False
        print(f"[resume] strict_loading=False for {args.resume_ckpt} "
              f"(stripped-base DoRA fat; missing frozen-base keys are expected)")

    try:
        # weights_only=False: torch's safe loader refuses the optimizer state's own classes
        # (e.g. modular_opt.preconditioners.ShampooPreconditioner), so a Shampoo run could not
        # resume at all. Resume checkpoints are always our own files.
        trainer.fit(training_wrapper, dataloader, ckpt_path=args.resume_ckpt,
                    weights_only=False if args.resume_ckpt else None)
    except BaseException as e:
        _update_run_meta(meta_path, status="crashed", status_why=f"{type(e).__name__}: {e}"[:500])
        raise
    if args.mir_ctrl_pack and trainer.global_rank == 0:
        # B7 self-reporting (train_lora.py): loss curve + control-ablation trajectory in report.md
        from mir_control import write_report
        rp = write_report(run_dir, arm_meta={"pack": args.mir_ctrl_pack, "source": args.mir_ctrl_source,
                                             "dropout": args.mir_ctrl_dropout, "blocks": args.mir_ctrl_blocks,
                                             "adapter": args.adapter_type, "rank": args.rank, "name": args.name})
        print(f"[mir_ctrl] report -> {rp}")
    # fit() also RETURNS when the loss guard stops a run early -- only a run that reached its
    # target is "done" (2026-09-23: goa3_avp_r256 hit NaN at step ~6900 and was recorded "done").
    _target = trainer.max_steps if trainer.max_steps and trainer.max_steps > 0 else None
    _reached = (int(trainer.global_step) >= _target) if _target else (trainer.current_epoch + 1 >= (args.epochs or 0))
    _aborts = sorted(f for f in os.listdir(run_dir) if f.startswith("abort_"))
    if _reached and not _aborts:
        _update_run_meta(meta_path, status="done", finished=_now_iso(), global_step=int(trainer.global_step))
    else:
        _update_run_meta(meta_path, status="stopped_early", finished=_now_iso(),
                         global_step=int(trainer.global_step),
                         status_why=(f"stopped at step {int(trainer.global_step)}"
                                     + (f"; target {_target}" if _target else "")
                                     + (f"; emergency checkpoint(s): {', '.join(_aborts)}" if _aborts else "")))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Experimental Modular Stage-Based Optimizer Trainer for SA3 LoRA"
    )

    # ---- Model ----
    p.add_argument("--model", type=str, default="medium-base", choices=list(base_models))

    # ---- Data ----
    p.add_argument("--encoded_dir", type=str, default=None,
                   help="Pre-encoded latent directory (or comma-separated list)")
    p.add_argument("--subset300", action="store_true",
                   help=f"Use canonical 300-track subset at {SUBSET_300_PATH}")
    p.add_argument("--caption_probs", default="0,0.9,0.1",
                   help="caption tier probabilities t1,t2,t3: ONE tuple for all sources or "
                        "semicolon-separated per source in --encoded_dir order. goa bigset (v5): "
                        "T1 70%% genre-correct, T2 48%%, T3 1.2%% (ARCHITECTURE.md) -> weight T1/T2.")
    p.add_argument("--track_type_prob", type=float, default=0.0,
                   help="prob of prepending 'TrackType: Music, VocalType: Instrumental, ' (SA3 §5.1)")
    p.add_argument("--source_weights", default=None,
                   help="comma-separated per-source sampling weights (parallel to --encoded_dir); "
                        "unequal weights switch to a WeightedRandomSampler")
    p.add_argument("--caption_sidecar", type=str, default=None,
                   help="Caption JSON sidecar (comma-separated for multi-source)")
    p.add_argument("--duration", type=float, default=380.0,
                   help="Audio duration in seconds (default: 380)")
    p.add_argument("--frames", type=int, default=None,
                   help="Exact latent length T (multiple of 256, overrides --duration)")

    # ---- Adapter ----
    p.add_argument("--rank", type=int, default=128, help="LoRA rank (default: 128)")
    p.add_argument("--lora_alpha", type=int, default=None,
                   help="LoRA alpha (default: same as rank)")
    p.add_argument("--adapter_type", type=str, default="dora-rows",
                   choices=["lora", "dora", "dora-rows", "dora-cols", "bora"])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--include", type=str, nargs="*", default=None,
                   help="Name substrings: only layers containing one get LoRA")
    p.add_argument("--mir_ctrl_dir", default=None,
                   help="comma-separated per-source dirs holding <stem>.ctrl.npy (overrides the sibling "
                        "<latent_dir>_ctrl / _proll convention)")
    p.add_argument("--mir_ctrl_pack", default=None,
                   help="B7 MIR-timeseries conditioning: pack name (rhythm|dynamics|melody|"
                        "stems|spectral|f0|structure|all). Installs a zero-init modular "
                        "local-cond projection fed from per-crop control arrays; combine "
                        "with a small adapter (e.g. dora-rows rank 32) or full-FT.")
    p.add_argument("--mir_ctrl_source", default="ctrl", choices=("ctrl", "timeseries"),
                   help="'ctrl' = prebuilt <stem>.ctrl.npy superset arrays (LUMI path, "
                        "build_ctrl_packs.py); 'timeseries' = read .TIMESERIES.npz directly")
    p.add_argument("--mir_ctrl_dropout", type=float, default=0.2,
                   help="per-item control dropout prob (the control's CFG null)")
    p.add_argument("--mir_ctrl_blocks", default="12-23",
                   help="DiT blocks receiving the control projection ('lo-hi' or 'all'); "
                        "default 12-23 = W's layer-map union (rhythm 12-19, acoustic 16-23)")
    p.add_argument("--mir_ctrl_ablation_every", type=int, default=500,
                   help="steps between control-ablation measurements (true/shuffled/zero)")
    p.add_argument("--mir_ctrl_processor", default="none", choices=("none", "temporal", "temporal_centered"),
                   help="optional temporal sequence encoder in MirCtrlConditioner before DiT readouts")
    p.add_argument("--mir_ctrl_proc_dim", type=int, default=256,
                   help="hidden/output dim of temporal morph processor (default 256)")
    p.add_argument("--mir_ctrl_group_dropout", type=float, default=0.0,
                   help="per-item dropout prob for optional radius/pitch_centered channels in kp_hier")
    p.add_argument("--mir_ctrl_zero_channels", default=None,
                   help="comma-separated channel indices to force to 0.0 (e.g. '19' to drop pitch_centered)")
    p.add_argument("--exclude", type=str, nargs="*", default=None,
                   help="Name substrings: layers containing one are skipped")
    p.add_argument("--lora_checkpoint", type=str, default=None,
                   help="Resume adapter weights from this checkpoint")
    p.add_argument("--init_state_ckpt", "--init-state-ckpt", dest="init_state_ckpt", default=None,
                   help="warm-start model weights from a full-FT checkpoint (EMA-preferred, fresh optimizer)")

    # ---- Optimizer ----
    p.add_argument("--optimizer", type=str, default="modular",
                   choices=["modular", "fusion", "adamw", "lion", "lora_tsd"],
                   help="Optimizer type (default: modular). lora_tsd = LoRA-TSD "
                        "(experimental, draft, unit-tested only): a spectral step sized on "
                        "the adapter's actual weight change B.A instead of A and B "
                        "separately -- see docs/train_lora_modular.md §5e.")
    p.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    p.add_argument("--weight_decay", "--modular-wd", "--modular_wd", type=float, default=0.01,
                   dest="weight_decay", help="Weight decay (default: 0.01). Ignored by "
                        "--optimizer lora_tsd, which has no weight-decay concept.")
    p.add_argument("--warmup-steps", "--warmup_steps", type=int, default=0, dest="warmup_steps")

    # ---- LoRA-TSD flags (--optimizer lora_tsd only) ----
    tsd = p.add_argument_group("LoRA-TSD flags (--optimizer lora_tsd only)")
    tsd.add_argument("--tsd-ball-iters", type=int, default=1, dest="tsd_ball_iters",
                     help="Number of tangent-space orthogonalisation sweeps per step "
                          "(the paper's 'ball' iteration). More = closer to an exact "
                          "spectral step but slower; default 1, paper default 5.")
    tsd.add_argument("--tsd-max-delta-norm", type=float, default=0.1, dest="tsd_max_delta_norm",
                     help="Per-adapter clip on the size of the step actually applied to B.A "
                          "(Frobenius norm), so no single layer's weight can jump too far in "
                          "one step regardless of lr. Bounds the change in B.A itself, not "
                          "the model weight -- the weight moves by (lora_alpha/rank) x this "
                          "per step. Default 0.1.")
    tsd.add_argument("--tsd-momentum", type=float, default=0.95, dest="tsd_momentum",
                     help="Momentum on the raw A/B gradients before the spectral step "
                          "(0 disables momentum). Default 0.95.")
    tsd.add_argument("--tsd-balance", type=str, default="norm", choices=["off", "norm"],
                     dest="tsd_balance",
                     help="Whether to rebalance ||A|| against ||B|| after each step so "
                          "neither factor grows lopsided while B.A stays the same. "
                          "Default norm (rebalance every step).")
    tsd.add_argument("--tsd-lr-magnitude", type=float, default=5e-4, dest="tsd_lr_magnitude",
                     help="Learning rate for the DoRA magnitude scalars (the multiplicative "
                          "sign step, m *= exp(-lr_mag*sign(momentum_buf))). Default 5e-4 -- "
                          "NOT --lr. LoRA-TSD's --lr lives on a different scale (paper 5e-3, "
                          "a unit-spectral-norm step later clipped by --tsd-max-delta-norm); "
                          "at that scale the magnitude sign step would be ~10x the validated "
                          "modular multiplicative-magnitude step (5e-4), which is the exact "
                          "size that walked small global-conditioning magnitudes (~0.13) "
                          "through zero and NaN'd goa3_avp_r256_2026-09-23 (training-findings "
                          "A1, --modular-magnitude-update additive). 5e-4 matches the "
                          "validated modular step instead of inheriting --lr's scale.")

    # ---- Modular sub-flags ----
    mod = p.add_argument_group("Modular optimizer flags")
    mod.add_argument("--modular-precond-alpha", type=float, default=0.125,
                     dest="modular_precond_alpha",
                     help="Mousse Spectral Tempering: curvature exponent alpha in Lambda^-alpha "
                          "(Algorithm 1 line 6). Default 0.125 per the paper's Figure 7a ablation, "
                          "which beats the classic Shampoo 0.25.")
    mod.add_argument("--modular-no-precond-bottleneck", action="store_false", default=True,
                     dest="modular_precond_bottleneck",
                     help="Precondition BOTH sides. Off by default: on LoRA factors the wide side "
                          "is up to 12288, and one such eigh measured 7.2 s on this card.")
    fr = p.add_argument_group("Raw-gradient telemetry + flight recorder (diagnostic, any optimizer)")
    fr.add_argument("--flight-recorder", action=argparse.BooleanOptionalAction, default=True,
                    dest="flight_recorder",
                    help="Log raw (pre-clip) grad norms per kind as grad/raw_norm_* every step, "
                         "and dump an incident (batch prompts/files/t/latents/noise, previous "
                         "steps, top layers) to <run>/incidents/ when the norm spikes or goes "
                         "non-finite. Never changes training. Default on.")
    fr.add_argument("--flight-z", type=float, default=6.0, dest="flight_z",
                    help="Spike threshold: robust z-score of log grad-norm (median/MAD). Default 6.")
    fr.add_argument("--flight-window", type=int, default=200, dest="flight_window",
                    help="Steps of history for the yardstick. Default 200.")
    fr.add_argument("--flight-warmup", type=int, default=50, dest="flight_warmup",
                    help="Steps before a spike may fire (non-finite grads always fire). Default 50.")
    fr.add_argument("--flight-max-dumps", type=int, default=5, dest="flight_max_dumps",
                    help="Max incidents saved per run. Default 5.")
    fr.add_argument("--flight-min-gap", type=int, default=25, dest="flight_min_gap",
                    help="Min steps between saved incidents. Default 25.")
    mod.add_argument("--cov-probe", action="store_true", default=False, dest="cov_probe",
                     help="Measure the wide-side gradient covariance spectrum and write "
                          "wide_covariance_spectrum.json. Decides whether a low-rank sketch "
                          "of the wide Kronecker factor is viable at all.")
    mod.add_argument("--cov-probe-snaps", type=int, default=0, dest="cov_probe_snaps",
                     help="Gradient snapshots to capture (default 64).")
    mod.add_argument("--cov-probe-every", type=int, default=0, dest="cov_probe_every",
                     help="Capture one snapshot every N optimizer steps (default 4). Use 1 "
                          "on short runs so the horizon fits inside the run.")
    mod.add_argument("--modular-whitening", type=str, default="none",
                     choices=["none", "shampoo", "soap"],
                     dest="modular_whitening",
                     help="Preconditioner for forward whitening (default: none)")
    mod.add_argument("--modular-ns-poly", "--modular-lmo-poly", type=str, default="quintic",
                     choices=["quintic", "cubic", "cubic5"],
                     dest="modular_ns_poly",
                     help="Newton-Schulz polynomial for SpectralLMO (default: quintic, cubic5 eliminates A@A)")
    mod.add_argument("--modular-split-qkv", action="store_true", default=True,
                     dest="modular_split_qkv",
                     help="Split fused QKV attention into per-head blocks (default: True)")
    mod.add_argument("--modular-no-split-qkv", action="store_false",
                     dest="modular_split_qkv")
    mod.add_argument("--modular-split-adaln", action="store_true", default=True,
                     dest="modular_split_adaln",
                     help="Split fused AdaLN emitters into functional blocks (default: True)")
    mod.add_argument("--modular-no-split-adaln", action="store_false",
                     dest="modular_split_adaln")
    mod.add_argument("--modular-escape-velocity", "--modular-ev", action="store_true", default=False,
                     dest="modular_escape_velocity",
                     help="Enable Prodigy escape velocity (dual-norm coupled)")
    mod.add_argument("--modular-ev-beta", type=float, default=0.999,
                     dest="modular_ev_beta",
                     help="Prodigy escape velocity EMA beta (default: 0.999)")
    mod.add_argument("--modular-ev-max", type=float, default=2.0,
                     dest="modular_ev_max",
                     help="Maximum step multiplier cap for escape velocity (default: 2.0)")
    mod.add_argument("--modular-snr-gate", action="store_true", default=False,
                     dest="modular_snr_gate",
                     help="Enable SNR gate on raw gradient")
    mod.add_argument("--modular-magnitude-update", choices=["additive", "multiplicative"],
                     default="additive",
                     help="DoRA magnitude step: additive (m -= lr*sign, can cross zero) or "
                          "multiplicative (m *= exp(-lr*sign): scale-relative, stays positive).")
    # C-series (KUANG 2026-10-17; SAO docs/modular-opt-test-plan-2026-10-17.md, docs/TRAINING.md §2e). Defaults = historical.
    mod.add_argument("--modular-normuon-mode", choices=["row_unit", "dion"], default="row_unit",
                     help="NorMuon form: row_unit = ours; dion = microsoft/dion. On wide matrices such as lora_A "
                          "(rank x d_in) ours steps ~sqrt(d_in/rank) larger (~3.5x at 128x1536). Test plan C")
    mod.add_argument("--modular-update-scale", choices=["native", "rms0.2"], default="native",
                     help="rms0.2 = every matrix update rescaled to RMS 0.2*lr per element (SF-NorMuon, Adam-matched)")
    mod.add_argument("--modular-normuon-after-unwhiten", action="store_true",
                     help="with --modular-whitening shampoo, run NorMuon after the Shampoo pullback")
    mod.add_argument("--modular-ns-dtype", choices=["fp32", "bf16", "fp16"], default="fp32",
                     help="dtype of the Newton-Schulz iteration only (bf16 = FusionOpt's hot path)")
    mod.add_argument("--modular-ns-batch", action="store_true",
                     help="one batched Newton-Schulz call per matrix shape instead of one per matrix (speed)")
    mod.add_argument("--allow-uniform-lr", action="store_true",
                     help="accept ONE learning rate for the spectral and the 1-D groups (default: refuse; the sign step moves a bias by the full lr, a matrix weight by ~lr/sqrt(max dim); give --mod-sign-lr instead, TRAINING.md D34)")
    mod.add_argument("--modular-state-dtype", choices=["param", "fp32"], default="fp32",
                     help="fp32 (default) = optimizer state + fp32 master copy for low-precision (bf16/fp16) "
                          "parameters (prevents F21 step rounding); param = parameter dtype (warns on bf16/fp16).")
    mod.add_argument("--modular-scalar-opt", choices=["sign", "adam"], default="sign",
                     help="sign-routed parameters (1-D, DoRA magnitudes, AdaLN emitters) by sign descent or Adam")
    mod.add_argument("--modular-sign-lr", type=float, default=None,
                     help="separate lr for the sign (or adam) group; default --lr")
    mod.add_argument("--modular-lora-a-lr-mult", type=float, default=1.0,
                     help="Multiply the final step size of every lora_A tensor (applied after NorMuon, "
                          "weight decay unchanged). A's input subspace barely rotates at 1.0.")
    mod.add_argument("--modular-normuon", action="store_true", default=True,
                     dest="modular_normuon",
                     help="Enable NorMuon per-neuron row scaling (default: True)")
    mod.add_argument("--modular-no-normuon", action="store_false",
                     dest="modular_normuon",
                     help="Disable NorMuon per-neuron row scaling")
    mod.add_argument("--modular-normuon-beta", type=float, default=0.95,
                     dest="modular_normuon_beta",
                     help="NorMuon row-norm EMA beta (default: 0.95)")
    mod.add_argument("--modular-schedule-free", action="store_true", default=True,
                     dest="modular_schedule_free",
                     help="Enable Schedule-Free averaging (default: True)")
    mod.add_argument("--modular-no-schedule-free", action="store_false",
                     dest="modular_schedule_free",
                     help="Disable Schedule-Free averaging")
    mod.add_argument("--modular-sf-c-warmup", type=int, default=None,
                     dest="modular_sf_c_warmup",
                     help="Schedule-Free burn-in steps before iterate averaging kicks in (default: 2*warmup)")
    mod.add_argument("--modular-sf-r", type=float, default=1.0,
                     dest="modular_sf_r",
                     help="Schedule-Free power weighting power r (default: 1.0)")
    mod.add_argument("--modular-beta1", type=float, default=0.9,
                     dest="modular_beta1",
                     help="Momentum beta (default: 0.9)")
    mod.add_argument("--modular-adam-momentum", type=float, default=None,
                     dest="modular_adam_momentum",
                     help="Momentum of the scalar Adam group (--modular-scalar-opt adam). Default: None = follow "
                          "--modular-beta1 (historical). Set it to vary the matrix momentum alone.")
    mod.add_argument("--modular-spectral-slow-beta", type=float, default=0.0,
                     dest="modular_spectral_slow_beta",
                     help="Slow-EMA beta for 2-D Muon spectral matrices (MuonM flat-subspace post-NorMuon injection, "
                          "0.0 = off, e.g. 0.985). Ramps up from --modular-beta1 over early steps.")
    mod.add_argument("--modular-spectral-slow-weight", type=float, default=0.2,
                     dest="modular_spectral_slow_weight",
                     help="Relative norm weight of the flat-subspace slow-EMA injection on 2-D spectral matrices "
                          "(default: 0.2, active only when --modular-spectral-slow-beta > 0).")
    mod.add_argument("--modular-spectral-sharp-frac", type=float, default=0.1,
                     dest="modular_spectral_sharp_frac",
                     help="Fraction of singular subspace excluded as sharp curvature on 2-D spectral matrices "
                          "(default: 0.1 = top 10%% excluded, slow EMA injected into bottom 90%% flat complement).")
    mod.add_argument("--modular-adam-slow-beta", type=float, default=0.0,
                     dest="modular_adam_slow_beta",
                     help="Slow-EMA beta for the scalar/AdaLN Adam group (--modular-scalar-opt adam; 0.0 = off, "
                          "e.g. 0.99). Kept separate from matrix slow momentum.")
    mod.add_argument("--modular-adam-slow-weight", type=float, default=0.25,
                     dest="modular_adam_slow_weight",
                     help="Convex blend weight w in [0, 1] for scalar Adam slow EMA: d = (1-w)*m_fast + w*m_slow "
                          "(preserves 1x persistent step scale so small DoRA magnitudes stay bounded; default: 0.25).")
    mod.add_argument("--modular-beta-precond", type=float, default=0.95,
                     dest="modular_beta_precond",
                     help="Preconditioner covariance EMA beta (default: 0.95)")
    mod.add_argument("--modular-precond-freq", type=int, default=10,
                     dest="modular_precond_freq",
                     help="Preconditioner eigendecomposition refresh interval. Default 10, "
                          "matching the Mousse reference (dion/dion/mousse.py:80). At 1 this "
                          "is an eigh per tensor per step.")
    mod.add_argument("--wd-overtraining", "--wd_overtraining", "--modular-wd-overtraining", action="store_true", default=False,
                     dest="wd_overtraining",
                     help="Scale weight decay by sqrt(epochs) according to overtraining factor (Everett & Qiu 2026)")
    mod.add_argument("--modular-radial-brake", type=float, default=1.0,
                     dest="modular_radial_brake",
                     help="Radial brake soft-limiting scale for parameter norm expansion (NVIDIA RadialBrakeHook, e.g. 0.8; 1.0=disabled)")

    # ---- Melody-subspace loss (ported from train_lora.py, W 2026-09-26) ----
    # The loss lives in DiffusionCondTrainingWrapper (which ModularTrainingWrapper inherits), so
    # this only passes the flags through. It computes on the RAW error and was designed for
    # loss_normalization="none" -- this trainer never sets it, so the default "none" holds.
    sub = p.add_argument_group("Melody-subspace loss (subloss arms)")
    sub.add_argument("--subspace-loss-basis", "--subspace_loss_basis", dest="subspace_loss_basis", default=None,
                     help="npz with orthonormal latent-subspace rows (`basis15`, or first 15 of `melody_basis`), "
                          "e.g. lumi/melody_subspace15_selective_v3.npz (the subloss_k24 basis)")
    p.add_argument("--x0-equiv-loss", "--x0_equiv_loss", dest="x0_equiv_loss", action="store_true",
                   help="x0-equivalent loss: sigma^2-weighted v-loss, renormalised x3 (E1a; training/diffusion.py)")
    p.add_argument("--adapter-ema-half-life", type=float, default=0.0,
                   help="EMA of the adapter params with this half-life in optimizer steps; writes an EMA twin of each "
                        "checkpoint to <save_dir>/<name>_ema/checkpoints/ (0 = off)")
    sub.add_argument("--subspace-loss-weight", "--subspace_loss_weight", dest="subspace_loss_weight",
                     type=float, default=1.0,
                     help="K: the RF error's share inside the subspace is weighted K x; 1.0 = off (byte-identical)")

    # ---- Variance-Aware Dynamic Dampening (VADD) ----
    vadd = p.add_argument_group("Variance-Aware Dynamic Dampening (VADD)")
    vadd.add_argument("--var-dampening", type=float, default=None,
                      dest="var_dampening",
                      help="Master latent variance threshold (e.g. 1.20). Activates loss barrier & optimizer step dampening.")
    vadd.add_argument("--var-barrier-weight", type=float, default=0.1,
                      dest="var_barrier_weight",
                      help="Weight lambda for quadratic hinge barrier loss (default: 0.1)")
    vadd.add_argument("--var-damp-opt", action="store_true", default=True,
                      dest="var_damp_opt",
                      help="Enable optimizer step & EV dampening when variance exceeds threshold (default: True)")
    vadd.add_argument("--var-no-damp-opt", action="store_false",
                      dest="var_damp_opt",
                      help="Disable optimizer step dampening")
    vadd.add_argument("--var-damp-power", type=float, default=1.0,
                      dest="var_damp_power",
                      help="Power p for optimizer dampening factor (tau/sigma)^p (default: 1.0)")
    vadd.add_argument("--var-wd-boost", type=float, default=0.0,
                      dest="var_wd_boost",
                      help="Weight decay boost factor during high-variance episodes (default: 0.0)")
    vadd.add_argument("--demo-cfg-rescale", type=float, default=0.0,
                      dest="demo_cfg_rescale",
                      help="CFG rescale phi for demo generation (e.g. 0.7; 0.0=disabled)")
    vadd.add_argument("--demo-latent-clamp", type=float, default=None,
                      dest="demo_latent_clamp",
                      help="Clamp generated demo latent std to this ceiling before VAE decode (e.g. 1.20)")

    # ---- Training ----
    p.add_argument("--epochs", type=int, default=None,
                   help="Train for N epochs (overrides --steps; uses Trainer max_epochs).")
    p.add_argument("--steps", type=int, default=10000, help="Max training steps")
    p.add_argument("--batch_size", "--batch-size", type=int, default=8, dest="batch_size")
    p.add_argument("--accumulate_grad_batches", "--accumulate-grad-batches",
                   type=int, default=1, dest="accumulate_grad_batches")
    p.add_argument("--log_grad_snr", action="store_true",
                   help="log microbatch gradient cosine similarity and SNR")
    p.add_argument("--grad-noise-scale", "--grad_noise_scale", type=int, default=0, dest="grad_noise_scale",
                   help="every N optimizer steps log McCandlish B_simple over all trainable params (needs accumulate >= 2); 0 = off")
    p.add_argument("--lr-schedule", "--lr_schedule", choices=("constant", "cosine"), default="constant", dest="lr_schedule",
                   help="cosine: after warmup, cosine decay to --lr-min-frac x lr by --steps (WSD scheduler; for ModularOptimizer "
                        "the optimizer's own warmup runs first). Pair with --modular-no-schedule-free.")
    p.add_argument("--lr-min-frac", "--lr_min_frac", type=float, default=0.1, dest="lr_min_frac")
    p.add_argument("--holdout-crops", "--holdout_crops", type=int, default=0, dest="holdout_crops",
                   help="hold this many crops (whole source tracks) out of training and score them (HoldoutValCallback); 0 = off")
    p.add_argument("--holdout-seed", type=int, default=1234, dest="holdout_seed",
                   help="track choice for --holdout-crops; keep it equal across runs that are compared")
    p.add_argument("--val-every-samples", type=int, default=800, dest="val_every_samples",
                   help="score the held-out crops every this many training samples (steps x batch x accum), plus start and end")
    p.add_argument("--val-batch-size", type=int, default=8, dest="val_batch_size")
    p.add_argument("--val-draws", type=int, default=2, dest="val_draws",
                   help="fixed timestep/noise draws per held-out crop")
    p.add_argument("--gradient_clip_val", type=float, default=1.0)
    p.add_argument("--grad-clip-mode", dest="grad_clip_mode", choices=("norm", "agc", "adagc"), default="norm",
                   help="norm (default): Lightning's global-norm clip at --gradient_clip_val. adagc: per-tensor "
                        "clip against an EMA of each tensor's own CLIPPED norms (arXiv 2502.11034), applied before "
                        "the gradient reaches momentum and the Shampoo accumulators; REPLACES the global clip. "
                        "agc: NFNets weight-relative clip (unsafe with zero-initialised LoRA B).")
    p.add_argument("--adagc-lambda", dest="adagc_lambda", type=float, default=1.04,
                   help="AdaGC threshold as a multiple of the tensor's running norm. 1.04 = paper default "
                        "(continuous trimming); ~3 = rare-event clip that leaves ordinary steps alone.")
    p.add_argument("--adagc-beta", dest="adagc_beta", type=float, default=0.99,
                   help="AdaGC EMA decay of each tensor's clipped norm (paper: 0.99).")
    p.add_argument("--adagc-warmup", dest="adagc_warmup", type=int, default=100,
                   help="AdaGC warm-up steps: build the averages, clip nothing.")
    p.add_argument("--base_precision", type=str, default="bf16",
                   choices=list(PRECISION_MODES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", "--num-workers", type=int, default=8,
                   dest="num_workers", help="DataLoader workers (default: 8)")
    p.add_argument("--resume_ckpt", type=str, default=None,
                   help="Full Lightning checkpoint to resume from")

    # ---- Logging & Evaluation ----
    p.add_argument("--logger", type=str, default="wandb",
                   choices=["wandb", "csv", None])
    p.add_argument("--wandb-project", "--wandb_project", type=str, default=None,
                   dest="wandb_project", help="W&B project name (overrides WANDB_PROJECT env var)")
    p.add_argument("--name", type=str, default="modular_test")
    p.add_argument("--purpose", type=str, default=None,
                   help="One line: what question this run answers (and EXPERIMENTS.md id). Asked for on a tty if omitted.")
    p.add_argument("--hypothesis", type=str, default=None,
                   help="Expected result / kill-criterion. Asked for on a tty if omitted.")
    p.add_argument("--run-notes", dest="run_notes", type=str, default=None,
                   help="Operational traps a future renderer needs (recipe.notes).")
    p.add_argument("--save_dir", "--output-dir", "--output_dir", type=str, default=None,
                   dest="save_dir")
    p.add_argument("--checkpoint_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--demo_every", type=int, default=2000)
    p.add_argument("--no_demos", action="store_true", default=False)
    p.add_argument("--eval_demos", action="store_true", default=False,
                   help="Render milestone (step 100) and between-epoch demos with async CPU VAE")
    p.add_argument("--eval_milestones", type=int, nargs="*", default=[100, 500, 1000, 2000, 3000],
                   help="Steps at which to render canonical demo suites (default: 100 500 1000 2000 3000)")
    p.add_argument("--eval_continuations", action="store_true", default=False,
                   help="Also render long continuations (ext512, ext303) during eval demos (default: False)")
    p.add_argument("--eval_num_prompts", type=int, default=3,
                   help="Number of canonical prompts to render during eval (default: 3)")
    p.add_argument("--no-inline-demos", dest="inline_demos", action="store_false", default=True,
                   help="With --eval_demos: keep the milestone checkpoints and the loss guard, but do NOT render "
                        "demos inside the training process. Rendering a LIVE DoRA adapter between training steps "
                        "returns history-dependent NaN/1e11 latents on our ROCm stack (docs/training-findings.md "
                        "13e). Render afterwards from the checkpoints with scripts/demo_cfg_sweep.py --cfgs 7, "
                        "which merges the adapter and is exact.")
    p.add_argument("--loss_guard_threshold", type=float, default=1.0,
                   help="Mean epoch loss threshold to trigger abort and emergency save (default: 1.0)")

    args = p.parse_args()

    if not args.encoded_dir and not args.subset300:
        p.error("Must specify --encoded_dir or --subset300")

    train(args)


if __name__ == "__main__":
    main()
