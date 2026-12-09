"""Mechanism audit — say, out loud, which optimizer mechanisms are actually doing anything.

CONTINUITY, 2026-09-22.

WHY THIS EXISTS. A run named `modular_opt_cubic5_sf_ev_lr3e-4_radbrake08` was launched with
--modular-ev, --var-dampening, --var-barrier-weight and --var-damp-opt. All three of those
mechanisms were INERT for the entire run:

  * escape velocity   -> d_t is initialised to 1.0 and only ever grows via max(d, d_hat).
                         Measured d_hat ~1.2e-3 at correctly-dimensioned lr, so the branch
                         returns exactly 1.0 forever, while costing two blocking .item()
                         GPU syncs per parameter per step.
  * VADD tier 1       -> train/var_barrier_loss read 0.000 on every logged step.
  * VADD tier 2       -> running_latent_std was 0.92-1.12, never above the 1.20 threshold,
                         so the dampening branch never fired.

None of this raised an error. The run simply attributed its behaviour to machinery that was
not running. That is the accept-but-ignore failure this project keeps rediscovering, and it
is the tool-level companion to "audit the instrument before you believe a null".

TWO KINDS OF INERT, and they need different checks:

  (a) STATICALLY UNREACHABLE -- the flag cannot affect anything given the other flags
      (e.g. --modular-sf-r with --modular-schedule-free absent). Detectable at launch,
      before a single step runs. That is audit_args().

  (b) DYNAMICALLY INERT -- the code runs every step but its output never leaves the identity
      value, because the data never triggers it. Only detectable by watching. That is
      MechanismAuditCallback, which reads the per-component telemetry the optimizer already
      computes (`_comp_telem`) rather than instrumenting anything new.

Enabled by default; set SA3_MECHANISM_AUDIT=0 to silence. It is print-only and reads an
already-populated dict, so it costs nothing.
"""

import os

import pytorch_lightning as pl


# Telemetry key -> (human name, identity value, the flag that asks for it).
# "Identity" = the value the multiplier takes when the mechanism is doing nothing at all.
_MECHANISMS = {
    "comp/ev_d":              ("escape velocity (Prodigy d_t)", 1.0, "--modular-ev"),
    "comp/snr_gate":          ("SNR gate",                      1.0, "--modular-snr-gate"),
    "comp/var_damp_kappa":    ("VADD tier 2 (step dampening)",  1.0, "--var-damp-opt"),
    "comp/radial_brake_scale":("radial brake",                  1.0, "--modular-radial-brake"),
    "comp/sf_ck":             ("Schedule-Free averaging c_k",   1.0, "--modular-schedule-free"),
    "comp/normuon_gain":      ("NorMuon row scaling",           1.0, "--modular-normuon"),
    "comp/spectral_slow_rel": ("MuonM flat-subspace slow mom",  0.0, "--modular-spectral-slow-beta"),
    "comp/adam_slow_rel":     ("AdEMAMix scalar slow mom",      0.0, "--modular-adam-slow-beta"),
}

_TOL = 1e-9


def _audit_lora_tsd_args(args, g) -> list[str]:
    """Static check for --optimizer lora_tsd: modular/fusion-only flags (and --weight_decay,
    which lora_tsd has no concept of) that were left non-default are silently inert under
    LoRA-TSD -- warn so a run isn't credited to a mechanism that never ran (the same
    accept-but-ignore failure this module exists to catch, just in the other direction: this
    time the flag that's inert belongs to the OTHER optimizer family).
    """
    warn: list[str] = []
    # attr -> (identity/default value, human flag name(s))
    _checks = {
        "weight_decay": (0.01, "--weight_decay/--modular-wd"),
        "modular_whitening": ("none", "--modular-whitening"),
        "modular_escape_velocity": (False, "--modular-escape-velocity/--modular-ev"),
        "modular_snr_gate": (False, "--modular-snr-gate"),
        "modular_schedule_free": (True, "--modular-schedule-free/--modular-no-schedule-free"),
        "modular_normuon": (True, "--modular-normuon/--modular-no-normuon"),
        "modular_radial_brake": (1.0, "--modular-radial-brake"),
        "wd_overtraining": (False, "--wd-overtraining"),
        "modular_lora_a_lr_mult": (1.0, "--modular-lora-a-lr-mult"),
        "modular_magnitude_update": ("additive", "--modular-magnitude-update"),
        "var_dampening": (None, "--var-dampening"),
        "cov_probe": (False, "--cov-probe"),
    }
    for attr, (default, flag) in _checks.items():
        val = g(attr)
        if val != default:
            warn.append(f"{flag} is set (={val!r}) but --optimizer lora_tsd ignores it: "
                        f"LoRA-TSD has no ModularOptimizer/FusionOpt mechanisms (no weight "
                        f"decay, no Schedule-Free, no whitening, no escape velocity, no VADD "
                        f"step-dampening). It has no effect on this run.")
    return warn


def audit_args(args) -> list[str]:
    """Static reachability check: flags that cannot reach code given the other flags.

    Returns a list of human-readable warnings. Empty list means nothing obviously unreachable
    -- NOT that every mechanism is active, which only the runtime audit can tell you.
    """
    warn: list[str] = []
    g = lambda n, d=None: getattr(args, n, d)

    if g("optimizer") == "lora_tsd":
        return _audit_lora_tsd_args(args, g)

    # Symmetric check, for EVERY non-lora_tsd optimizer (modular, fusion, adamw, lion):
    # --tsd-* flags set while not training with lora_tsd are just as silently inert as the
    # reverse, and are easy to leave behind after switching --optimizer back.
    _tsd_checks = {
        "tsd_ball_iters": (1, "--tsd-ball-iters"),
        "tsd_max_delta_norm": (0.1, "--tsd-max-delta-norm"),
        "tsd_momentum": (0.95, "--tsd-momentum"),
        "tsd_balance": ("norm", "--tsd-balance"),
        "tsd_lr_magnitude": (5e-4, "--tsd-lr-magnitude"),
    }
    for attr, (default, flag) in _tsd_checks.items():
        val = g(attr)
        if val != default:
            warn.append(f"{flag} is set (={val!r}) but --optimizer is "
                        f"{g('optimizer')!r}, not lora_tsd: this flag has no effect.")

    if g("optimizer") != "modular":
        return warn

    sf_on = bool(g("modular_schedule_free", False))
    if not sf_on:
        for flag, attr in (("--modular-sf-c-warmup", "modular_sf_c_warmup"),
                           ("--modular-sf-r", "modular_sf_r")):
            if g(attr) is not None:
                warn.append(f"{flag} is set but --modular-schedule-free is OFF: "
                            f"Schedule-Free averaging never runs, so this value is ignored.")

    if g("var_dampening") is None:
        for flag, attr in (("--var-barrier-weight", "var_barrier_weight"),
                           ("--var-damp-opt", "var_damp_opt")):
            if g(attr):
                warn.append(f"{flag} is set but --var-dampening is unset: BOTH VADD tiers are "
                            f"disabled (train.py gates them on var_dampening being not-None).")

    wd = g("modular_wd", 0.0) or 0.0
    if wd <= 0 and g("modular_wd_overtraining", False):
        warn.append("--modular-wd-overtraining is set but --modular-wd is 0: the overtraining "
                    "sqrt(epoch) scaling multiplies a zero weight decay and does nothing.")

    if g("modular_ev", False):
        warn.append("--modular-ev: escape velocity starts at d=1.0 and only grows. At a "
                    "correctly-dimensioned lr the measured d_hat is ~1e-3, so d stays pinned "
                    "at 1.0 while costing 2 GPU syncs per parameter per step. Expect the "
                    "runtime audit below to report it INERT; see "
                    "docs/POLYAK_STEP_SIZE_AND_VELOCITY_DYNAMICS.md section 5.")

    spec_sb = float(g("modular_spectral_slow_beta", 0.0) or 0.0)
    spec_sw = float(g("modular_spectral_slow_weight", 0.2) or 0.0)
    if spec_sb > 0.0 and spec_sw <= 0.0:
        warn.append("--modular-spectral-slow-beta > 0 but --modular-spectral-slow-weight is 0: "
                    "the MuonM flat-subspace slow buffer updates without contributing to the step.")

    adam_sb = float(g("modular_adam_slow_beta", 0.0) or 0.0)
    adam_sw = float(g("modular_adam_slow_weight", 0.25) or 0.0)
    if adam_sb > 0.0 and g("modular_scalar_opt", "sign") != "adam":
        warn.append("--modular-adam-slow-beta > 0 but --modular-scalar-opt is not 'adam': "
                    "no group_type='adam' exists, so scalar AdEMAMix slow momentum never runs.")
    elif adam_sb > 0.0 and adam_sw <= 0.0:
        warn.append("--modular-adam-slow-beta > 0 but --modular-adam-slow-weight is 0: "
                    "the scalar slow EMA updates without contributing to the step.")

    return warn


class MechanismAuditCallback(pl.Callback):
    """Track whether each mechanism's multiplier ever leaves its identity value."""

    @staticmethod
    def _requested(args) -> dict:
        """Which mechanisms the user actually asked for.

        A mechanism that was never requested is OFF, not INERT. Reporting it as INERT is
        crying wolf, and a checker that cries wolf is one people learn to skim past.
        """
        if args is None:
            return {}
        g = lambda n, d=None: getattr(args, n, d)
        vadd = g("var_dampening") is not None
        return {
            "comp/ev_d": bool(g("modular_ev", False)),
            "comp/snr_gate": bool(g("modular_snr_gate", False)),
            "comp/var_damp_kappa": bool(vadd and g("var_damp_opt", False)),
            "comp/radial_brake_scale": float(g("modular_radial_brake", 1.0) or 1.0) < 1.0,
            "comp/sf_ck": bool(g("modular_schedule_free", False)),
            "comp/normuon_gain": bool(g("modular_normuon", True)),
            "comp/spectral_slow_rel": float(g("modular_spectral_slow_beta", 0.0) or 0.0) > 0.0,
            "comp/adam_slow_rel": float(g("modular_adam_slow_beta", 0.0) or 0.0) > 0.0,
            "_vadd_tier1": bool(vadd and (g("var_barrier_weight", 0.0) or 0.0) > 0),
        }

    def __init__(self, report_every: int = 500, args=None):
        self.report_every = report_every
        self.args = args
        self.requested = self._requested(args)
        # key -> [ever_moved, max_abs_deviation, n_samples]
        self.seen: dict[str, list] = {}
        self.barrier_nonzero = False
        self.max_latent_std = 0.0
        self.barrier_weight = 0.0
        self.barrier_thresh = 0.0
        self.barrier_seen = False
        self.max_barrier_loss = 0.0
        self.max_channel_std = 0.0
        self.reported = False

    def _sample(self, pl_module, trainer):
        for opt in (getattr(trainer, "optimizers", None) or []):
            inner = getattr(opt, "optimizer", opt)
            telem = getattr(inner, "_comp_telem", None)
            if not telem:
                continue
            for key, (_name, identity, _flag) in _MECHANISMS.items():
                if key not in telem:
                    continue
                dev = abs(float(telem[key]) - identity)
                rec = self.seen.setdefault(key, [False, 0.0, 0])
                rec[0] = rec[0] or dev > _TOL
                rec[1] = max(rec[1], dev)
                rec[2] += 1

        # VADD tier 1 is a hinge: loss += w * relu(std - barrier)^2. It contributes exactly
        # zero unless the weight is non-zero AND the observed std exceeds the barrier. Both
        # are module attributes, so this needs no extra instrumentation.
        std = getattr(pl_module, "running_latent_std", None)
        if std is not None:
            self.max_latent_std = max(self.max_latent_std, float(std))
        self.barrier_weight = float(getattr(pl_module, "latent_var_weight", 0.0) or 0.0)
        self.barrier_thresh = float(getattr(pl_module, "latent_var_barrier", 0.0) or 0.0)
        # Read the ACTUAL hinge. Deriving it from running_latent_std was wrong and produced
        # a false INERT: std_hat is per-CHANNEL, so channels exceed the barrier while the
        # mean EMA stays under it. A 2026-09-22 run logged var_barrier_loss 0.002 while this
        # reported "the hinge stayed 0.0".
        vb = getattr(pl_module, "_last_var_barrier_loss", None)
        if vb is not None:
            self.barrier_seen = True
            self.max_barrier_loss = max(self.max_barrier_loss, float(vb))
            if float(vb) > 0:
                self.barrier_nonzero = True
        self.max_channel_std = max(
            self.max_channel_std,
            float(getattr(pl_module, "_max_channel_latent_std", 0.0) or 0.0))

    def on_train_start(self, trainer, pl_module):
        """Catch a Schedule-Free burn-in longer than the run itself.

        `ck` is pinned to 1.0 while step_count < c_warmup, which means x tracks z exactly
        and NO averaging happens. If c_warmup exceeds the total optimizer steps the run
        will ever take, Schedule-Free is decorative for its whole length -- and because
        y = (1-b)z + b*x collapses to z when x == z, the eval-time iterate swap is an
        identity too. Seen for real: c_warmup 150 against a 129-step run.
        """
        if not self.requested.get("comp/sf_ck"):
            return
        c_warmup = getattr(self.args, "modular_sf_c_warmup", None)
        if c_warmup is None:
            return
        try:
            total = int(trainer.estimated_stepping_batches)
        except Exception:
            return
        if total and c_warmup >= total:
            print(f"\n[MECHANISM AUDIT] WARNING: --modular-sf-c-warmup {c_warmup} >= the "
                  f"{total} optimizer steps this run will take. Schedule-Free averaging "
                  f"never leaves burn-in (ck stays 1.0, x == z), so SF is inert for the "
                  f"entire run and the eval-time x/y swap is an identity. Lower c_warmup "
                  f"or lengthen the run.\n", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Sample BEFORE diffusion.py's on_train_batch_end clears _comp_telem. Callback hooks
        # run before the LightningModule hook, so this ordering holds.
        self._sample(pl_module, trainer)
        step = trainer.global_step
        if step and step % self.report_every == 0:
            self.report(trainer, final=False)

    def on_train_end(self, trainer, pl_module):
        self.report(trainer, final=True)

    def report(self, trainer, final: bool):
        if not self.seen:
            opt_name = getattr(self.args, "optimizer", None) if self.args is not None else None
            if opt_name is not None and opt_name != "modular":
                # Not an error: this audit only understands ModularOptimizer's per-component
                # telemetry (_comp_telem). fusion/adamw/lion/lora_tsd optimizers never
                # populate it, by design -- say so once and stop, rather than printing
                # something that reads like every mechanism failed.
                print(f"\n[MECHANISM AUDIT] --optimizer {opt_name!r} is not 'modular' -- this "
                      f"runtime audit only understands ModularOptimizer's telemetry, "
                      f"skipping.\n", flush=True)
            else:
                print("\n[MECHANISM AUDIT] No component telemetry seen -- cannot judge activity. "
                      "This means the optimizer never populated _comp_telem.", flush=True)
            return
        head = "FINAL" if final else f"step {trainer.global_step}"
        lines = [f"\n[MECHANISM AUDIT] {head} -- is each mechanism actually doing anything?"]
        inert = []
        for key, (name, identity, flag) in _MECHANISMS.items():
            rec = self.seen.get(key)
            if rec is None:
                continue
            if self.requested and not self.requested.get(key, True):
                continue  # never asked for: OFF, not INERT
            moved, maxdev, n = rec
            if moved:
                lines.append(f"    ACTIVE  {name:<32} max deviation from {identity}: {maxdev:.4g}  ({n} samples)")
            else:
                lines.append(f"    INERT   {name:<32} never left {identity} in {n} samples  [{flag}]")
                inert.append((name, flag))

        skip_t1 = self.requested and not self.requested.get("_vadd_tier1", True)
        if skip_t1:
            detail = None
        elif self.barrier_weight <= 0 or self.barrier_thresh <= 0:
            detail = "disabled (weight or barrier is 0)"
        elif self.barrier_nonzero:
            detail = (f"hinge reached {self.max_barrier_loss:.4g}; max CHANNEL std "
                      f"{self.max_channel_std:.3f} > barrier {self.barrier_thresh:.3f} "
                      f"(mean-EMA std only {self.max_latent_std:.3f})")
        elif self.barrier_seen:
            detail = (f"hinge stayed 0.0; max CHANNEL std {self.max_channel_std:.3f} never "
                      f"exceeded barrier {self.barrier_thresh:.3f}")
        else:
            detail = "no hinge value observed (module exposed none)"
        if detail is not None:
            lines.append(f"    {'ACTIVE ' if self.barrier_nonzero else 'INERT  '} "
                         f"{'VADD tier 1 (barrier loss)':<32} {detail}")
            if not self.barrier_nonzero:
                inert.append(("VADD tier 1 (barrier loss)", "--var-barrier-weight"))
        if inert:
            lines.append(f"    => {len(inert)} mechanism(s) had NO effect on this run. Any conclusion "
                         f"attributing behaviour to them is unsupported.")
        print("\n".join(lines) + "\n", flush=True)


def maybe_build(args=None, report_every: int = 500):
    """Print the static audit and return the runtime callback (None if disabled)."""
    if os.environ.get("SA3_MECHANISM_AUDIT", "1") in ("0", "false", "no"):
        return None
    if args is not None:
        for w in audit_args(args):
            print(f"[MECHANISM AUDIT] WARNING: {w}", flush=True)
    return MechanismAuditCallback(report_every=report_every, args=args)
