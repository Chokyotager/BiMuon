"""SplitMuon-L: SplitMuon with a Windup-Free Proportional Drift Homeostat.

SplitMuon-L extends SplitMuon (two-sided fast 1-D factored split-whitening
around 5-step Polar Express orthogonalization) with a proportional, windup-free
drift homeostat inspired by Lyra: each hidden matrix tracks an EMA of lagged
momentum-gradient cosine alignment C_t in a 0-D device tensor and modulates its
step by s_t = exp(clip(k_h * C_t, -cap, cap)).

Key properties:
  - Persistent state: O(r*c + r + c + max(r, c)) + 1 scalar C_t (<0.15% vs. Muon)
  - Peak scratch:     2k matrices per ns_batch bucket (identical to Muon)
  - Zero CPU-GPU syncs (C_t and s_t stay on-device as 0-D / 3-D tensors)
  - Built-in AdamW fallback for embeddings, lm_head, and 1-D parameters

Quick start:
    from splitmuon_l import SplitMuonL

    # Automatic parameter grouping (hidden >=2-D matrices -> SplitMuon-L,
    # embeddings / lm_head / 1-D params -> AdamW):
    opt = SplitMuonL.from_model(model, lr=0.02, lr_adam=3e-3, wd=0.01)

    # Built-in GPU ablation presets:
    opt_base   = SplitMuonL.from_model(model, lr=0.02, lr_adam=3e-3, **SplitMuonL.BASE_SPLITMUON)
    opt_nm_v2  = SplitMuonL.from_model(model, lr=0.02, lr_adam=3e-3, **SplitMuonL.NORMUON_V2)
    opt_nm_std = SplitMuonL.from_model(model, lr=0.02, lr_adam=3e-3, **SplitMuonL.NORMUON_STD)
"""

from collections import defaultdict
import math
from typing import Iterable, Optional, Sequence, Tuple

import torch


__all__ = ["SplitMuonL", "nsfunc", "POLAR_EXPRESS_5", "MUON_NS"]

EPS = 1e-8
WR_FLOOR = 0.02

# Fixed Muon quintic coefficients (Keller Jordan)
MUON_NS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# 5-step Polar Express minimax quintic coefficients on [1e-3, 1] with 1.01
# finite-precision safety cushion on steps 1..4 (Amsel et al., arXiv:2505.16932)
POLAR_EXPRESS_5: Tuple[Tuple[float, float, float], ...] = (
    (8.3864641622, -24.3696499437, 17.7251165175),  # step 1
    (4.1414199835, -3.0172746701, 0.5524273353),    # step 2
    (3.9226309693, -2.8671851686, 0.5356524592),    # step 3
    (3.2540457594, -2.3922330800, 0.4827334371),    # step 4
    (2.2737499944, -1.6446603679, 0.4161909275),    # step 5
)


def nsfunc(
    X: torch.Tensor,
    steps: int = 5,
    coeffs: Optional[Sequence[Tuple[float, float, float]]] = POLAR_EXPRESS_5,
) -> torch.Tensor:
    """Quintic Newton-Schulz / Polar Express orthogonalization on batched matrices."""
    if X.dim() == 2:
        return nsfunc(X[None], steps=steps, coeffs=coeffs)[0]
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT

    if coeffs is None:
        step_coeffs = (MUON_NS,) * steps
    else:
        step_coeffs = coeffs[:steps]
        if len(step_coeffs) < steps:
            step_coeffs = tuple(step_coeffs) + (coeffs[-1],) * (steps - len(step_coeffs))

    for a, b, c in step_coeffs:
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)  # b*A + c*A^2, fused
        del A
        X = torch.baddbmm(X, B, X, beta=a)           # a*X + B@X, fused
        del B
    return X.mT if transpose else X


def _vpow_1d(x: torch.Tensor, power: float) -> torch.Tensor:
    if power == 0.25:
        return x.sqrt().sqrt_()
    if power == 0.5:
        return x.sqrt()
    return x.pow(power)


class SplitMuonL(torch.optim.Optimizer):
    """SplitMuon-L optimizer: SplitMuon + Proportional Drift Homeostat + AdamW fallback.

    Matrix update (r x c view of each hidden >=2-D param with use_splitmuon=True):
        s_t    = exp(clip(k_h * C_t, -cap, cap))     # proportional drift homeostat
        M      = (1 - nesterov_alpha) * m_hat + nesterov_alpha * g
        sr, sc = floor_1d(vr^whiten_pre), floor_1d(vc^whiten_pre)  # O(r+c) vectors
        O      = PolarExpress((M / (sr * sc^T)) / ||...||_F)
        O      = O / (sr_post * sc_post^T)
        O      = NorMuon_rownorm(O)                  # along max(r, c), unit-norm EMA
        pn     = ||O||_F
        O      = O * SmoothCautious(O * g)           # mean-normalized
        dW     = -lr * s_t * 0.2 * sqrt(r * c) * (r / c)^mup_pow * (O / pn)
    """

    DEFAULT = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.25, whiten_post=0.25, s_floor=0.10, factored_v=True,
        rownorm=True, beta2_row=0.90,
        cautious=0.5, smooth_cautious=2.0,
        homeostat_k=1.5, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    BASE_SPLITMUON = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.25, whiten_post=0.25, s_floor=0.10, factored_v=True,
        rownorm=True, beta2_row=0.90,
        cautious=0.5, smooth_cautious=2.0,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    NORMUON_V2 = dict(
        beta1=0.90, beta2=0.95, nesterov_alpha=0.20,
        whiten_pre=0.0, whiten_post=0.0, s_floor=0.0, factored_v=True,
        rownorm=True, beta2_row=0.90,
        cautious=0.5, smooth_cautious=2.0,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.50, polar_express=True,
    )
    NORMUON_STD = dict(
        beta1=0.95, beta2=0.95, nesterov_alpha=0.05,
        whiten_pre=0.0, whiten_post=0.0, s_floor=0.0, factored_v=True,
        rownorm=True, beta2_row=0.95,
        cautious=0.0, smooth_cautious=0.0,
        homeostat_k=0.0, homeostat_cap=0.35, homeostat_beta=0.95,
        step="rms", mup_pow=0.0, polar_express=True,
    )

    def __init__(
        self,
        params,
        lr: float = 0.02,
        lr_adam: float = 3e-3,
        wd: float = 0.01,
        beta1: float = 0.90,
        beta2: float = 0.95,
        nesterov_alpha: Optional[float] = 0.20,
        adam_betas: Tuple[float, float] = (0.9, 0.99),
        whiten_pre: float = 0.25,
        whiten_post: float = 0.25,
        s_floor: float = 0.10,
        factored_v: bool = True,
        rownorm: bool = True,
        beta2_row: float = 0.90,
        cautious: float = 0.5,
        smooth_cautious: float = 2.0,
        homeostat_k: float = 1.5,
        homeostat_cap: float = 0.35,
        homeostat_beta: float = 0.95,
        step: str = "rms",
        mup_pow: float = 0.50,
        wr_floor: float = WR_FLOOR,
        polar_express: bool = True,
        ns_steps: int = 5,
        ns_batch: int = 4,
        ns_dtype: Optional[torch.dtype] = None,
        state_dtype: Optional[torch.dtype] = None,
    ):
        if step not in ("rms", "trust"):
            raise ValueError(f"step must be 'rms' or 'trust', got {step!r}")
        defaults = dict(
            lr=lr,
            lr_adam=lr_adam,
            wd=wd,
            wr_floor=wr_floor,
            use_splitmuon=True,
        )
        super().__init__(params, defaults)
        self.beta1 = beta1
        self.beta2 = beta2
        self.nesterov_alpha = (1.0 - beta1) if nesterov_alpha is None else nesterov_alpha
        self.adam_betas = adam_betas
        self.whiten_pre = whiten_pre
        self.whiten_post = whiten_post
        self.s_floor = s_floor
        self.s_floor_1d = math.sqrt(s_floor) if s_floor > 0.0 else 0.0
        self.factored_v = factored_v
        self.rownorm = rownorm
        self.beta2_row = beta2_row
        self.cautious = cautious
        self.smooth_cautious = smooth_cautious
        self.homeostat_k = homeostat_k
        self.homeostat_cap = homeostat_cap
        self.homeostat_beta = homeostat_beta
        self.step_mode = step
        self.mup_pow = mup_pow
        self.ns_coeffs = POLAR_EXPRESS_5 if polar_express else None
        self.ns_steps = ns_steps
        self.ns_batch = ns_batch
        self.ns_dtype = ns_dtype
        self.state_dtype = state_dtype

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        lr: float = 0.02,
        lr_adam: float = 3e-3,
        wd: float = 0.01,
        exclude_name_substrings: Iterable[str] = ("embed", "wte", "wpe", "lm_head", "head"),
        **kwargs,
    ) -> "SplitMuonL":
        """Build param groups automatically: hidden >=2-D matrices use SplitMuon-L;
        embeddings, lm_head, and 1-D params use AdamW (no weight decay on 1-D).
        """
        splitmuon_params, adam_decay, adam_nodecay = [], [], []
        seen = set()
        excl = tuple(s.lower() for s in exclude_name_substrings)
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            lname = name.lower()
            is_excluded = any(sub in lname for sub in excl)
            if p.dim() >= 2 and not is_excluded:
                splitmuon_params.append(p)
            elif p.dim() >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        groups = []
        if splitmuon_params:
            groups.append({"params": splitmuon_params, "use_splitmuon": True, "lr": lr, "wd": wd})
        if adam_decay:
            groups.append({"params": adam_decay, "use_splitmuon": False, "lr": lr_adam, "wd": wd})
        if adam_nodecay:
            groups.append({"params": adam_nodecay, "use_splitmuon": False, "lr": lr_adam, "wd": 0.0})
        return cls(groups, lr=lr, lr_adam=lr_adam, wd=wd, **kwargs)

    # ---- state helpers -------------------------------------------------
    def _needs_v(self) -> bool:
        return (self.whiten_pre != 0.0) or (self.whiten_post != 0.0)

    def _init_state(self, p: torch.Tensor, use_splitmuon: bool) -> None:
        st = self.state[p]
        dt = self.state_dtype or p.dtype
        st["t"] = 0
        st["m"] = torch.zeros_like(p, dtype=dt)
        if use_splitmuon and p.dim() >= 2:
            r = p.shape[0]
            c = p.numel() // r
            if self._needs_v():
                if self.factored_v:
                    st["vr"] = torch.zeros(r, dtype=torch.float32, device=p.device)
                    st["vc"] = torch.zeros(c, dtype=torch.float32, device=p.device)
                else:
                    st["v"] = torch.zeros_like(p, dtype=dt)
            if self.rownorm:
                st["vo"] = torch.zeros(max(r, c), dtype=torch.float32, device=p.device)
            if self.homeostat_k > 0.0:
                st["C"] = torch.zeros((), dtype=torch.float32, device=p.device)
        else:
            st["v"] = torch.zeros_like(p, dtype=dt)

    def _update_m(self, st: dict, g: torch.Tensor, beta1: float) -> torch.Tensor:
        """Update EMA m in state and return fp32 m without redundant fp32 self-copy."""
        m_buf = st["m"]
        m = m_buf.float()
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        if m_buf.dtype != torch.float32:
            m_buf.copy_(m)
        return m

    def _scale_vec_1d(self, v_vec: torch.Tensor, power: float) -> Optional[torch.Tensor]:
        """Compute per-axis floored v^power + EPS in O(r) / O(c) with zero 2-D scratch."""
        if power == 0.0:
            return None
        s = _vpow_1d(v_vec, power)
        if self.s_floor_1d > 0.0:
            s.clamp_min_(self.s_floor_1d * s.square().mean().sqrt())
        return s.add_(EPS)

    def _scale_full_2d(self, vsqrt: torch.Tensor, power: float) -> Optional[torch.Tensor]:
        if power == 0.0:
            return None
        s = vsqrt.clone() if power == 0.5 else (vsqrt.sqrt() if power == 0.25 else vsqrt.pow(2.0 * power))
        if self.s_floor > 0.0:
            s.clamp_min_(self.s_floor * s.square().mean().sqrt())
        return s.add_(EPS)

    # ---- step ----------------------------------------------------------
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        b1 = self.beta1
        b2 = self.beta2
        na = self.nesterov_alpha
        ab1, ab2 = self.adam_betas
        needs_v = self._needs_v()
        use_homeo = self.homeostat_k > 0.0

        for group in self.param_groups:
            lr = group["lr"]
            lr_adam = group.get("lr_adam", lr)
            wd = group["wd"]
            floor = group["wr_floor"]
            use_splitmuon_group = group.get("use_splitmuon", True)

            ps = [p for p in group["params"] if p.grad is not None]
            if not ps:
                continue

            splitmuon_ps, adam_ps = [], []
            for p in ps:
                if p.grad.is_sparse:
                    raise RuntimeError("SplitMuonL does not support sparse gradients.")
                is_splitmuon = use_splitmuon_group and (p.dim() >= 2)
                if "t" not in self.state[p]:
                    self._init_state(p, use_splitmuon=is_splitmuon)
                self.state[p]["t"] += 1
                (splitmuon_ps if is_splitmuon else adam_ps).append(p)

            # ---- AdamW path (1-D params, embeddings, lm_head) ----------
            if adam_ps:
                a_lr = lr if not use_splitmuon_group else lr_adam
                if wd > 0.0:
                    decay_adam = [p for p in adam_ps if p.dim() >= 2]
                    if decay_adam:
                        torch._foreach_mul_(decay_adam, 1.0 - a_lr * wd)
                for p in adam_ps:
                    st = self.state[p]
                    t = st["t"]
                    g = p.grad
                    m = self._update_m(st, g, ab1)
                    v_buf = st["v"]
                    v = v_buf.float()
                    v.mul_(ab2).addcmul_(g, g, value=1.0 - ab2)
                    if v_buf.dtype != torch.float32:
                        v_buf.copy_(v)
                    bc1 = 1.0 - ab1 ** t
                    bc2 = 1.0 - ab2 ** t
                    denom = (v / bc2).sqrt_().add_(EPS)
                    p.add_((m / denom).to(p.dtype), alpha=-(a_lr / bc1))

            if not splitmuon_ps:
                continue

            # ---- SplitMuon-L path (hidden >=2-D matrices) --------------
            wr_of = {}
            if self.step_mode == "trust":
                wrs = torch._foreach_norm(splitmuon_ps)
                wr_of = {id(p): w for p, w in zip(splitmuon_ps, wrs)}
            if wd > 0.0:
                torch._foreach_mul_(splitmuon_ps, 1.0 - lr * wd)

            groups = defaultdict(list)
            for p in splitmuon_ps:
                groups[(p.shape[0], p.numel() // p.shape[0])].append(p)

            k = self.ns_batch
            buckets = [
                (shape, bp[s : s + k])
                for shape, bp in groups.items()
                for s in range(0, len(bp), k)
            ]

            for (r, c), bps in buckets:
                dev = bps[0].device
                D = torch.empty(len(bps), r, c, dtype=torch.float32, device=dev)
                s_homeo = (
                    torch.ones(len(bps), 1, 1, dtype=torch.float32, device=dev)
                    if use_homeo
                    else None
                )
                cached_post_1d = [None] * len(bps) if (needs_v and self.factored_v) else None
                cached_post_2d = [None] * len(bps) if (needs_v and not self.factored_v) else None

                for j, p in enumerate(bps):
                    st = self.state[p]
                    t = st["t"]
                    g_2d = p.grad.reshape(r, c)

                    # Proportional Drift Homeostat (reuses m_{t-1} before update, 0-D GPU tensor)
                    if use_homeo and t > 1:
                        m_prev = st["m"].float().reshape(r, c)
                        g_fp32 = g_2d.float()
                        cos = (m_prev * g_fp32).sum() / (m_prev.norm() * g_fp32.norm() + EPS)
                        st["C"].lerp_(cos, 1.0 - self.homeostat_beta)
                        s_homeo[j, 0, 0] = torch.exp(
                            (st["C"] * self.homeostat_k).clamp(
                                -self.homeostat_cap, self.homeostat_cap
                            )
                        )
                        del m_prev, g_fp32

                    m = self._update_m(st, p.grad, b1)
                    bc1 = 1.0 - b1 ** t

                    # Decoupled Nesterov lookahead: (1 - na) * m_hat + na * g
                    Dj = D[j]
                    Dj.copy_(m.reshape(r, c)).mul_((1.0 - na) / bc1).add_(g_2d, alpha=na)

                    if needs_v:
                        bc2 = 1.0 - b2 ** t
                        if self.factored_v:
                            g2 = g_2d.float().square()
                            st["vr"].mul_(b2).add_(g2.mean(dim=1), alpha=1.0 - b2)
                            st["vc"].mul_(b2).add_(g2.mean(dim=0), alpha=1.0 - b2)
                            del g2
                            vr = st["vr"] / bc2
                            vc = st["vc"] / bc2
                            sr_pre = self._scale_vec_1d(vr, self.whiten_pre)
                            sc_pre = self._scale_vec_1d(vc, self.whiten_pre)
                            if sr_pre is not None:
                                Dj.div_(sr_pre[:, None]).div_(sc_pre[None, :])
                            if self.whiten_post == self.whiten_pre:
                                cached_post_1d[j] = (sr_pre, sc_pre)
                            elif self.whiten_post != 0.0:
                                cached_post_1d[j] = (
                                    self._scale_vec_1d(vr, self.whiten_post),
                                    self._scale_vec_1d(vc, self.whiten_post),
                                )
                        else:
                            v_buf = st["v"]
                            v = v_buf.float()
                            v.mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                            if v_buf.dtype != torch.float32:
                                v_buf.copy_(v)
                            vsqrt = (v / bc2).reshape(r, c).sqrt_()
                            s_pre = self._scale_full_2d(vsqrt, self.whiten_pre)
                            if s_pre is not None:
                                Dj.div_(s_pre)
                            if self.whiten_post == self.whiten_pre:
                                cached_post_2d[j] = s_pre
                            elif self.whiten_post != 0.0:
                                cached_post_2d[j] = self._scale_full_2d(vsqrt, self.whiten_post)
                            del vsqrt, s_pre
                    del m

                # Frobenius-normalize and orthogonalize via Polar Express NS
                dn = D.norm(dim=(-2, -1), keepdim=True).clamp_min(EPS)
                D.div_(dn)
                Xin = D if self.ns_dtype is None else D.to(self.ns_dtype)
                O = nsfunc(Xin, steps=self.ns_steps, coeffs=self.ns_coeffs).float()
                del Xin, D

                # Post-unwhiten (1-D broadcast for factored_v -> zero extra 2-D scratch)
                if cached_post_1d is not None:
                    for j in range(len(bps)):
                        pair = cached_post_1d[j]
                        if pair is not None and pair[0] is not None:
                            O[j].div_(pair[0][:, None]).div_(pair[1][None, :])
                    del cached_post_1d
                elif cached_post_2d is not None:
                    for j in range(len(bps)):
                        s_post = cached_post_2d[j]
                        if s_post is not None:
                            O[j].div_(s_post)
                    del cached_post_2d

                # Bias-corrected, unit-norm NorMuon row normalization along max(r, c)
                if self.rownorm:
                    axis = -1 if r >= c else -2
                    for j, p in enumerate(bps):
                        st = self.state[p]
                        O_u = O[j] / O[j].norm().clamp_min(EPS)
                        st["vo"].lerp_(O_u.square().mean(dim=axis), 1.0 - self.beta2_row)
                        bc_r = 1.0 - self.beta2_row ** st["t"]
                        inv = (st["vo"] / bc_r).add(1e-10).rsqrt()
                        O[j].mul_(inv[:, None] if r >= c else inv[None, :])

                # Compute pn BEFORE Cautious masking so damped entries don't inflate others
                pn = O.norm(dim=(-2, -1), keepdim=True).clamp_min(EPS)

                # Global-RMS Smooth Cautious sign alignment with raw gradient g
                if self.cautious > 0.0:
                    for j, p in enumerate(bps):
                        prod = O[j] * p.grad.reshape(r, c).float()
                        if self.smooth_cautious > 0.0:
                            rms_p = prod.square().mean().sqrt().add(EPS)
                            z = (prod / rms_p).mul_(self.smooth_cautious).clamp_(-15.0, 15.0)
                            agree = torch.sigmoid(z)
                        else:
                            agree = (prod > 0).float()
                        mask = agree.mul_(self.cautious).add_(1.0 - self.cautious)
                        O[j].mul_(mask.div_(mask.mean().clamp_min(1e-3)))

                # Aspect-ratio-aware RMS step (or trust-ratio step), modulated by homeostat
                if self.step_mode == "rms":
                    scale = -lr * 0.2 * math.sqrt(r * c) * ((r / c) ** self.mup_pow)
                    step_mult = (scale * s_homeo / pn) if s_homeo is not None else (scale / pn)
                    O.mul_(step_mult)
                else:
                    wr = torch.stack([wr_of[id(p)] for p in bps]).view(-1, 1, 1)
                    wr = wr.float().clamp_min(floor * math.sqrt(r * c))
                    step_mult = (wr * (-lr) * s_homeo / pn) if s_homeo is not None else (wr * (-lr) / pn)
                    O.mul_(step_mult)

                for j, p in enumerate(bps):
                    p.add_(O[j].reshape(p.shape).to(p.dtype))

        return loss