import math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

class PadongInterference(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.p_proj = nn.Linear(d, d, bias=False)
        self.a_proj = nn.Linear(d, d, bias=False)

    def forward(self, psi):
        mag = torch.abs(psi)
        phase = torch.angle(psi) + self.p_proj(mag)
        sub = torch.polar(F.softplus(self.a_proj(mag)), phase)
        coh = torch.cos(phase.unsqueeze(2) - phase.unsqueeze(1)) / math.sqrt(psi.size(1))
        return torch.complex(torch.einsum("bjkd,bkd->bjd", coh, sub.real),
                             torch.einsum("bjkd,bkd->bjd", coh, sub.imag))

class DAWINLinear(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.log_gamma = nn.Parameter(torch.linspace(-2.0, 0.5, d))
        self.omega = nn.Parameter(torch.linspace(0.5, 8.0, d))
        self.br = nn.Linear(d, d, bias=False)
        self.bi = nn.Linear(d, d, bias=False)

    def forward(self, psi, dt):
        B, L, D = psi.shape
        pole = torch.complex(-(F.softplus(self.log_gamma) + 1e-4), self.omega)
        decay = torch.exp(pole.view(1, 1, D) * dt)
        bzoh = (1.0 - decay) / (-pole.view(1, 1, D))
        driven = bzoh * torch.complex(self.br(psi.real), self.bi(psi.imag))
        st = torch.zeros(B, D, dtype=torch.cdouble, device=psi.device)
        out = []
        for t in range(L):
            st = decay[:, t, :] * st + driven[:, t, :]
            out.append(st)
        return torch.stack(out, dim=1)

class DualWaveModel(nn.Module):
    def __init__(self, d, use_int=True, use_agg=True):
        super().__init__()
        self.use_int, self.use_agg = use_int, use_agg
        self.in_proj = nn.Linear(1, d * 2)
        if use_int: self.interference = PadongInterference(d)
        if use_agg: self.integration = DAWINLinear(d)
        self.out_proj = nn.Linear(d * 2, 1)

    def forward(self, x, dt):
        r, im = self.in_proj(x).chunk(2, dim=-1)
        psi = torch.complex(r, im)
        if self.use_int: psi = psi + self.interference(psi)
        if self.use_agg: psi = self.integration(psi, dt)
        return self.out_proj(torch.cat([psi.real, psi.imag], dim=-1))

def solve_rk45_numpy(pole, u, y0, dt, rtol=1e-4, atol=1e-6):
    # Standard Dormand-Prince 5(4) adaptive tableau (pure NumPy)
    a21 = 1/5
    a31, a32 = 3/40, 9/40
    a41, a42, a43 = 44/45, -56/15, 32/9
    a51, a52, a53, a54 = 19372/6561, -25360/2187, 64448/6561, -212/729
    a61, a62, a63, a64, a65 = 9017/3168, -355/33, 46732/5247, 49/176, -5103/18656
    b1, b3, b4, b5, b6 = 35/384, 500/1113, 125/192, -2187/6784, 11/84
    e1, e3, e4, e5, e6, e7 = 5179/57600 - b1, 7571/16695 - b3, 393/640 - b4, -92097/339200 - b5, 187/2100 - b6, 1/40
    t, y, h, nfev = 0.0, y0.copy(), min(dt, 0.05), 1
    k1 = pole * y + u
    while t < dt - 1e-15:
        if t + h > dt: h = dt - t
        k2 = pole * (y + h * a21 * k1) + u
        k3 = pole * (y + h * (a31 * k1 + a32 * k2)) + u
        k4 = pole * (y + h * (a41 * k1 + a42 * k2 + a43 * k3)) + u
        k5 = pole * (y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4)) + u
        k6 = pole * (y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5)) + u
        y_new = y + h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        k7 = pole * y_new + u
        nfev += 6
        err_vec = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7)
        sc = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err = np.sqrt(np.mean(np.abs(err_vec / sc) ** 2))
        if err <= 1.0:
            t, y, k1 = t + h, y_new, k7
        h = h * min(5.0, max(0.2, 0.9 * (err + 1e-16) ** (-0.2)))
    return y, nfev

def eval_physics():
    D = 32
    pole = -np.linspace(0.2, 2.5, D) + 1j * np.linspace(1.0, 12.0, D)
    dt = np.random.default_rng(42).uniform(0.01, 2.5, size=40)
    u_all = np.exp(1j * np.linspace(0, 4 * np.pi, len(dt))[:, None]) * np.ones((len(dt), D))

    st = np.zeros(D, dtype=np.complex128)
    exact = []
    for n in range(len(dt)):
        dec = np.exp(pole * dt[n])
        st = dec * st + ((1.0 - dec) / (-pole)) * u_all[n]
        exact.append(st.copy())
    exact = np.stack(exact)

    rk4 = []
    for nsub in [1, 10, 50, 200]:
        st = np.zeros(D, dtype=np.complex128)
        traj = []
        for n in range(len(dt)):
            h, u = dt[n] / nsub, u_all[n]
            for _ in range(nsub):
                k1 = pole * st + u
                k2 = pole * (st + 0.5 * h * k1) + u
                k3 = pole * (st + 0.5 * h * k2) + u
                k4 = pole * (st + h * k3) + u
                st = st + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            traj.append(st.copy())
        err = float(np.mean(np.linalg.norm(np.stack(traj) - exact, axis=-1) / np.linalg.norm(exact, axis=-1)))
        rk4.append((len(dt) * 4 * nsub, err))

    rk45 = []
    for tol in [1e-4, 1e-8]:
        st = np.zeros(D, dtype=np.complex128)
        traj, nfev = [], 0
        for n in range(len(dt)):
            u = u_all[n]
            st, ev = solve_rk45_numpy(pole, u, st, dt[n], rtol=tol, atol=tol * 1e-2)
            nfev += ev
            traj.append(st.copy())
        err = float(np.mean(np.linalg.norm(np.stack(traj) - exact, axis=-1) / np.linalg.norm(exact, axis=-1)))
        rk45.append((nfev, err))
    return len(dt), rk4, rk45

def run_ablations(seeds=(0, 1, 2, 3, 4), steps=250):
    B, L = 32, 24
    cfgs = [("Dual-Interaction (Full)", True, True),
            ("External Integration Only", False, True),
            ("Internal Interference Only", True, False)]
    res = {k: {"interf": [], "irreg": [], "coupled": [], "curve": []} for k, _, _ in cfgs}
    for s in seeds:
        torch.manual_seed(s)
        t_u = torch.linspace(0, 4 * math.pi, L).view(1, L, 1).expand(B, L, 1)
        freq = torch.randint(1, 5, (B, 1, 1)).double()
        phi = torch.rand(B, 1, 1) * 2 * math.pi
        x_int = torch.sin(freq * t_u) + torch.sin(freq * t_u + phi)
        dt_u, y_int = torch.full((B, L, 1), 0.1), torch.cos(phi).expand(B, L, 1)

        dt_i = torch.exp(torch.empty(B, L, 1).uniform_(math.log(1e-3), math.log(5.0)))
        t_c = torch.cumsum(dt_i, dim=1)
        x_irr, y_irr = torch.cos(1.5 * t_c), torch.exp(-0.35 * t_c) * torch.sin(2.0 * t_c)

        st_y, y_list = torch.zeros(B, 1), []
        for t in range(L):
            dec = torch.exp(-0.45 * dt_i[:, t, :])
            st_y = dec * st_y + (1.0 - dec) * torch.cos(phi)[:, 0, :]
            y_list.append(st_y.clone())
        y_cpl = torch.stack(y_list, dim=1)

        for name, ui, ua in cfgs:
            for key, x, dt, y in [("interf", x_int, dt_u, y_int), ("irreg", x_irr, dt_i, y_irr), ("coupled", x_int, dt_i, y_cpl)]:
                torch.manual_seed(s)
                m = DualWaveModel(24, ui, ua)
                opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
                c = []
                for _ in range(steps):
                    opt.zero_grad()
                    loss = F.mse_loss(m(x, dt), y)
                    loss.backward()
                    opt.step()
                    c.append(loss.item())
                res[name][key].append(c[-1])
                if key == "coupled": res[name]["curve"].append(c)
    return res

if __name__ == "__main__":
    z_evals, rk4, rk45 = eval_physics()
    res = run_ablations()
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Cross-Disciplinary Diagnostic Ablations Across Isolated and Joint Coupled Regimes (5-Seed Mean $\pm$ Std).}",
             r"\label{tab:stage3_diagnostics}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"\textbf{Model Variant} & \textbf{Internal Phase MSE $\downarrow$} & \textbf{External Integration MSE $\downarrow$} & \textbf{Joint Coupled MSE $\downarrow$} \\", r"\midrule"]
    for name, m in res.items():
        lines.append(f"{name} & ${np.mean(m['interf']):.4f} \\pm {np.std(m['interf']):.4f}$ & ${np.mean(m['irreg']):.4f} \\pm {np.std(m['irreg']):.4f}$ & ${np.mean(m['coupled']):.4f} \\pm {np.std(m['coupled']):.4f}$ \\\\")
    lines += [r"\midrule",
              rf"\multicolumn{{4}}{{@{{}}l@{{}}}}{{\footnotesize Lattice Relative $L_2$ Error ($N=40$ steps): ZOH $= 0.0000$ ({z_evals} evals) vs.\ RK4 ($N_\mathrm{{sub}}=1$) $= {rk4[0][1]:.2e}$, RK4 ($N_\mathrm{{sub}}=200$) $= {rk4[-1][1]:.2e}$, RK45 ($10^{{-8}}$) $= {rk45[-1][1]:.2e}$ ({rk45[-1][0]} evals).}} \\",
              r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    open("stage3_results_table.tex", "w").write("\n".join(lines) + "\n")

    plt.rcParams.update({"font.size": 11.5, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].loglog([r[0] for r in rk4], [max(1e-16, r[1]) for r in rk4], "o--", color="#8c2d04", lw=2, label="Fixed/Sub-stepped RK4 ($N_{\\mathrm{sub}}=1\\dots 200$)")
    axes[0].loglog([r[0] for r in rk45], [max(1e-16, r[1]) for r in rk45], "^-.", color="#54278f", lw=2, label="Adaptive Dormand--Prince (RK45)")
    axes[0].scatter([z_evals], [1e-16], marker="s", s=85, color="#006d2c", zorder=5, label="Exact Complex ZOH (DAWINLinear, $10^{-16}$)")
    axes[0].set(title="(a) Lattice Accuracy vs. RHS Evaluations", xlabel="Total RHS Evaluations (Log Scale)", ylabel="Mean Relative $L_2$ State Error", ylim=(3e-17, 1e5))
    axes[0].grid(True, which="both", ls=":", alpha=0.55); axes[0].legend(loc="upper right", fontsize=9.5)

    for name, col, ls in [("Dual-Interaction (Full)", "#08519c", "-"), ("External Integration Only", "#d95f0e", "--"), ("Internal Interference Only", "#756bb1", "-.")]:
        c = np.array(res[name]["curve"])
        mu, sd = c.mean(0), c.std(0)
        axes[1].plot(np.arange(1, len(mu) + 1), mu, ls=ls, color=col, lw=2.2, label=name)
        axes[1].fill_between(np.arange(1, len(mu) + 1), np.maximum(1e-6, mu - sd), mu + sd, color=col, alpha=0.15)
    axes[1].set(yscale="log", title="(b) Joint Coupled Phase-Asynchronous Task", xlabel="Optimization Step", ylabel="MSE Loss (Log Scale)")
    axes[1].grid(True, which="both", ls=":", alpha=0.55); axes[1].legend(loc="upper right", fontsize=9.5)
    plt.tight_layout()
    fig.savefig("fig_stage3_diagnostics.pdf", bbox_inches="tight")
    fig.savefig("fig_stage3_diagnostics.png", dpi=300, bbox_inches="tight")
    print("PRE benchmarks complete.")
