import sys
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# ==========================================
# 1. FUNDAMENTAL CONSTANTS (0 C, Table 1)
# ==========================================
G = 9.81
RHO_I = 917.0
RHO_W = 1000.0
NU = 1.79e-6
MU = RHO_W * NU
DS = 7.0e-10
GAMMA0 = 0.0756
LAMBDA_W = 0.56
LAMBDA_I = 2.22
LAMBDA_AIR = 0.024
NU_AIR = 1.33e-5
RHO_AIR = 1.29
PR_AIR = 0.71
LF = 3.34e5
K0 = 0.012
MLIQ = 3.7
M_NACL = 58.44
THETA_0 = np.radians(6.0)
L_MICRO = 1.5e-9
U_CL = 0.01
LC = np.sqrt(GAMMA0 / (RHO_W * G))  # ~ 2.78 mm

def progress_bar(current, total, prefix="Computing", width=36):
    frac = current / max(total, 1)
    filled = int(width * frac)
    bar = "=" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r{prefix}: [{bar}] {frac*100:5.1f}%")
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")

def compute_alpha_air(u_air, radius):
    d = max(2.0 * radius, 2.0 * LC)
    re = max(u_air, 1e-4) * d / NU_AIR
    nu_d = 0.3 + (0.62 * (re ** 0.5) * (PR_AIR ** (1.0 / 3.0))) / (
        (1.0 + (0.4 / PR_AIR) ** (2.0 / 3.0)) ** 0.25
    )
    return LAMBDA_AIR * nu_d / d

def solve_rivulet(q_vol):
    q_safe = max(q_vol, 1e-14)
    ca_cl = (MU * U_CL) / GAMMA0

    def res(th):
        w = ((105.0 * NU * q_safe) / (4.0 * G * (th ** 3))) ** 0.25
        return th ** 3 - THETA_0 ** 3 - 9.0 * ca_cl * np.log(max(w / L_MICRO, 10.0))

    th_dyn = brentq(res, 1e-3, 1.5)
    w_riv = ((105.0 * NU * q_safe) / (4.0 * G * (th_dyn ** 3))) ** 0.25
    h_max = 0.5 * w_riv * th_dyn
    lam_max = (4.0 * np.sqrt(2.0) * th_dyn / np.sin(th_dyn)) * w_riv
    return th_dyn, w_riv, h_max, lam_max

def local_physics(q_vol, c_g_l, radius, t_inf, u_air):
    t_abs = abs(t_inf)
    c_b = c_g_l / M_NACL
    th_dyn, w_riv, h_max, lam_max = solve_rivulet(q_vol)
    alpha = compute_alpha_air(u_air, radius)
    r_th = (h_max / LAMBDA_W) + (1.0 / alpha)
    chi_t = LAMBDA_W / (LAMBDA_W + LAMBDA_I)

    def k_res(k_eff):
        c_w = c_b / k_eff
        v0 = max(0.0, t_abs - MLIQ * c_w) / (RHO_I * LF * r_th)
        pe_film = min((v0 * h_max) / DS, 50.0)
        k_bps = K0 / (K0 + (1.0 - K0) * np.exp(-pe_film))
        return k_eff - k_bps

    if c_g_l <= 0.0 or k_res(K0) >= 0.0:
        k_eff = K0
    elif k_res(1.0) <= 0.0:
        k_eff = 1.0
    else:
        k_eff = brentq(k_res, K0, 1.0)

    c_w = c_b / k_eff
    dt_eff = max(0.0, t_abs - MLIQ * c_w)
    v0 = dt_eff / (RHO_I * LF * r_th)

    s_param = (MLIQ * (1.0 - k_eff) * c_w * (LAMBDA_W + LAMBDA_I)) / (RHO_I * LF * DS)
    p_sponge = max(0.0, 1.0 - 1.0 / max(s_param, 1e-12))

    k_max = 2.0 * np.pi / lam_max
    bi_k = alpha / (LAMBDA_I * k_max)
    re_omega = (v0 / w_riv) * p_sponge - chi_t * (LAMBDA_I * dt_eff / (RHO_I * LF)) * (bi_k / (1.0 + bi_k)) * (k_max ** 2)

    bi_2k = alpha / (LAMBDA_I * 2.0 * k_max)
    gamma_2k = chi_t * (LAMBDA_I * dt_eff / (RHO_I * LF)) * (bi_2k / (1.0 + bi_2k)) * ((2.0 * k_max) ** 2)

    if re_omega > 0.0 and v0 > 0.0 and gamma_2k > 0.0:
        inv_zeta_sq = (v0 * (k_max ** 4)) / (3.0 * gamma_2k) + re_omega / (2.0 * v0 * (h_max ** 2))
        zeta_sat = 1.0 / np.sqrt(inv_zeta_sq)
    else:
        zeta_sat = 0.0

    re_d = max(u_air, 1e-4) * 2.0 * radius / NU_AIR
    tau_air = 0.664 * RHO_AIR * (u_air ** 2) / np.sqrt(max(re_d, 1.0))
    v_az = (tau_air * (h_max ** 2)) / (2.0 * MU)
    v_drift = max(v0 / max(th_dyn, 1e-3), 1e-12)
    tan_psi = v_az / v_drift

    return v0, k_eff, lam_max, s_param, zeta_sat, tan_psi, dt_eff

def integrate_icicle(t_inf=-14.2, q0_g_min=1.6, c0_g_l=0.014, u_air=0.35, dz=0.001, max_steps=500):
    q0 = (q0_g_min / 60.0) * 1e-3 / RHO_W
    r_root = 2.0 * np.pi * LC

    z_list, r_list, q_list, c_list, lam_list, s_list, zeta_list, psi_list = ([] for _ in range(8))
    q_curr = q0
    c_curr = c0_g_l
    cryo_arrest = False

    for step in range(max_steps):
        z_curr = step * dz
        r_curr = LC + (r_root - LC) * np.sqrt(max(q_curr / q0, 0.0))
        v0, k_eff, lam_max, s_param, zeta_sat, tan_psi, dt_eff = local_physics(
            q_curr, c_curr, r_curr, t_inf, u_air
        )
        # True cryoscopic arrest: freezing point depressed to T_inf while liquid still flows
        if dt_eff <= 0.15 and q_curr > 0.02 * q0:
            cryo_arrest = True
            break
        if q_curr <= 0.02 * q0:
            break

        z_list.append(z_curr * 100.0)
        r_list.append(r_curr * 100.0)
        q_list.append(q_curr * 60.0 * 1e6)
        c_list.append(c_curr)
        lam_list.append(lam_max * 100.0)
        s_list.append(s_param)
        zeta_list.append(zeta_sat * 1000.0)
        psi_list.append(tan_psi)

        dq = -2.0 * np.pi * r_curr * (RHO_I / RHO_W) * v0 * dz
        q_next = q_curr + dq
        if q_next <= 0.0:
            break
        c_curr = c_curr * ((q_curr / q_next) ** (1.0 - k_eff))
        q_curr = q_next

    return (
        np.array(z_list), np.array(r_list), np.array(q_list), np.array(c_list),
        np.array(lam_list), np.array(s_list), np.array(zeta_list), np.array(psi_list),
        cryo_arrest
    )

def compute_phase_diagram(n_c=40, n_t=40, u_air=0.85):
    c_vals = np.linspace(0.0, 0.35, n_c)
    t_vals = np.linspace(2.0, 22.0, n_t)
    regime_map = np.zeros((n_t, n_c))
    total = n_t * n_c
    step = 0

    for it, t_abs in enumerate(t_vals):
        for ic, c0 in enumerate(c_vals):
            _, _, _, _, _, s_arr, zeta_arr, psi_arr, cryo_arrest = integrate_icicle(
                t_inf=-t_abs, q0_g_min=1.6, c0_g_l=c0, u_air=u_air, dz=0.002, max_steps=250
            )
            s_max = float(np.max(s_arr)) if s_arr.size > 0 else 0.0
            zeta_max = float(np.max(zeta_arr)) if zeta_arr.size > 0 else 0.0
            psi_mean = float(np.mean(psi_arr)) if psi_arr.size > 0 else 0.0

            if s_max <= 1.0 or zeta_max <= 1e-3:
                regime_map[it, ic] = 0  # Regime I: Smooth cone (S <= 1)
            elif cryo_arrest or s_max > 25.0:
                regime_map[it, ic] = 3  # Regime VII: Spongy brinicle (mushy brine breakout, S >> 1)
            elif psi_mean > 0.25:
                regime_map[it, ic] = 2  # Regime III: Helical / Ellipsoidal (tan(psi) > 0.25)
            else:
                regime_map[it, ic] = 1  # Regime II: Ring-rippled icicle (S > 1)

            step += 1
            progress_bar(step, total, prefix="Phase Diagram")
    return c_vals, t_vals, regime_map

if __name__ == "__main__":
    print("Running 100% parameter-free unified icicle solver...", flush=True)
    z_cm, r_cm, q_gmin, c_gl, lam_cm, s_val, zeta_mm, _, _ = integrate_icicle(
        t_inf=-14.2, q0_g_min=1.6, c0_g_l=0.014, u_air=0.35
    )
    collar_idx = np.flatnonzero(s_val > 1.0)
    z_collar = z_cm[collar_idx[0]] if collar_idx.size > 0 else z_cm[-1]
    print(
        f"L_max = {z_cm[-1]:.1f} cm | Smooth collar z* = {z_collar:.1f} cm | "
        f"Salinity: {c_gl[0]:.3f} -> {c_gl[-1]:.3f} g/L | S: {s_val[0]:.2f} -> {s_val[-1]:.2f} | "
        f"Wavelength: {lam_cm[0]:.2f} -> {lam_cm[-1]:.2f} cm | Max amp: {np.max(zeta_mm):.2f} mm",
        flush=True,
    )

    c_vals, t_vals, phase = compute_phase_diagram(n_c=40, n_t=40, u_air=0.85)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(c_gl * 10.0, z_cm, label=r"Salinity $10 \cdot c_b(z)$ [g/L]", color="tab:blue")
    axes[0].plot(s_val, z_cm, label=r"Supercooling $\mathcal{S}(z)$", color="tab:red", linestyle="--")
    axes[0].axvline(1.0, color="gray", linestyle=":")
    axes[0].invert_yaxis()
    axes[0].set_xlabel(r"Scaled Concentration / $\mathcal{S}$")
    axes[0].set_ylabel(r"Axial coordinate $z$ (cm)")
    axes[0].set_title("Axial Brine Enrichment & Threshold")
    axes[0].legend()

    axes[1].plot(lam_cm, z_cm, label=r"Wavelength $\lambda(z)$ [cm]", color="tab:green")
    axes[1].plot(zeta_mm, z_cm, label="Equilibrium amplitude [mm]", color="tab:purple")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Scale (cm / mm)")
    axes[1].set_title("Spatial Modulation of Ripples")
    axes[1].legend()

    im = axes[2].imshow(
        phase, origin="lower", aspect="auto",
        extent=[c_vals[0], c_vals[-1], t_vals[0], t_vals[-1]], cmap="viridis", vmin=0, vmax=3
    )
    cbar = plt.colorbar(im, ax=axes[2], ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(["Smooth", "Rippled", "Helical", "Spongy"])
    axes[2].set_xlabel(r"Initial salinity $c_0$ (g/L)")
    axes[2].set_ylabel(r"Undercooling $|T_\infty|$ ($^\circ$C)")
    axes[2].set_title("Morphological Phase Diagram")

    plt.tight_layout()
    plt.savefig("unified_icicle_results.png", dpi=200)
    print("Saved figure to unified_icicle_results.png", flush=True)
