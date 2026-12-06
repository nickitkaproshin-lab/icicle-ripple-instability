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
PR_AIR = 0.71
LF = 3.34e5
K0 = 0.012
MLIQ = 3.7
M_NACL = 58.44
THETA_0 = np.radians(6.0)
L_MICRO = 1.5e-9
U_CL = 0.01

# ==========================================
# 2. LABORATORY CONDITIONS (Section 6.1)
# ==========================================
T_INF = -12.3
U_AIR = 0.35            # Cold-room convective air draft (m/s)
Q_FLOW = 2.5e-6 / 60.0  # 2.5 g/min = 4.17e-8 m^3/s
R_ICICLE = 0.010        # Nominal cylinder radius 1.0 cm

def compute_alpha_air(u_air, radius):
    # Churchill-Bernstein correlation for a cylinder in cross-flow
    d = 2.0 * radius
    re = max(u_air, 1e-4) * d / NU_AIR
    nu_d = 0.3 + (0.62 * (re ** 0.5) * (PR_AIR ** (1.0 / 3.0))) / (
        (1.0 + (0.4 / PR_AIR) ** (2.0 / 3.0)) ** 0.25
    )
    return LAMBDA_AIR * nu_d / d

ALPHA_AIR = compute_alpha_air(U_AIR, R_ICICLE)

def solve_rivulet(q_vol):
    ca_cl = (MU * U_CL) / GAMMA0

    def res(th):
        w = ((105.0 * NU * q_vol) / (4.0 * G * (th ** 3))) ** 0.25
        return th ** 3 - THETA_0 ** 3 - 9.0 * ca_cl * np.log(max(w / L_MICRO, 10.0))

    th_dyn = brentq(res, 1e-3, 1.5)
    w_riv = ((105.0 * NU * q_vol) / (4.0 * G * (th_dyn ** 3))) ** 0.25
    h_max = 0.5 * w_riv * th_dyn
    k_crit = (np.pi * np.sin(th_dyn)) / (2.0 * th_dyn * w_riv)
    lam_max = (4.0 * np.sqrt(2.0) * th_dyn / np.sin(th_dyn)) * w_riv
    tau_visc = (MU * w_riv) / (GAMMA0 * (th_dyn ** 3))
    return th_dyn, w_riv, h_max, k_crit, lam_max, tau_visc

THETA_DYN, W_RIV, H_MAX, K_CRIT, LAM_MAX, TAU_VISC = solve_rivulet(Q_FLOW)
R_TH = (H_MAX / LAMBDA_W) + (1.0 / ALPHA_AIR)
CHI_T = LAMBDA_W / (LAMBDA_W + LAMBDA_I)

def solve_bps_film_keff(c0_g_l):
    if c0_g_l <= 0.0:
        v0 = abs(T_INF) / (RHO_I * LF * R_TH)
        return K0, 0.0, v0

    c_b = c0_g_l / M_NACL

    def k_res(k_eff):
        c_w = c_b / k_eff
        v0 = max(0.0, abs(T_INF) - MLIQ * c_w) / (RHO_I * LF * R_TH)
        pe_film = min((v0 * H_MAX) / DS, 50.0)
        k_bps = K0 / (K0 + (1.0 - K0) * np.exp(-pe_film))
        return k_eff - k_bps

    if k_res(K0) >= 0.0:
        k_eff = K0
    elif k_res(1.0) <= 0.0:
        k_eff = 1.0
    else:
        k_eff = brentq(k_res, K0, 1.0)

    c_w = c_b / k_eff
    v0 = max(0.0, abs(T_INF) - MLIQ * c_w) / (RHO_I * LF * R_TH)
    return k_eff, c_w, v0

def davis_growth(k):
    x_eff = k / K_CRIT
    return np.where(x_eff < 1.0, (1.0 / (3.0 * TAU_VISC)) * (x_eff ** 2) * (1.0 - x_eff ** 2), 0.0)

def compute_dispersion_and_landau(c0_g_l, k_array):
    k_eff, c_w, v0 = solve_bps_film_keff(c0_g_l)
    dt_eff = max(0.0, abs(T_INF) - MLIQ * c_w)

    s_num = (MLIQ * (1.0 - k_eff) * c_w * (LAMBDA_W + LAMBDA_I)) / (RHO_I * LF * DS)
    p_sponge = max(0.0, 1.0 - 1.0 / max(s_num, 1e-12))

    k_max = 2.0 * np.pi / LAM_MAX
    x_m = k_max / K_CRIT
    omega_rp_max = (1.0 / (3.0 * TAU_VISC)) * (x_m ** 2) * (1.0 - x_m ** 2)

    # Local 1D rivulet-line stability (along the wetted streak)
    rp_norm = davis_growth(k_array) / (omega_rp_max + 1e-12)
    gain = (v0 / W_RIV) * rp_norm * p_sponge
    bi_k = ALPHA_AIR / (LAMBDA_I * np.maximum(k_array, 1.0))
    damp = CHI_T * (LAMBDA_I * dt_eff / (RHO_I * LF)) * (bi_k / (1.0 + bi_k)) * (k_array ** 2)
    re_omega = gain - damp

    # Full Stuart-Landau cubic saturation coefficient, Eq. (13)
    w_max_lin = float(np.max(re_omega))
    bi_2k = ALPHA_AIR / (LAMBDA_I * 2.0 * k_max)
    gamma_2k = CHI_T * (LAMBDA_I * dt_eff / (RHO_I * LF)) * (bi_2k / (1.0 + bi_2k)) * ((2.0 * k_max) ** 2)

    if w_max_lin > 0.0 and v0 > 0.0 and gamma_2k > 0.0:
        lambda_cubic = (v0 ** 2) * (k_max ** 4) / (3.0 * gamma_2k) + w_max_lin / (2.0 * (H_MAX ** 2))
        zeta_sat_mm = np.sqrt(w_max_lin / lambda_cubic) * 1000.0
    else:
        lambda_cubic = 0.0
        zeta_sat_mm = 0.0

    return re_omega, v0, s_num, k_eff, lambda_cubic, zeta_sat_mm

def simulate_icicle_relief(c0_g_l, total_hours=8.0):
    l_z, nz = 0.08, 256
    z = np.linspace(0, l_z, nz, endpoint=False)
    dz = l_z / nz
    k_fft = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)
    omega_k, v0, _, _, lambda_cubic, _ = compute_dispersion_and_landau(c0_g_l, np.abs(k_fft))

    dealias = (np.abs(k_fft) < (2.0 / 3.0) * np.max(np.abs(k_fft))).astype(float)
    rng = np.random.default_rng(42)
    zeta = np.real(np.fft.ifft(np.fft.fft(4.0e-5 * rng.standard_normal(nz)) * (np.abs(k_fft) < 1500)))

    dt = 10.0
    n_steps = int((total_hours * 3600.0) / dt)
    snapshots = {0.0: zeta.copy()}
    linear_op = np.exp((omega_k - 1j * k_fft * v0) * dt)

    for step in range(1, n_steps + 1):
        zeta = np.real(np.fft.ifft(np.fft.fft(zeta) * linear_op))
        dzeta = np.real(np.fft.ifft(1j * k_fft * np.fft.fft(zeta) * dealias))
        nonlin = 0.5 * v0 * (dzeta ** 2) - lambda_cubic * (zeta ** 3)
        zeta += dt * np.real(np.fft.ifft(np.fft.fft(nonlin) * dealias))
        t_h = (step * dt) / 3600.0
        for target in (4.0, 8.0):
            if abs(t_h - target) < (0.5 * dt / 3600.0):
                snapshots[target] = zeta.copy()
    return z * 100.0, snapshots

if __name__ == "__main__":
    print(f"Churchill-Bernstein alpha_air = {ALPHA_AIR:.2f} W/(m^2 K)")
    print(f"Rivulet: theta_dyn = {np.degrees(THETA_DYN):.2f} deg, w_riv = {W_RIV*1000:.2f} mm, lambda_max = {LAM_MAX*100:.2f} cm\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    wavelengths = np.linspace(0.4, 2.2, 250)
    k_vals = 2.0 * np.pi / (wavelengths * 0.01)

    for c_gl in [0.0, 0.015, 0.2, 1.5, 15.0]:
        w_r, _, s_val, k_eff_val, _, z_sat = compute_dispersion_and_landau(c_gl, k_vals)
        w_hour = w_r * 3600.0
        idx = int(np.argmax(w_hour))
        lam_p, val_p = float(wavelengths[idx]), float(w_hour[idx])
        print(
            f"NaCl = {c_gl:6.3f} g/L | k_eff = {k_eff_val:.3f} | S = {s_val:6.1f} | "
            f"peak = {lam_p:.2f} cm | Re(w)_max = {val_p:+.3f} h^-1 | zeta_sat = {z_sat:.2f} mm"
        )
        lbl = f"NaCl = {c_gl} g/L (S={s_val:.1f}" + (f", peak {lam_p:.2f} cm)" if val_p > 0 else ", stable)")
        ax1.plot(wavelengths, w_hour, linewidth=2.1, label=lbl)
        if val_p > 0:
            ax1.plot(lam_p, val_p, "o", markersize=6)

    ax1.axhline(0, color="black", linestyle="--", linewidth=1)
    ax1.axvspan(0.8, 1.3, color="gray", alpha=0.18, label="Morris experiments (0.8–1.3 cm)")
    ax1.set_title(r"1. Linear Stability Spectrum $\mathrm{Re}(\omega)$")
    ax1.set_xlabel(r"Ripple wavelength $\lambda$ (cm)")
    ax1.set_ylabel(r"Growth rate $\mathrm{Re}(\omega)$ ($\mathrm{h}^{-1}$)")
    ax1.set_ylim(-0.25, 0.90)
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    ax1.grid(True, alpha=0.3)

    z_cm, snaps_salt = simulate_icicle_relief(1.5, total_hours=8.0)
    _, snaps_pure = simulate_icicle_relief(0.0, total_hours=8.0)

    ax2.plot(snaps_salt[0.0] * 1000.0 + 0.0, z_cm, color="gray", alpha=0.8, linewidth=1.3, label=r"Initial ($t = 0$ h, micro-noise)")
    ax2.plot(snaps_salt[4.0] * 1000.0 + 2.5, z_cm, color="tab:orange", linewidth=2.2, label=r"NaCl 1.5 g/L ($t = 4$ h)")
    ax2.plot(snaps_salt[8.0] * 1000.0 + 5.0, z_cm, color="tab:green", linewidth=2.4, label=r"NaCl 1.5 g/L ($t = 8$ h)")
    ax2.plot(snaps_pure[8.0] * 1000.0 + 7.5, z_cm, color="tab:blue", linewidth=2.2, label=r"Distilled water 0 g/L ($t = 8$ h)")

    ax2.set_xlim(-1.0, 9.8)
    ax2.set_ylim(8.0, 0.0)
    ax2.set_title(r"2. Ripple Evolution $\zeta(z, t)$ over Domain $L_z = 8$ cm")
    ax2.set_xlabel(r"Wall profile $\zeta$ (shifted by $+2.5$ mm for clarity) (mm)")
    ax2.set_ylabel(r"Axial coordinate $z$ (cm)")
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("icicle_results.png", dpi=300)
    print("\nSaved clean icicle_results.png!")

