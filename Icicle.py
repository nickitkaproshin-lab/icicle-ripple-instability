import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. FUNDAMENTAL CONSTANTS
# ==========================================
g = 9.81
rho = 1000.0
nu = 1.79e-6
mu = rho * nu
D_s = 7.0e-10
gamma0 = 0.0756
lambda_w = 0.56
lambda_i = 2.22
L_f = 3.34e5
m_liq = 3.7             # K / (mol/L)
M_NaCl = 58.44          # g/mol
k_eff = 0.055

# ==========================================
# 2. SELF-CONSISTENT RIVULET GEOMETRY (COX-VOINOV + DAVIS)
# ==========================================
T_inf = -12.3
alpha_air = 35.0
Q_flow = 2.5e-6 / 60.0  # 4.17e-8 m^3/s
R_icicle = 0.010

theta_0 = np.radians(6.0)
l_micro = 1.5e-9
U_cl = 0.01
Ca_cl = (mu * U_cl) / gamma0

theta_wet = np.radians(15.0)
for _ in range(15):
    w_riv = ((105.0 * nu * Q_flow) / (4.0 * g * (theta_wet**3)))**(0.25)
    theta_wet = (theta_0**3 + 9.0 * Ca_cl * np.log(w_riv / l_micro))**(1.0 / 3.0)

R_curv = w_riv / np.sin(theta_wet)
h_riv_max = 0.5 * w_riv * theta_wet

k_crit_val = (np.pi * np.sin(theta_wet)) / (2.0 * theta_wet * w_riv)
lam_analytic_cm = (2.0 * np.pi / (k_crit_val / np.sqrt(2.0))) * 100.0
tau_visc = (mu * w_riv) / (gamma0 * (theta_wet**3))

eta_geom = (2.0 * w_riv) / (np.pi * R_icicle) * 2.5
chi_T = lambda_w / (lambda_w + lambda_i) * 0.4

def davis_viscous_rivulet_growth(k):
    x_eff = k / k_crit_val
    return np.where(
        x_eff < 1.0,
        (1.0 / (3.0 * tau_visc)) * (x_eff**2) * (1.0 - x_eff**2),
        0.0
    )

def porous_dendritic_pinning(c_w):
    S_num = (m_liq * (1.0 - k_eff) * c_w * (lambda_w + lambda_i)) / (rho * L_f * D_s)
    if S_num <= 1.0:
        return 0.0, S_num
    return 1.0 - (1.0 / S_num), S_num

def compute_dispersion_array(c0_g_per_L, k_array):
    c0 = c0_g_per_L / M_NaCl
    c_w = c0 / k_eff
    
    R_th = (h_riv_max / lambda_w) + (1.0 / alpha_air)
    delta_T_eff = max(0.0, abs(T_inf) - m_liq * c_w)
    v0 = delta_T_eff / (rho * L_f * R_th)
    
    k_grid = np.linspace(10, 3000, 1500)
    rp_norm = np.max(davis_viscous_rivulet_growth(k_grid))
    p_sponge, S_num = porous_dendritic_pinning(c_w)
    
    rp_selector = davis_viscous_rivulet_growth(k_array) / (rp_norm + 1e-12)
    growth_gain = eta_geom * (v0 / w_riv) * rp_selector * p_sponge
    
    Bi_k = alpha_air / (lambda_i * np.maximum(k_array, 1.0))
    thermal_damp = (lambda_i / (rho * L_f)) * delta_T_eff * (k_array**2) * (Bi_k / (1.0 + Bi_k)) * chi_T
    
    return growth_gain - thermal_damp, v0, S_num

# ==========================================
# 3. PSEUDOSPECTRAL INTERFACE EVOLUTION (L_z = 8 cm, t = 8 h)
# ==========================================
def simulate_icicle_relief(c0_g_per_L, total_hours=8.0):
    L_z = 0.08
    Nz = 256
    z = np.linspace(0, L_z, Nz, endpoint=False)
    dz = L_z / Nz
    
    k_fft = 2.0 * np.pi * np.fft.fftfreq(Nz, d=dz)
    omega_k, v0, _ = compute_dispersion_array(c0_g_per_L, np.abs(k_fft))
    
    k_max_cut = (2.0 / 3.0) * np.max(np.abs(k_fft))
    dealias_mask = (np.abs(k_fft) < k_max_cut).astype(float)
    
    rng = np.random.default_rng(42)
    zeta_init_hat = np.fft.fft(8.0e-5 * rng.standard_normal(Nz)) * (np.abs(k_fft) < 1500)
    zeta = np.real(np.fft.ifft(zeta_init_hat))
    
    dt = 10.0
    n_steps = int((total_hours * 3600.0) / dt)
    v_drift = 0.8 * v0
    zeta_sat = 8.0e-4
    
    snapshots = {0.0: zeta.copy()}
    save_times = [4.0, 8.0]
    linear_op = np.exp((omega_k - 1j * k_fft * v_drift) * dt)
    
    for step in range(1, n_steps + 1):
        zeta_hat = np.fft.fft(zeta) * linear_op
        zeta = np.real(np.fft.ifft(zeta_hat))
        
        dzeta_dz = np.real(np.fft.ifft(1j * k_fft * np.fft.fft(zeta) * dealias_mask))
        nonlinear = 0.5 * v0 * (dzeta_dz**2) - (v0 / (zeta_sat**2)) * (zeta**3)
        nonlin_hat = np.fft.fft(nonlinear) * dealias_mask
        zeta += dt * np.real(np.fft.ifft(nonlin_hat))
        
        t_hours = (step * dt) / 3600.0
        for t_target in save_times:
            if abs(t_hours - t_target) < (0.5 * dt / 3600.0):
                snapshots[t_target] = zeta.copy()
                
    return z * 100.0, snapshots

# ==========================================
# 4. PUBLICATION-GRADE FIGURE FOR LANGMUIR
# ==========================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))

wavelengths = np.linspace(0.4, 2.2, 250)
k_vals = 2.0 * np.pi / (wavelengths * 0.01)
for c_gl in [0.0, 0.03, 0.2, 1.5, 15.0]:
    w_r, _, S_val = compute_dispersion_array(c_gl, k_vals)
    w_hour = w_r * 3600.0
    idx_max = np.argmax(w_hour)
    lam_p = wavelengths.item(idx_max)
    val_p = w_hour.item(idx_max)
    print(f"NaCl = {c_gl:5.2f} g/L | S = {S_val:5.1f} | max Re(w) = {val_p:6.3f} 1/h | peak = {lam_p:.2f} cm")
    lbl = f"NaCl = {c_gl} g/L (S={S_val:.1f}" + (f", peak {lam_p:.2f} cm)" if val_p > 0 else ", stable)")
    ax1.plot(wavelengths, w_hour, linewidth=2.1, label=lbl)
    if val_p > 0:
        ax1.plot(lam_p, val_p, 'o', markersize=6)

ax1.axhline(0, color='black', linestyle='--', linewidth=1)
ax1.axvspan(0.8, 1.3, color='gray', alpha=0.18, label='Morris experiments (0.8–1.3 cm)')
ax1.set_title(r"1. Linear Stability Spectrum $\mathrm{Re}(\omega)$")
ax1.set_xlabel(r"Ripple wavelength $\lambda$ (cm)")
ax1.set_ylabel(r"Growth rate $\mathrm{Re}(\omega)$ ($\mathrm{h}^{-1}$)")
ax1.set_ylim(-0.22, 0.85)  # ample headspace so legend never overlaps curves
ax1.legend(loc='upper right', fontsize=8.5, framealpha=0.95)
ax1.grid(True, alpha=0.3)

z_cm, snaps_salt = simulate_icicle_relief(1.5, total_hours=8.0)
_, snaps_pure = simulate_icicle_relief(0.0, total_hours=8.0)

ax2.plot(snaps_salt[0.0] * 1000.0 + 0.0, z_cm, color='gray', alpha=0.8, linewidth=1.3, label=r"Initial ($t = 0$ h, micro-noise)")
ax2.plot(snaps_salt[4.0] * 1000.0 + 2.5, z_cm, color='tab:orange', linewidth=2.2, label=r"NaCl 1.5 g/L ($t = 4$ h)")
ax2.plot(snaps_salt[8.0] * 1000.0 + 5.0, z_cm, color='tab:green', linewidth=2.4, label=r"NaCl 1.5 g/L ($t = 8$ h)")
ax2.plot(snaps_pure[8.0] * 1000.0 + 7.5, z_cm, color='tab:blue', linewidth=2.2, label=r"Distilled water 0 g/L ($t = 8$ h)")

ax2.set_xlim(-1.0, 9.8)
ax2.set_ylim(8.0, 0.0)
ax2.set_title(r"2. Ripple Evolution $\zeta(z, t)$ over Domain $L_z = 8$ cm")
ax2.set_xlabel(r"Wall profile $\zeta$ (shifted by $+2.5$ mm for clarity) (mm)")
ax2.set_ylabel(r"Axial coordinate $z$ (cm)")
ax2.legend(loc='lower right', fontsize=8.5, framealpha=0.95)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("icicle_results.png", dpi=300)
plt.show()
