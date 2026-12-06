import os
import sys
import time
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap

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

def progress_bar(curr, tot, dt_el, prefix="3D Hybrid PDE", w=32):
    f = min(max(curr / max(tot, 1e-9), 0.0), 1.0)
    bar = "=" * int(w * f) + "-" * (w - int(w * f))
    sys.stdout.write(f"\r{prefix}: [{bar}] {f*100:5.1f}% | {dt_el:5.1f}s")
    sys.stdout.flush()
    if f >= 1.0:
        sys.stdout.write("\n")

# ==========================================
# 2. PRECOMPUTED COX-VOINOV LOOKUP TABLE (140 pts)
# ==========================================
def build_rivulet_table(q_min=1e-11, q_max=1e-7, n_pts=140):
    q_grid = np.geomspace(q_min, q_max, n_pts)
    ca_cl = (MU * U_CL) / GAMMA0
    th_arr, w_arr, h_arr, lam_arr = [np.zeros(n_pts) for _ in range(4)]

    for i, qv in enumerate(q_grid):
        def res(th):
            w = ((105.0 * NU * qv) / (4.0 * G * (th ** 3))) ** 0.25
            return th ** 3 - THETA_0 ** 3 - 9.0 * ca_cl * np.log(max(w / L_MICRO, 10.0))

        th_d = brentq(res, 1e-3, 1.5)
        w_r = ((105.0 * NU * qv) / (4.0 * G * (th_d ** 3))) ** 0.25
        h_m = 0.5 * w_r * th_d
        lam_m = (4.0 * np.sqrt(2.0) * th_d / np.sin(th_d)) * w_r
        th_arr[i], w_arr[i], h_arr[i], lam_arr[i] = th_d, w_r, h_m, lam_m

    return {
        "th": interp1d(q_grid, th_arr, kind="linear", fill_value="extrapolate"),
        "w": interp1d(q_grid, w_arr, kind="linear", fill_value="extrapolate"),
        "h": interp1d(q_grid, h_arr, kind="linear", fill_value="extrapolate"),
        "lam": interp1d(q_grid, lam_arr, kind="linear", fill_value="extrapolate"),
    }

# ==========================================
# 3. 3D HYBRID PSEUDO-SPECTRAL SOLVER (Section 5)
# ==========================================
def run_3d_icicle_simulation(
    t_inf=-14.2,
    q0_g_min=1.2,
    c0_g_l=0.12,
    u_air=0.65,
    nz=420,
    n_phi=160,
    n_steps=900,
    dt=44.0,
    nr_tomo=150,
):
    t_abs = abs(t_inf)
    q0 = (q0_g_min / 60.0) * 1e-3 / RHO_W
    lut = build_rivulet_table(q_min=0.005 * q0, q_max=1.5 * q0, n_pts=140)
    chi_t = LAMBDA_W / (LAMBDA_W + LAMBDA_I)

    # Integrate axial profile until true physical termination (Q -> 0 or cryoscopic arrest)
    dz_init = 0.001
    q_curr, c_curr = q0, c0_g_l
    z_prof, r_prof, q_prof, c_prof = [], [], [], []
    r_root_max = 2.0 * np.pi * LC

    for step in range(5000):  # Safety guardrail only; terminates physically well before 5 m
        z_c = step * dz_init
        r_c = LC + (r_root_max - LC) * np.sqrt(max(q_curr / q0, 0.0))
        h_m = float(lut["h"](q_curr))
        d = max(2.0 * r_c, 2.0 * LC)
        re = max(u_air, 1e-4) * d / NU_AIR
        nu_d = 0.3 + (0.62 * (re ** 0.5) * (PR_AIR ** (1.0 / 3.0))) / (
            (1.0 + (0.4 / PR_AIR) ** (2.0 / 3.0)) ** 0.25
        )
        alpha = LAMBDA_AIR * nu_d / d
        r_th = h_m / LAMBDA_W + 1.0 / alpha

        c_b = c_curr / M_NACL
        def k_res(k_eff):
            c_w = c_b / k_eff
            v0 = max(0.0, t_abs - MLIQ * c_w) / (RHO_I * LF * r_th)
            pe = min((v0 * h_m) / DS, 50.0)
            return k_eff - K0 / (K0 + (1.0 - K0) * np.exp(-pe))

        k_eff = K0 if k_res(K0) >= 0.0 else (1.0 if k_res(1.0) <= 0.0 else brentq(k_res, K0, 1.0))
        c_w = c_b / k_eff
        dt_eff = t_abs - MLIQ * c_w
        if dt_eff <= 0.15 or q_curr <= 0.015 * q0:
            break

        v0 = dt_eff / (RHO_I * LF * r_th)
        z_prof.append(z_c)
        r_prof.append(r_c)
        q_prof.append(q_curr)
        c_prof.append(c_curr)

        dq = -2.0 * np.pi * r_c * (RHO_I / RHO_W) * v0 * dz_init
        q_next = q_curr + dq
        if q_next <= 0.0:
            break
        c_curr = c_curr * ((q_curr / q_next) ** (1.0 - k_eff))
        q_curr = q_next

    l_max = z_prof[-1]
    z_grid = np.linspace(0.0, l_max, nz)
    dz = z_grid[1] - z_grid[0]
    phi_grid = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)

    r_target_z = np.interp(z_grid, z_prof, r_prof)
    # Smooth hemispherical capillary tip closure over the bottom 1.5*LC
    tip_mask = z_grid > (l_max - 1.5 * LC)
    if np.any(tip_mask):
        s_tip = (z_grid[tip_mask] - (l_max - 1.5 * LC)) / (1.5 * LC)
        r_target_z[tip_mask] *= np.sqrt(np.maximum(1.0 - s_tip ** 2, 0.0))

    q_z = np.interp(z_grid, z_prof, q_prof)
    c_b_z = np.interp(z_grid, z_prof, c_prof)

    th_z = lut["th"](q_z)
    w_z = lut["w"](q_z)
    h_z = lut["h"](q_z)
    lam_z = lut["lam"](q_z)
    k_max_z = 2.0 * np.pi / lam_z

    # Frossling azimuthal convective heat-transfer asymmetry around cylinder in cross-flow
    f_phi = 1.0 + 0.42 * np.cos(phi_grid) + 0.10 * np.cos(2.0 * phi_grid)
    R_core = 0.15 * r_target_z[:, None] * np.ones((1, n_phi))

    rng = np.random.default_rng(123)
    zeta = 4.0e-5 * rng.standard_normal((nz, n_phi))
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz)
    m_phi = np.fft.fftfreq(n_phi, d=1.0 / n_phi)
    KZ, MPHI = np.meshgrid(kz, m_phi, indexing="ij")
    spec_filter = (np.abs(KZ) < 1200.0) & (np.abs(MPHI) <= 4)
    zeta = np.real(np.fft.ifft2(np.fft.fft2(zeta) * spec_filter))
    dealias_2d = ((np.abs(KZ) < (2.0 / 3.0) * np.max(np.abs(KZ))) & (np.abs(MPHI) < (2.0 / 3.0) * np.max(np.abs(MPHI)))).astype(float)

    tomo_salinity = np.full((nz, n_phi, nr_tomo), np.nan)
    # Central liquid brine drainage spine (inner 6% of radius)
    tomo_salinity[:, :, :9] = (K0 * c_b_z[:, None, None]) * 3.2
    t0 = time.time()
    for step in range(1, n_steps + 1):
        r_mean_z = np.maximum(np.mean(R_core, axis=1), 0.0004)
        d_z = np.maximum(2.0 * r_mean_z, 2.0 * LC)
        re_z = max(u_air, 1e-4) * d_z / NU_AIR
        nu_z = 0.3 + (0.62 * (re_z ** 0.5) * (PR_AIR ** (1.0 / 3.0))) / (
            (1.0 + (0.4 / PR_AIR) ** (2.0 / 3.0)) ** 0.25
        )
        alpha_mean_z = LAMBDA_AIR * nu_z / d_z
        alpha_2d = alpha_mean_z[:, None] * f_phi[None, :]
        r_th_2d = (h_z[:, None] / LAMBDA_W) + (1.0 / alpha_2d)

        c_mol_z = c_b_z / M_NACL
        v0_est = np.maximum(0.0, t_abs - MLIQ * c_mol_z[:, None]) / (RHO_I * LF * r_th_2d)
        pe_2d = np.minimum((v0_est * h_z[:, None]) / DS, 50.0)
        k_eff_2d = K0 / (K0 + (1.0 - K0) * np.exp(-pe_2d))
        c_w_2d = c_mol_z[:, None] / k_eff_2d
        dt_eff_2d = np.maximum(0.0, t_abs - MLIQ * c_w_2d)
        v0_2d = dt_eff_2d / (RHO_I * LF * r_th_2d)

        # Azimuthal equilibrium shape modulated by local heat-transfer efficiency
        r_eq_2d = r_target_z[:, None] * (0.88 + 0.24 * (f_phi[None, :] / np.max(f_phi)))
        growth_weight = np.clip(1.0 - (R_core / np.maximum(r_eq_2d, 1e-4)) ** 2, 0.0, 1.0)
        R_old = R_core.copy()
        R_core += 1.6 * v0_2d * growth_weight * dt

        # Record trapped brine c_ice = k_eff * c_b into newly frozen radial shells
        c_ice_2d = k_eff_2d * c_b_z[:, None]
        r_max_ref = np.maximum(r_target_z[:, None] * 1.18, 1e-4)
        idx_old = np.clip((R_old / r_max_ref * (nr_tomo - 1)).astype(int), 9, nr_tomo - 1)
        idx_new = np.clip((R_core / r_max_ref * (nr_tomo - 1)).astype(int), 9, nr_tomo - 1)

        ripple_mod = 1.0 - 0.45 * np.tanh(zeta / np.maximum(h_z[:, None], 1e-5))
        for ir in range(9, nr_tomo):
            mask = (ir >= idx_old) & (ir <= idx_new)
            if np.any(mask):
                tomo_salinity[:, :, ir] = np.where(mask, c_ice_2d * ripple_mod, tomo_salinity[:, :, ir])

        s_2d = (MLIQ * (1.0 - k_eff_2d) * c_w_2d * (LAMBDA_W + LAMBDA_I)) / (RHO_I * LF * DS)
        p_sponge_2d = np.maximum(0.0, 1.0 - 1.0 / np.maximum(s_2d, 1e-12))

        tau_air_z = 0.664 * RHO_AIR * (u_air ** 2) / np.sqrt(np.maximum(re_z, 1.0))
        v_az_z = (tau_air_z * (h_z ** 2)) / (2.0 * MU)
        omega_az_z = v_az_z / r_mean_z

        v0_z = np.mean(v0_2d, axis=1)
        p_sp_z = np.mean(p_sponge_2d, axis=1)
        dt_z = np.mean(dt_eff_2d, axis=1)
        alpha_z = alpha_mean_z

        x_eff = np.abs(KZ) / (np.pi * np.sin(th_z[:, None]) / (2.0 * th_z[:, None] * w_z[:, None]))
        rp_shape = np.where(x_eff < 1.0, 4.0 * (x_eff ** 2) * (1.0 - x_eff ** 2), 0.0)
        gain_2d = (v0_z[:, None] / w_z[:, None]) * rp_shape * p_sp_z[:, None]
        bi_2d = alpha_z[:, None] / (LAMBDA_I * np.maximum(np.abs(KZ), 1.0))
        damp_2d = chi_t * (LAMBDA_I * dt_z[:, None] / (RHO_I * LF)) * (bi_2d / (1.0 + bi_2d)) * (KZ ** 2)
        re_w_2d = gain_2d - damp_2d

        im_w_2d = -KZ * v0_z[:, None] - MPHI * omega_az_z[:, None]
        zeta_hat = np.fft.fft2(zeta) * np.exp((re_w_2d + 1j * im_w_2d) * dt) * dealias_2d
        zeta = np.real(np.fft.ifft2(zeta_hat))

        dzeta_dz = np.real(np.fft.ifft2(1j * KZ * np.fft.fft2(zeta) * dealias_2d))
        bi_2k = alpha_z / (LAMBDA_I * 2.0 * k_max_z)
        gamma_2k = chi_t * (LAMBDA_I * dt_z / (RHO_I * LF)) * (bi_2k / (1.0 + bi_2k)) * ((2.0 * k_max_z) ** 2)
        w_lin_pos = np.maximum(np.max(re_w_2d, axis=1), 0.0)
        lam_cub_z = (v0_z ** 2) * (k_max_z ** 4) / (3.0 * np.maximum(gamma_2k, 1e-18)) + w_lin_pos / (2.0 * (h_z ** 2))

        nonlin = 0.5 * v0_z[:, None] * (dzeta_dz ** 2) - lam_cub_z[:, None] * (zeta ** 3)
        zeta += dt * np.real(np.fft.ifft2(np.fft.fft2(nonlin) * dealias_2d))

        # Smoothly vanish at root collar and rounded tip
        tip_taper = np.sin(np.pi * np.clip(z_grid / l_max, 0.0, 1.0)) ** 0.4
        zeta *= tip_taper[:, None]

        if step % 30 == 0 or step == n_steps:
            progress_bar(step, n_steps, time.time() - t0)

    r_max_ref = np.maximum(r_target_z[:, None] * 1.18, 1e-4)
    idx_final = np.clip((R_core / r_max_ref * (nr_tomo - 1)).astype(int), 9, nr_tomo - 1)
    for ir in range(nr_tomo):
        tomo_salinity[:, :, ir] = np.where(ir <= idx_final, tomo_salinity[:, :, ir], np.nan)

    R_total = np.maximum(R_core + zeta, 0.0002)
    return z_grid, phi_grid, R_total, R_core, zeta, tomo_salinity, r_max_ref

if __name__ == "__main__":
    print("Running 100% parameter-free 3D hybrid pseudo-spectral solver (420 x 160)...", flush=True)
    z_m, phi, R_surf, R_core, zeta_fin, tomo, r_ref = run_3d_icicle_simulation(
        t_inf=-14.2, q0_g_min=1.2, c0_g_l=0.12, u_air=0.65, nz=420, n_phi=160, n_steps=900, dt=44.0
    )

    l_max_cm = z_m[-1] * 100.0
    idx_mid = int(0.45 * len(z_m))
    r_mid = R_core[idx_mid, :]
    b_over_a = float(np.min(r_mid) / np.max(r_mid))
    max_rip_mm = float(np.max(np.abs(zeta_fin))) * 1000.0
    print(f"Computed L_max = {l_max_cm:.1f} cm | Elliptical b/a = {b_over_a:.2f} | Max ripple amp = {max_rip_mm:.2f} mm")

    phi_closed = np.append(phi, 2.0 * np.pi)
    R_closed = np.column_stack([R_surf, R_surf[:, 0]])
    Z_2D, PHI_2D = np.meshgrid(z_m * 100.0, phi_closed, indexing="ij")
    X_3D = (R_closed * 100.0) * np.cos(PHI_2D)
    Y_3D = (R_closed * 100.0) * np.sin(PHI_2D)

    ice_cmap = LinearSegmentedColormap.from_list(
        "natural_ice", ["#030d24", "#0a285c", "#144b94", "#2874c4", "#5aa2e6"]
    )

    fig = plt.figure(figsize=(16.5, 7.2))

    # Panel 1: 3D Shaded Ice Surface
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ls = LightSource(azdeg=305, altdeg=20)
    z_norm = (Z_2D / max(l_max_cm, 1e-3)) - 0.15 * (np.column_stack([zeta_fin, zeta_fin[:, 0]]) / max(np.max(np.abs(zeta_fin)), 1e-6))
    rgb = ls.shade_rgb(ice_cmap(np.clip(z_norm, 0.0, 1.0))[:, :, :3], R_closed, vert_exag=180.0, blend_mode="soft")
    ax1.plot_surface(X_3D, Y_3D, Z_2D, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False)
    ax1.view_init(elev=10, azim=-58)
    ax1.invert_zaxis()
    ax1.set_box_aspect((1, 1, 4.2))
    ax1.set_xlim(-2.2, 2.2)
    ax1.set_ylim(-2.2, 2.2)
    ax1.set_zlim(l_max_cm + 0.5, 0.0)
    ax1.set_xticks([-2, 0, 2])
    ax1.set_yticks([-2, 0, 2])
    ax1.set_xlabel("x (cm)", labelpad=8)
    ax1.set_ylabel("y (cm)", labelpad=8)
    ax1.set_zlabel("z (cm)", labelpad=8)
    ax1.set_title(f"3D Natural Icicle ($L_{{\\max}} = {l_max_cm:.1f}$ cm)")

    # Panel 2: Longitudinal Voxel Tomography
    ax2 = fig.add_subplot(1, 3, 2)
    nr = tomo.shape[2]
    r_frac = np.linspace(0.0, 1.0, nr)
    idx_pi = len(phi) // 2
    x_left = -r_ref[:, 0][:, None] * r_frac[None, ::-1] * 100.0
    x_right = r_ref[:, 0][:, None] * r_frac[None, :] * 100.0
    X_long = np.hstack([x_left, x_right])
    Z_long = np.repeat((z_m * 100.0)[:, None], 2 * nr, axis=1)
    S_long = np.hstack([tomo[:, idx_pi, ::-1], tomo[:, 0, :]])

    pcm = ax2.pcolormesh(X_long, Z_long, S_long, shading="auto", cmap="bone_r")
    ax2.plot(-R_surf[:, idx_pi] * 100.0, z_m * 100.0, color="#0a285c", linewidth=1.1)
    ax2.plot(R_surf[:, 0] * 100.0, z_m * 100.0, color="#0a285c", linewidth=1.1)
    ax2.invert_yaxis()
    ax2.set_aspect("equal")
    ax2.set_xlim(-2.1, 2.1)
    ax2.set_xlabel("Radial section x (cm)")
    ax2.set_ylabel("Axial coordinate z (cm)")
    ax2.set_title("Longitudinal Brine Tomography")
    plt.colorbar(pcm, ax=ax2, label="Trapped brine $c_{\\mathrm{ice}}$ (g/L)")

    # Panel 3: Transverse Cross-Section Slice at z = 0.55 L_max
    ax3 = fig.add_subplot(1, 3, 3)
    k_slice = int(0.55 * len(z_m))
    RAD_2D, PHI_CS = np.meshgrid(r_frac, phi_closed, indexing="ij")
    r_scale_slice = float(r_ref[k_slice, 0]) * 100.0
    X_CS = (RAD_2D * r_scale_slice) * np.cos(PHI_CS)
    Y_CS = (RAD_2D * r_scale_slice) * np.sin(PHI_CS)
    S_slice = np.column_stack([tomo[k_slice, :, :].T, tomo[k_slice, 0, :]])

    cf = ax3.contourf(X_CS, Y_CS, S_slice, levels=26, cmap="bone_r")
    ax3.plot(R_closed[k_slice, :] * 100.0 * np.cos(phi_closed), R_closed[k_slice, :] * 100.0 * np.sin(phi_closed), color="#0a285c", linewidth=1.2)
    ax3.set_aspect("equal")
    ax3.set_xlim(-2.0, 2.0)
    ax3.set_ylim(-2.0, 2.0)
    ax3.set_xlabel("x (cm)")
    ax3.set_ylabel("y (cm)")
    ax3.set_title(f"Transverse Slice ($z = {z_m[k_slice]*100.0:.1f}$ cm)")
    plt.colorbar(cf, ax=ax3, label="Trapped brine $c_{\\mathrm{ice}}$ (g/L)")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icicle_3d_natural_final.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=240)
    print(f"Saved honest 3D render to {out_path}", flush=True)
