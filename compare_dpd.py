import numpy as np
import torch
import dpd_ai
from pa_thermal import FastGMP

np.random.seed(42)
M = dpd_ai.MOD_ORDER  # 64
SNR_DB = 22

def compute_nmse(ref, est):
    r, e = ref[100:-100], est[100:-100]
    return 10 * np.log10(np.sum(np.abs(r - e) ** 2) / np.sum(np.abs(r) ** 2))

# Mêmes signaux d'entraînement et de test que dpd_ai.py
x_train, _, _ = dpd_ai.generate_rf_signal(num_symbols=12000, rms_level=0.68, M=M)
y_train = dpd_ai.power_amplifier(x_train) / dpd_ai.LINEAR_GAIN

x_test, syms_test, delay = dpd_ai.generate_rf_signal(num_symbols=5000, rms_level=0.48, M=M)

# DPD Classique : DPD Classique : FastGMP à différents degrés (ordres 5, 7, 9)
print(f"Max |y_train| = {np.max(np.abs(y_train)):.3f} | Max |x_test| = {np.max(np.abs(x_test)):.3f}")

def run_gmp(label, reg=1e-6, **kwargs):
    gmp = FastGMP(**kwargs)
    phi_tr = gmp.build_basis(y_train)
    col_norms = np.linalg.norm(phi_tr, axis=0) + 1e-12
    phi_n = phi_tr / col_norms
    gram_n = phi_n.conj().T @ phi_n
    cond = np.linalg.cond(gram_n)
    w_n = np.linalg.solve(
        gram_n + reg * np.eye(phi_n.shape[1]),
        phi_n.conj().T @ x_train,
    )
    gmp.coeffs = w_n / col_norms
    u_test = gmp.forward(x_test)
    print(f"[{label:<22}] cond={cond:.1e} | max|w|={np.max(np.abs(gmp.coeffs)):.2f} | max|u_test|={np.max(np.abs(u_test)):.3f}")
    y_out = dpd_ai.power_amplifier(u_test) / dpd_ai.LINEAR_GAIN
    return (label, 2 * len(gmp.coeffs), y_out)

gmp_results = [
    run_gmp("GMP o5 reg=1e-6", reg=1e-6, k_a=3, l_a=3, k_b=2, l_b=2, m_b=1),
    run_gmp("GMP o7 reg=1e-3", reg=1e-3, k_a=4, l_a=3, k_b=3, l_b=2, m_b=1),
    run_gmp("GMP o9 reg=1e-6", reg=1e-6, k_a=5, l_a=3, k_b=4, l_b=2, m_b=1),
]

# DPD IA : RVTDNN (746 paramètres déjà entraînés)
model = dpd_ai.LightweightDPD(in_features=4 * dpd_ai.MEMORY_DEPTH)
model.load_state_dict(torch.load(f"dpd_{M}qam.pt", weights_only=True))
n_nn_params = sum(p.numel() for p in model.parameters())

# Éval sur même PA et le même x_test
y_no = dpd_ai.power_amplifier(x_test) / dpd_ai.LINEAR_GAIN
u_nn = dpd_ai.apply_dpd(model, x_test, dpd_ai.MEMORY_DEPTH)
print(f"[RVTDNN                ]                            | max|u_test|={np.max(np.abs(u_nn)):.3f}")
y_nn = dpd_ai.power_amplifier(u_nn) / dpd_ai.LINEAR_GAIN

p_ref = np.mean(np.abs(y_nn) ** 2)
print(f"=== Comparaison {M}-QAM (rms=0.48, SNR={SNR_DB} dB) ===")
print(f"{'Méthode':<18} | {'Params':>6} | {'NMSE (dB)':>9} | {'ACPR (dBc)':>10} | {'EVM (%)':>7} | {'BER@22dB (%)':>12}")
print("-" * 76)
for name, n_p, y_sig in [
    ("Sans DPD", 0, y_no),
    *gmp_results,
    ("RVTDNN (IA)", n_nn_params, y_nn),
]:
    nmse = compute_nmse(x_test, y_sig)
    acpr = dpd_ai.compute_acpr(y_sig)
    evm = dpd_ai.compute_evm(y_sig, syms_test, delay)
    ber = dpd_ai.compute_ber(dpd_ai.add_awgn(y_sig, SNR_DB, p_ref), syms_test, delay, M=M) * 100
    print(f"{name:<18} | {n_p:6d} | {nmse:9.2f} | {acpr:10.2f} | {evm:7.2f} | {ber:12.4f}")