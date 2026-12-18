import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.signal import firwin, upfirdn, welch
import matplotlib.pyplot as plt

# Fixer les seed pour la reproduct
np.random.seed(42)
torch.manual_seed(42)

# Paramètre global : basculer entre 16 et 64 en fonction du test qu'on veut
MOD_ORDER = 64

# ==========================================
# GÉNÉRATION DU SIGNAL RF (16-QAM suréchantillonné)
# ==========================================
def generate_rf_signal(num_symbols=6000, sps=4, num_taps=33, rms_level=0.48, M=16):
    # Symboles M-QAM carrés normalisés
    L = int(np.sqrt(M))                          # 4 pour 16-QAM, 8 pour 64-QAM
    alphabet = np.arange(-(L - 1), L, 2)         # [-3,-1,1,3] ou [-7..7]
    norm = np.sqrt(2 * (L**2 - 1) / 3)           # sqrt(10) ou sqrt(42)
    re = np.random.choice(alphabet, num_symbols)
    im = np.random.choice(alphabet, num_symbols)
    symbols = (re + 1j * im) / norm
    
    # Filtre de mise en forme (bande limitée)
    rrc_filter = firwin(num_taps, cutoff=1.0 / sps, window=('kaiser', 5.0))
    rrc_filter = rrc_filter / np.sum(rrc_filter) * sps
    
    # Suréchantillonnage et filtrage
    signal = upfirdn(rrc_filter, symbols, up=sps)
    
    # Normalisation de la puissance d'entrée (proche zone de compression)
    signal = signal / np.sqrt(np.mean(np.abs(signal)**2)) * rms_level
    delay = (num_taps - 1) // 2
    return signal, symbols, delay

# ==========================================
# MODELE D'AMPLIFICATEUR NON-LINEAIRE AVEC MEMOIRE
# ==========================================
def power_amplifier(x):
    """Modèle polynomial avec mémoire (ordres 1, 3, 5 + 2 taps de mémoire)"""
    x_m1 = np.pad(x, (1, 0))[:-1]
    x_m2 = np.pad(x, (2, 0))[:-2]
    
    # Gain linéaire G = 1.0 + 0.05j, compression ordre 3 et 5 + déphasage AM/PM
    y = (1.0 + 0.05j) * x + (0.08 - 0.03j) * x_m1 - (0.02 + 0.01j) * x_m2 \
        + (-0.28 + 0.14j) * x * (np.abs(x)**2) \
        + (-0.06 + 0.03j) * x_m1 * (np.abs(x_m1)**2) \
        + (0.05 - 0.04j) * x * (np.abs(x)**4)
    return y

LINEAR_GAIN = 1.0 + 0.05j

# ==========================================
# EXTRACTION DE FEATURES & BLOC IA (RVTDNN)
# ==========================================
def extract_features(sig, memory_depth=3):
    """Crée les entrées [I, Q, |x|, |x|^2] sur une fenêtre temporelle"""
    features = []
    for m in range(memory_depth):
        s_m = np.pad(sig, (m, 0))[:-m] if m > 0 else sig
        env = np.abs(s_m)
        features.extend([s_m.real, s_m.imag, env, env**2])
    return np.stack(features, axis=1).astype(np.float32)

class LightweightDPD(nn.Module):
    def __init__(self, in_features=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.Tanh(),
            nn.Linear(24, 16),
            nn.Tanh(),
            nn.Linear(16, 2)
        )
        # Initialisation proche de 0 mais nulle pour laisser passer le gradient dès le début 
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)
        
    def forward(self, x):
        return x[:, :2] + self.net(x)

def apply_dpd(model, sig, memory_depth=3):
    model.eval()
    feats = torch.tensor(extract_features(sig, memory_depth))
    with torch.no_grad():
        out = model(feats).numpy()
    return out[:, 0] + 1j * out[:, 1]

# ==========================================
# TRAINING (Indirect Learning Architecture)
# ==========================================
MEMORY_DEPTH = 3

if __name__ == "__main__":

    x_train, _, _ = generate_rf_signal(num_symbols=12000, rms_level = 0.68, M=MOD_ORDER)
    y_train = power_amplifier(x_train) / LINEAR_GAIN  # Sortie PA normalisée

    # En ILA : Entrée du NN = sortie PA normalisée  /\  Cible = entrée PA
    X_tensor = torch.tensor(extract_features(y_train, MEMORY_DEPTH))
    Y_tensor = torch.tensor(np.stack([x_train.real, x_train.imag], axis=1).astype(np.float32))

    loader = DataLoader(TensorDataset(X_tensor, Y_tensor), batch_size=512, shuffle=True)
    model = LightweightDPD(in_features=4 * MEMORY_DEPTH)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150)
    criterion = nn.MSELoss()

    total_params = sum(p.numel() for p in model.parameters())

    print(f"=== Configuration : {MOD_ORDER}-QAM ===")
    print(f"Nombre total de paramètres du modèle DPD : {total_params}")


    for epoch in range(150):
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    torch.save(model.state_dict(), f"dpd_{MOD_ORDER}qam.pt")
    print(f"Modèle sauvegardé : dpd_{MOD_ORDER}qam.pt")

# ==========================================
#  METRIQUES RF (ACPR, EVM, BER)
# ==========================================
def compute_acpr(sig, sps=4, main_bw=0.5, adj_start=0.75, adj_end=1.65):
    """ACPR en dBc (pire cas entre canal adjacent gauche et droit)."""
    f, psd = welch(sig, fs=sps, nperseg=min(1024, len(sig)), return_onesided=False)
    f = np.fft.fftshift(f)
    psd = np.fft.fftshift(psd)

    main_mask = np.abs(f) <= main_bw
    adj_low = (f >= -adj_end) & (f <= -adj_start)
    adj_high = (f >= adj_start) & (f <= adj_end)

    p_main = np.mean(psd[main_mask])
    p_adj = max(np.mean(psd[adj_low]), np.mean(psd[adj_high]))
    return 10 * np.log10(p_adj / p_main)


def _align_symbols(rx_sig, syms_ref, delay, sps=4):
    """Extrait les symboles et corrige gain/phase global (égaliseur 1-tap)."""
    rx_sym = rx_sig[delay : delay + len(syms_ref) * sps : sps]
    n = min(len(rx_sym), len(syms_ref))
    rx_sym, ref = rx_sym[:n], syms_ref[:n]
    alpha = np.vdot(ref, rx_sym) / np.vdot(ref, ref)
    return rx_sym / alpha, ref


def compute_evm(rx_sig, syms_ref, delay, sps=4):
    """EVM RMS en %."""
    rx_aligned, ref = _align_symbols(rx_sig, syms_ref, delay, sps)
    return 100.0 * np.sqrt(np.mean(np.abs(rx_aligned - ref) ** 2) / np.mean(np.abs(ref) ** 2))


def compute_ber(rx_sig, syms_ref, delay, sps=4, M=16):
    """BER (codage de Gray) pour constellation carrée M-QAM normalisée (16, 64, ...)."""
    rx_aligned, ref = _align_symbols(rx_sig, syms_ref, delay, sps)
    L = int(np.sqrt(M))                  # 4 pour 16-QAM, 8 pour 64-QAM
    bits_per_axis = int(np.log2(L))      # 2 pour 16-QAM, 3 pour 64-QAM
    norm = np.sqrt(2 * (L**2 - 1) / 3)   # sqrt(10) pour 16-QAM, sqrt(42) pour 64-QAM

    def to_gray(vals):
        idx = np.clip(np.round((vals * norm + (L - 1)) / 2.0), 0, L - 1).astype(int)
        return idx ^ (idx >> 1)

    xor_re = to_gray(rx_aligned.real) ^ to_gray(ref.real)
    xor_im = to_gray(rx_aligned.imag) ^ to_gray(ref.imag)

    bit_errors = sum(
        int(((xor_re >> b) & 1).sum() + ((xor_im >> b) & 1).sum())
        for b in range(bits_per_axis)
    )
    return bit_errors / (2 * bits_per_axis * len(ref))

def add_awgn(sig, snr_db, ref_power):
    """Ajoute un bruit gaussien complexe calibré sur une puissance de référence commune."""
    if snr_db is None:
        return sig.copy()
    rng = np.random.default_rng(42)
    noise_var = ref_power / (10 ** (snr_db / 10.0))
    noise = np.sqrt(noise_var / 2.0) * (
        rng.standard_normal(len(sig)) + 1j * rng.standard_normal(len(sig))
    )
    return sig + noise

# ==========================================
# TEST ET MÉTRIQUES RF (NMSE, PSD, Constellation)
# ==========================================
if __name__ == "__main__":

    x_test, syms_test, delay = generate_rf_signal(num_symbols=5000, rms_level = 0.48, M=MOD_ORDER)

    # Cas 1 : Sans DPD
    y_no_dpd = power_amplifier(x_test) / LINEAR_GAIN

    # Cas 2 : Avec IA-DPD en amont du PA
    x_predistorted = apply_dpd(model, x_test, MEMORY_DEPTH)
    y_with_dpd = power_amplifier(x_predistorted) / LINEAR_GAIN

    def compute_nmse(ref, est):
        # On ignore les bords liés au filtre
        r, e = ref[100:-100], est[100:-100]
        return 10 * np.log10(np.sum(np.abs(r - e)**2) / np.sum(np.abs(r)**2))

    print(f"NMSE sans DPD : {compute_nmse(x_test, y_no_dpd):.2f} dB")
    print(f"NMSE avec IA-DPD : {compute_nmse(x_test, y_with_dpd):.2f} dB")

    d = delay  # utiliser delay - 2 si y_no_dpd et y_dpd sont raccourcis de 2 échantillons

    print(f"ACPR idéal (x_test) : {compute_acpr(x_test):.2f} dBc")
    print(f"ACPR sans DPD : {compute_acpr(y_no_dpd):.2f} dBc | avec IA-DPD : {compute_acpr(y_with_dpd):.2f} dBc")
    print(f"EVM  sans DPD : {compute_evm(y_no_dpd, syms_test, d):.2f} %   | avec IA-DPD : {compute_evm(y_with_dpd, syms_test, d):.2f} %")
    print(f"BER  sans DPD : {compute_ber(y_no_dpd, syms_test, d, M=MOD_ORDER)*100:.4f} % | avec IA-DPD : {compute_ber(y_with_dpd, syms_test, d, M=MOD_ORDER)*100:.4f} %")

    p_ref = np.mean(np.abs(y_with_dpd) ** 2)
    print(f"\n--- Robustesse au bruit canal ({MOD_ORDER}-QAM) ---")
    print(f"{'SNR (dB)':>10} | {'EVM sans/avec (%)':>20} | {'BER sans (%)':>13} | {'BER avec (%)':>13}")
    for snr in [None, 28, 25, 22, 19]:
        y_no_n = add_awgn(y_no_dpd, snr, p_ref)
        y_ok_n = add_awgn(y_with_dpd, snr, p_ref)
        evm_no = compute_evm(y_no_n, syms_test, d)
        evm_ok = compute_evm(y_ok_n, syms_test, d)
        ber_no = compute_ber(y_no_n, syms_test, d, M=MOD_ORDER) * 100
        ber_ok = compute_ber(y_ok_n, syms_test, d, M=MOD_ORDER) * 100
        label = "Inf (0)" if snr is None else f"{snr:d}"
        print(f"{label:>10} | {evm_no:7.2f} / {evm_ok:<10.2f} | {ber_no:13.4f} | {ber_ok:13.4f}")

    # --- Visualisation ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Densité Spectrale de Puissance (PSD)
    for sig, label, col in [(x_test, 'Signal Idéal', 'black'),
                            (y_no_dpd, 'PA sans DPD', 'red'),
                            (y_with_dpd, 'PA avec IA-DPD', 'green')]:
        f, Pxx = welch(sig, fs=4.0, nperseg=1024, return_onesided=False)
        axes[0].plot(np.fft.fftshift(f), 10 * np.log10(np.fft.fftshift(Pxx)), label=label, color=col, alpha=0.85)
    axes[0].set_title("Densité Spectrale de Puissance (PSD)")
    axes[0].set_xlabel("Fréquence normalisée")
    axes[0].set_ylabel("Puissance (dB/Hz)")
    axes[0].set_ylim([-90, 5])
    axes[0].grid(True)
    axes[0].legend()

    # Courbe AM/AM (Linéarité)
    axes[1].scatter(np.abs(x_test[::10]), np.abs(y_no_dpd[::10]), s=2, color='red', alpha=0.4, label='Sans DPD (Saturation)')
    axes[1].scatter(np.abs(x_test[::10]), np.abs(y_with_dpd[::10]), s=2, color='green', alpha=0.4, label='Avec IA-DPD (Linéarisé)')
    axes[1].plot([0, 1.3], [0, 1.3], 'k--', label='Idéal')
    axes[1].set_title("Caractéristique AM/AM")
    axes[1].set_xlabel("Amplitude d'entrée |x|")
    axes[1].set_ylabel("Amplitude de sortie |y|/G")
    axes[1].grid(True)
    axes[1].legend()

    # Constellation M-QAM (alignée + vraies cibles théoriques)
    rx_no_al, _ = _align_symbols(y_no_dpd, syms_test, d)
    rx_ok_al, _ = _align_symbols(y_with_dpd, syms_test, d)

    L = int(np.sqrt(MOD_ORDER))
    ax_levels = np.arange(-(L - 1), L, 2) / np.sqrt(2 * (L**2 - 1) / 3)
    grid_i, grid_q = np.meshgrid(ax_levels, ax_levels)

    axes[2].scatter(rx_no_al.real[:1500], rx_no_al.imag[:1500], s=6, color='red', alpha=0.35, label='Sans DPD')
    axes[2].scatter(rx_ok_al.real[:1500], rx_ok_al.imag[:1500], s=6, color='green', alpha=0.45, label='Avec IA-DPD')
    axes[2].scatter(grid_i, grid_q, marker='+', s=55, color='black', linewidths=1.1, label=f'Cibles {MOD_ORDER}-QAM')
    axes[2].set_title(f"Constellation {MOD_ORDER}-QAM en sortie")
    axes[2].set_xlabel("En phase (I)")
    axes[2].set_ylabel("Quadrature (Q)")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()
    plt.show()  