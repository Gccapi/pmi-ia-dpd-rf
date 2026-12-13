"""
Axe V2.1 : Prédistorsion Numérique (DPD) Hybride Double Boucle face à la Dérive Thermique.
Auteur : Branche V2.1
"""

import numpy as np
from dataclasses import dataclass
from scipy.signal import welch


# ==============================================================================
# ÉTAPE 1 : Modèle de PA non linéaire à effet mémoire et dynamique thermique
# ==============================================================================
@dataclass
class ThermalPAParams:
    t_ambient: float = 25.0       # Température ambiante (°C)
    r_th: float = 80.0            # Résistance thermique (°C/W)
    c_th: float = 0.005           # Capacité thermique (J/°C) -> tau = 0.4 s
    alpha_gain: float = -0.003    # Dérive thermique du gain linéaire (/°C)
    alpha_am_am: float = 0.012    # Dérive thermique de la compression AM/AM (/°C)
    alpha_am_pm: float = 0.008    # Dérive thermique de la distorsion AM/PM (rad/°C)


class ThermalMemoryPA:
    """Simule un PA de Wiener dont les coefficients dérivent avec la température interne T(n)."""

    def __init__(self, fs: float, params: ThermalPAParams = ThermalPAParams()):
        self.fs = fs
        self.dt = 1.0 / fs
        self.p = params
        self.temp = params.t_ambient
        self.h_mem = np.array([1.0, 0.15 - 0.05j, -0.05 + 0.02j])

    def reset_thermal_state(self, temp: float | None = None):
        self.temp = temp if temp is not None else self.p.t_ambient

    def forward_static_temp(self, x: np.ndarray, temp: float) -> np.ndarray:
        """Modèle réaliste de PA (saturation douce de type Rapp + AM/PM) dérivant avec T."""
        x_mem = np.convolve(x, self.h_mem, mode="same")
        delta_t = temp - self.p.t_ambient

        # Paramètres dérivant avec la température
        g_lin = 1.0 + self.p.alpha_gain * delta_t                 # Baisse du gain linéaire à chaud
        a_sat = max(0.45, 1.15 - self.p.alpha_am_am * delta_t)                  # Baisse du point de compression à chaud
        p_smooth = 2.0                                            # Facteur de lissage (modèle de Rapp)
        phi_max = 0.35 + self.p.alpha_am_pm * delta_t             # Augmentation de la distorsion de phase

        env = np.abs(x_mem)
        # Loi AM/AM de Rapp : toujours croissante et bornée (pas d'inversion sur les crêtes)
        gain_am = g_lin / ((1.0 + (g_lin * env / a_sat) ** (2 * p_smooth)) ** (1.0 / (2 * p_smooth)))
        # Loi AM/PM douce
        phase_pm = phi_max * (env ** 2) / (1.0 + (env / a_sat) ** 2)

        return x_mem * (gain_am / (g_lin + 1e-12)) * g_lin * np.exp(1j * phase_pm)
    def step_block(self, x_block: np.ndarray) -> tuple[np.ndarray, float]:
        """Traite un bloc d'échantillons et met à jour la température interne (boucle lente)."""
        y_block = self.forward_static_temp(x_block, self.temp)

        p_diss = float(np.mean(np.abs(x_block) ** 2))
        block_duration = len(x_block) * self.dt
        tau = self.p.r_th * self.p.c_th
        t_eq = self.p.t_ambient + self.p.r_th * p_diss
        self.temp += (t_eq - self.temp) * (1.0 - np.exp(-block_duration / tau))

        return y_block, self.temp



# ==============================================================================
# ÉTAPE 2 : Références sans IA (GMP rapide + Observateur thermique RC)
# ==============================================================================
class FastGMP:
    """Boucle rapide : Polynôme GMP exécuté à chaque échantillon."""

    def __init__(self, k_a: int = 3, l_a: int = 3, k_b: int = 2, l_b: int = 2, m_b: int = 1):
        self.k_a, self.l_a = k_a, l_a
        self.k_b, self.l_b, self.m_b = k_b, l_b, m_b
        self.coeffs: np.ndarray | None = None

    def build_basis(self, x: np.ndarray) -> np.ndarray:
        env = np.abs(x)
        cols = []
        for k in range(self.k_a):
            for l in range(self.l_a):
                x_d = np.roll(x, l)
                e_d = np.roll(env, l)
                if l > 0:
                    x_d[:l] = 0.0
                    e_d[:l] = 0.0
                cols.append(x_d * (e_d ** (2 * k)))
        for k in range(1, self.k_b + 1):
            for l in range(self.l_b):
                for m in range(1, self.m_b + 1):
                    x_d = np.roll(x, l)
                    e_d = np.roll(env, l + m)
                    if l > 0:
                        x_d[:l] = 0.0
                    e_d[: l + m] = 0.0
                    cols.append(x_d * (e_d ** (2 * k)))
        return np.column_stack(cols)

    def fit_ila(self, u_in: np.ndarray, y_out: np.ndarray, reg: float = 1e-6):
        gain = np.vdot(u_in, y_out) / (np.vdot(u_in, u_in) + 1e-12)
        phi = self.build_basis(y_out / gain)
        gram = phi.conj().T @ phi + reg * np.eye(phi.shape[1])
        self.coeffs = np.linalg.solve(gram, phi.conj().T @ u_in)

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.coeffs is None:
            return x.copy()
        return self.build_basis(x) @ self.coeffs


class ThermalObserverRC:
    """Capteur virtuel analytique sans IA (filtre RC 1er ordre sur la puissance)."""

    def __init__(self, r_th_est: float, c_th_est: float, t_ambient: float = 25.0):
        self.r_th = r_th_est
        self.tau = r_th_est * c_th_est
        self.t_est = t_ambient
        self.t_ambient = t_ambient

    def update(self, p_tx_block: float, block_duration: float) -> float:
        t_eq = self.t_ambient + self.r_th * p_tx_block
        self.t_est += (t_eq - self.t_est) * (1.0 - np.exp(-block_duration / self.tau))
        return self.t_est

import torch
import torch.nn as nn

# ==============================================================================
# ÉTAPE 3 : Capteur thermique virtuel par réseau récurrent lent (GRU léger)
# ==============================================================================
class SlowThermalGRU(nn.Module):
    """
    Boucle lente : Estime l'état thermique (ou la correction de coefficients)
    à partir de l'historique de puissance moyenne et du facteur de crête (PAPR).
    Coût amorti par échantillon quasi nul (exécuté 1 fois par bloc).
    """

    def __init__(self, input_dim: int = 2, hidden_dim: int = 12, output_dim: int = 1):
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x_seq: torch.Tensor, h_prev: torch.Tensor | None = None):
        out, h_next = self.gru(x_seq, h_prev)
        pred = self.head(out)
        return pred, h_next
    
    
# ==============================================================================
# ÉTAPE 4 : Métriques RF, génération de signal et banc de test complet
# ==============================================================================
def generate_ofdm_block(num_symbols: int = 120, oversampling: int = 4, target_rms: float = 0.3, seed: int = 42):
    rng = np.random.default_rng(seed)
    fft_size, active_sc, cp_len = 64, 48, 16
    levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
    tx_sym = (
        rng.choice(levels, (num_symbols, active_sc)) + 1j * rng.choice(levels, (num_symbols, active_sc))
    ) / np.sqrt(42.0)

    grid = np.zeros((num_symbols, fft_size), dtype=np.complex128)
    grid[:, 1:25] = tx_sym[:, 24:]
    grid[:, -24:] = tx_sym[:, :24]
    x_base = np.concatenate(
        [np.fft.ifft(grid, axis=1)[:, -cp_len:], np.fft.ifft(grid, axis=1)], axis=1
    ).flatten()

    n_os = len(x_base) * oversampling
    spec_os = np.zeros(n_os, dtype=np.complex128)
    start = (n_os - len(x_base)) // 2
    spec_os[start : start + len(x_base)] = np.fft.fftshift(np.fft.fft(x_base))
    x_os = np.fft.ifft(np.fft.ifftshift(spec_os)) * oversampling
    x_os *= target_rms / (np.sqrt(np.mean(np.abs(x_os) ** 2)) + 1e-12)
    return x_os, tx_sym


def compute_acpr_db(y: np.ndarray, fs: float, bw: float = 11.5e6, offset: float = 16.0e6) -> float:
    """Mesure l'ACPR en dehors de la bande OFDM utile (11,52 MHz utile, canal adjacent à 16 MHz)."""
    freqs, psd = welch(y, fs=fs, nperseg=min(2048, len(y)), return_onesided=False)
    freqs, psd = np.fft.fftshift(freqs), np.fft.fftshift(psd)
    p_main = np.trapezoid(psd[np.abs(freqs) <= bw / 2], freqs[np.abs(freqs) <= bw / 2]) + 1e-15
    p_adj = 0.5 * (
        np.trapezoid(psd[np.abs(freqs + offset) <= bw / 2], freqs[np.abs(freqs + offset) <= bw / 2])
        + np.trapezoid(psd[np.abs(freqs - offset) <= bw / 2], freqs[np.abs(freqs - offset) <= bw / 2])
    ) + 1e-15
    return float(10.0 * np.log10(p_adj / p_main))


def train_slow_gru(pa_params: ThermalPAParams, fs: float, block_dur: float, epochs: int = 120) -> SlowThermalGRU:
    """Entraîne le petit GRU sur des profils de trafic aléatoires pour estimer la température interne."""
    rng = np.random.default_rng(0)
    seq_len, batch_size = 80, 32
    x_data = np.zeros((batch_size, seq_len, 2), dtype=np.float32)
    y_data = np.zeros((batch_size, seq_len, 1), dtype=np.float32)

    tau = pa_params.r_th * pa_params.c_th
    for i in range(batch_size):
        temp = pa_params.t_ambient
        rms_seq = rng.uniform(0.1, 0.45, size=seq_len)
        for t in range(seq_len):
            p_tx = float(rms_seq[t] ** 2)
            papr = float(rng.uniform(7.5, 10.5))
            x_data[i, t] = [p_tx * 10.0, papr / 10.0]
            t_eq = pa_params.t_ambient + pa_params.r_th * p_tx
            temp += (t_eq - temp) * (1.0 - np.exp(-block_dur / tau))
            y_data[i, t, 0] = (temp - pa_params.t_ambient) / 50.0

    model = SlowThermalGRU(input_dim=2, hidden_dim=12, output_dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.MSELoss()

    x_t, y_t = torch.tensor(x_data), torch.tensor(y_data)
    for _ in range(epochs):
        opt.zero_grad()
        pred, _ = model(x_t)
        loss = loss_fn(pred, y_t)
        loss.backward()
        opt.step()

    model.eval()
    return model


def run_experiment():
    fs = 61.44e6
    params = ThermalPAParams(
    r_th=150.0,          # Fait monter T vers 65-75°C lors des rafales
    alpha_gain=-0.008,
    alpha_am_am=0.015,   # Fait chuter a_sat de 1.15 à ~0.55 à chaud
    alpha_am_pm=0.025,
)
    pa_ref = ThermalMemoryPA(fs=fs, params=params)

    # 1. Calibration affine w(T) sur signal pleine dynamique (RMS 0.42)
    x_cal, _ = generate_ofdm_block(num_symbols=150, target_rms=0.42, seed=1)
    dpd_25, dpd_65 = FastGMP(), FastGMP()
    dpd_25.fit_ila(x_cal, pa_ref.forward_static_temp(x_cal, 25.0))
    dpd_65.fit_ila(x_cal, pa_ref.forward_static_temp(x_cal, 65.0))
    w_0 = dpd_25.coeffs
    slope = (dpd_65.coeffs - w_0) / 40.0

    # 2. Entraînement du GRU lent
    sample_blk, _ = generate_ofdm_block(num_symbols=120)
    block_dur = len(sample_blk) / fs
    gru_model = train_slow_gru(params, fs, block_dur)

    # 3. Scénario de test (100 blocs avec rafales de trafic)
    num_blocks = 100
    rms_profile = np.ones(num_blocks) * 0.25
    rms_profile[15:50] = 0.42   # Forte rafale (chauffe)
    rms_profile[50:70] = 0.20   # Refroidissement
    rms_profile[70:95] = 0.40   # Deuxième rafale

    strategies = [
        "Sans DPD (PA seul)",
        "GMP Figé (25°C)",
        "GMP Oracle (ILA)",
        "GMP + Filtre RC",
        "GMP + GRU Lent (IA)",
    ]
    pas = {s: ThermalMemoryPA(fs=fs, params=params) for s in strategies}
    dpds = {s: FastGMP() for s in strategies}
    for s in strategies:
        dpds[s].coeffs = w_0.copy()

    rc_obs = ThermalObserverRC(params.r_th, params.c_th, params.t_ambient)
    h_gru = None
    acpr_results = {s: [] for s in strategies}

    for b in range(num_blocks):
        x_blk, _ = generate_ofdm_block(num_symbols=120, target_rms=rms_profile[b], seed=100 + b)
        p_tx = float(np.mean(np.abs(x_blk) ** 2))
        papr = float(10.0 * np.log10(np.max(np.abs(x_blk) ** 2) / (p_tx + 1e-12)))

        for s in strategies:
            if s == "Sans DPD (PA seul)":
                u_dpd = x_blk
            else:
                if s == "GMP Figé (25°C)":
                    dpds[s].coeffs = w_0.copy()
                elif s == "GMP Oracle (ILA)":
                    dpds[s].fit_ila(x_cal, pas[s].forward_static_temp(x_cal, pas[s].temp))
                elif s == "GMP + Filtre RC":
                    t_rc = rc_obs.update(p_tx, block_dur)
                    dpds[s].coeffs = w_0 + slope * (t_rc - params.t_ambient)
                elif s == "GMP + GRU Lent (IA)":
                    with torch.no_grad():
                        inp = torch.tensor([[[p_tx * 10.0, papr / 10.0]]], dtype=torch.float32)
                        t_norm, h_gru = gru_model(inp, h_gru)
                        t_gru = params.t_ambient + float(t_norm.item()) * 50.0
                    dpds[s].coeffs = w_0 + slope * (t_gru - params.t_ambient)

                u_dpd = dpds[s].forward(x_blk)

            y_out, _ = pas[s].step_block(u_dpd)
            acpr_results[s].append(compute_acpr_db(y_out, fs=fs))

    print("\n=== BILAN ACPR MOYEN (dBc) SUR SCÉNARIO THERMIQUE ===")
    for s in strategies:
        print(f"{s:<22} : {np.mean(acpr_results[s]):6.2f} dBc")


if __name__ == "__main__":
    run_experiment()    
    
