"""
Axe V2.1 : Prédistorsion Numérique (DPD) Hybride Double Boucle face à la Dérive Thermique.
Auteur : Branche V2.1
"""

import numpy as np
from dataclasses import dataclass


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
        """Applique le modèle du PA à une température figée (pour calibration)."""
        x_mem = np.convolve(x, self.h_mem, mode="same")
        delta_t = temp - self.p.t_ambient

        g_lin = 1.0 + self.p.alpha_gain * delta_t
        k_sat = 0.35 + self.p.alpha_am_am * delta_t
        k_phi = 0.25 + self.p.alpha_am_pm * delta_t

        env2 = np.abs(x_mem) ** 2
        am_am = g_lin - k_sat * env2
        am_pm = np.exp(1j * k_phi * env2 * (1.0 + 0.05 * delta_t))
        return x_mem * am_am * am_pm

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
