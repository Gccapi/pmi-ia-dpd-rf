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
