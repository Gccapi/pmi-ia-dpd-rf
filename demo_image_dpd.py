import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import firwin, upfirdn
import dpd_ai

# --- Paramètres de la démo ---
IMAGE_PATH = "image_test.jpg"   
IMG_SIZE = 128               # 128x128 (plus rapide et pixels visibles pour comparer les pixels corrompus)
COLOR = True                 # True = RGB, False = niveaux de gris
SNR_DB = 22                  # 22 dB = bon contraste visuel (25 dB = plus discret)
RMS_LEVEL = 0.48             # 0.48 = Même régime que le test 64-QAM, testé à 0.6 un peu plus pres de la saturation l'ampli 
            # -> consomme et chauffe moins mais forte compression du PA oblige le réseau à extrapoler -> 10% pixels altérés
SPS = 4
NUM_TAPS = 33
M = dpd_ai.MOD_ORDER

# --- Chargement et binarisation de l'image ---
img = Image.open(IMAGE_PATH).convert("RGBA")
bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
img = Image.alpha_composite(bg, img).convert("RGB" if COLOR else "L")
img = img.resize((IMG_SIZE, IMG_SIZE))
img_arr = np.array(img, dtype=np.uint8)

bits_orig = np.unpackbits(img_arr)
scrambler = np.random.default_rng(123).integers(0, 2, size=len(bits_orig), dtype=np.uint8)
bits_tx = bits_orig ^ scrambler

# --- Modulation / Démodulation M-QAM (Gray, cohérent avec dpd_ai.py) ---
L = int(np.sqrt(M))
bits_per_axis = int(np.log2(L))
bits_per_sym = 2 * bits_per_axis
norm = np.sqrt(2 * (L**2 - 1) / 3)
weights = 1 << np.arange(bits_per_axis - 1, -1, -1)

def gray_to_bin(g):
    b = g.copy()
    shift = 1
    while shift < bits_per_axis:
        b ^= (b >> shift)
        shift <<= 1
    return b

def bits_to_qam(bits):
    pad = (-len(bits)) % bits_per_sym
    b_mat = np.pad(bits, (0, pad)).reshape(-1, 2, bits_per_axis)
    idx_re = gray_to_bin(b_mat[:, 0, :] @ weights)
    idx_im = gray_to_bin(b_mat[:, 1, :] @ weights)
    return ((2 * idx_re - (L - 1)) + 1j * (2 * idx_im - (L - 1))) / norm

def qam_to_bits(rx_sig, syms_ref, delay, n_bits):
    # Égalisation scalaire 1-tap (équivalent pilotes connus en réception)
    rx_al, _ = dpd_ai._align_symbols(rx_sig, syms_ref, delay, sps=SPS)
    idx_re = np.clip(np.round((rx_al.real * norm + (L - 1)) / 2.0), 0, L - 1).astype(int)
    idx_im = np.clip(np.round((rx_al.imag * norm + (L - 1)) / 2.0), 0, L - 1).astype(int)
    g_re = idx_re ^ (idx_re >> 1)
    g_im = idx_im ^ (idx_im >> 1)
    b_re = ((g_re[:, None] >> np.arange(bits_per_axis - 1, -1, -1)) & 1).astype(np.uint8)
    b_im = ((g_im[:, None] >> np.arange(bits_per_axis - 1, -1, -1)) & 1).astype(np.uint8)
    return np.stack([b_re, b_im], axis=1).reshape(-1)[:n_bits]

# --- Chaîne RF : Filtrage -> PA -> Bruit AWGN ---
syms_tx = bits_to_qam(bits_tx)
rrc = firwin(NUM_TAPS, cutoff=1.0 / SPS, window=('kaiser', 5.0))
rrc = rrc / np.sum(rrc) * SPS
x_rf = upfirdn(rrc, syms_tx, up=SPS)
x_rf = x_rf / np.sqrt(np.mean(np.abs(x_rf) ** 2)) * RMS_LEVEL
delay = (NUM_TAPS - 1) // 2

model = dpd_ai.LightweightDPD(in_features=4 * dpd_ai.MEMORY_DEPTH)
model.load_state_dict(torch.load(f"dpd_{M}qam.pt", weights_only=True))

y_no = dpd_ai.power_amplifier(x_rf) / dpd_ai.LINEAR_GAIN
x_pre = dpd_ai.apply_dpd(model, x_rf, dpd_ai.MEMORY_DEPTH)
y_dpd = dpd_ai.power_amplifier(x_pre) / dpd_ai.LINEAR_GAIN

p_ref = np.mean(np.abs(y_dpd) ** 2)
y_no_rx = dpd_ai.add_awgn(y_no, SNR_DB, p_ref)
y_dpd_rx = dpd_ai.add_awgn(y_dpd, SNR_DB, p_ref)

# --- Reconstruction & métriques ---
def decode_image(rx_sig):
    bits_rx = qam_to_bits(rx_sig, syms_tx, delay, len(bits_orig)) ^ scrambler
    img_rx = np.packbits(bits_rx).reshape(img_arr.shape)
    ber = np.mean(bits_rx != bits_orig) * 100
    px_err = (np.mean(np.any(img_rx != img_arr, axis=-1)) if COLOR else np.mean(img_rx != img_arr)) * 100
    mse = np.mean((img_arr.astype(np.float64) - img_rx.astype(np.float64)) ** 2)
    psnr = float('inf') if mse == 0 else 20 * np.log10(255.0 / np.sqrt(mse))
    return img_rx, ber, px_err, psnr

img_no, ber_no, px_no, psnr_no = decode_image(y_no_rx)
img_dpd, ber_dpd, px_dpd, psnr_dpd = decode_image(y_dpd_rx)

print(f"=== Démo image {IMG_SIZE}x{IMG_SIZE} | {M}-QAM | SNR = {SNR_DB} dB ===")
print(f"Sans DPD   : BER = {ber_no:.4f} % | Pixels altérés = {px_no:.2f} % | PSNR = {psnr_no:.2f} dB")
print(f"Avec IA-DPD: BER = {ber_dpd:.4f} % | Pixels altérés = {px_dpd:.2f} % | PSNR = {psnr_dpd:.2f} dB")

# --- Affichage comparatif ---
cmap = None if COLOR else "gray"
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
titles = [
    f"Originale ({IMG_SIZE}×{IMG_SIZE})",
    f"Sans DPD (SNR {SNR_DB} dB)\nBER : {ber_no:.3f} % | PSNR : {psnr_no:.1f} dB",
    f"Avec IA-DPD (SNR {SNR_DB} dB)\nBER : {ber_dpd:.3f} % | PSNR : {psnr_dpd:.1f} dB",
]
for ax, im, title in zip(axes, [img_arr, img_no, img_dpd], titles):
    ax.imshow(im, cmap=cmap, vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()