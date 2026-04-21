"""
Soal 1 - K-Means Clustering pada Gambar (Segmentasi Warna)
IF2112 Computer Vision - W07 Unsupervised Learning

Cara pakai:
1. Install library:
       pip install numpy matplotlib opencv-python scikit-learn
2. Jalankan:
       python soal1_kmeans_gambar.py
3. Pilih foto lewat dialog yang muncul
4. Hasil segmentasi dengan K=2, 4, 6 akan tampil sekaligus

Atau isi path foto langsung di baris IMAGE_PATH di bawah.
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys
import os
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ── KONFIGURASI ───────────────────────────────────────────
IMAGE_PATH = ""        # Kosongkan = pilih via dialog
K_VALUES   = [2, 4, 6] # Jumlah cluster yang ingin dicoba
MAX_DIM    = 300        # Resize agar proses lebih cepat
# ─────────────────────────────────────────────────────────


def load_image(path=""):
    if path and os.path.exists(path):
        img = cv2.imread(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        path = filedialog.askopenfilename(
            title="Pilih foto",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        root.destroy()
        if not path:
            print("Tidak ada foto dipilih."); sys.exit()
        img = cv2.imread(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        path = input("Masukkan path foto: ").strip().strip('"')
        img  = cv2.imread(path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def kmeans_segmentasi(img, k):
    """Jalankan K-Means pada piksel gambar, kembalikan gambar hasil."""
    h, w, _ = img.shape
    piksel   = img.reshape(-1, 3).astype(np.float32)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(piksel)

    # Ganti tiap piksel dengan warna centroid clusternya
    warna_centroid = km.cluster_centers_.astype(np.uint8)
    hasil_piksel   = warna_centroid[km.labels_]
    hasil_img      = hasil_piksel.reshape(h, w, 3)

    return hasil_img, km.labels_, km.cluster_centers_, km.inertia_


# ── LOAD GAMBAR ───────────────────────────────────────────
print("=" * 50)
print("  K-Means Clustering - Segmentasi Warna Gambar")
print("=" * 50)

original = load_image(IMAGE_PATH)
h, w     = original.shape[:2]
print(f"Foto dimuat: {w}x{h} piksel")

# Resize
if max(h, w) > MAX_DIM:
    scale    = MAX_DIM / max(h, w)
    original = cv2.resize(original, (int(w*scale), int(h*scale)))
    h, w     = original.shape[:2]
    print(f"Diresize ke: {w}x{h} piksel")

# ── JALANKAN K-MEANS UNTUK TIAP K ────────────────────────
print("\nMenunggu proses K-Means...")
hasil  = {}
skor   = {}

for k in K_VALUES:
    print(f"  K={k} ...", end=" ")
    img_hasil, labels, centroids, inertia = kmeans_segmentasi(original, k)
    hasil[k] = img_hasil

    # Evaluasi (sample 5000 piksel agar cepat)
    piksel_sample = original.reshape(-1, 3).astype(np.float32)
    idx_sample    = np.random.choice(len(piksel_sample), min(5000, len(piksel_sample)), replace=False)
    X_s = piksel_sample[idx_sample]
    L_s = labels[idx_sample]

    sil = silhouette_score(X_s, L_s) if k > 1 else 0
    dbi = davies_bouldin_score(X_s, L_s) if k > 1 else 0
    skor[k] = {"silhouette": sil, "dbi": dbi, "inertia": inertia}
    print(f"Silhouette={sil:.3f}  DBI={dbi:.3f}  Inertia={inertia:.0f}")

# ── VISUALISASI ───────────────────────────────────────────
n_cols = 1 + len(K_VALUES)
fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
fig.suptitle("K-Means Clustering – Segmentasi Warna Gambar\nIF2112 Computer Vision W07",
             fontsize=13, fontweight="bold")

# Gambar asli
axes[0].imshow(original)
axes[0].set_title("Gambar Asli", fontsize=11)
axes[0].axis("off")

# Hasil tiap K
for i, k in enumerate(K_VALUES):
    axes[i+1].imshow(hasil[k])
    s  = skor[k]
    axes[i+1].set_title(
        f"K = {k} Cluster\n"
        f"Silhouette: {s['silhouette']:.3f}\n"
        f"DBI: {s['dbi']:.3f}",
        fontsize=10
    )
    axes[i+1].axis("off")

plt.tight_layout()
plt.savefig("hasil_kmeans_segmentasi.png", dpi=150, bbox_inches="tight")
print("\nHasil disimpan: hasil_kmeans_segmentasi.png")
plt.show()

# ── ELBOW METHOD ─────────────────────────────────────────
print("\nMembuat grafik Elbow Method...")
k_range  = range(2, 9)
inertias = []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(original.reshape(-1, 3).astype(np.float32))
    inertias.append(km.inertia_)

fig2, ax = plt.subplots(figsize=(7, 4))
ax.plot(list(k_range), inertias, "bo-", linewidth=2, markersize=8)
ax.set_xlabel("Jumlah Cluster (K)", fontsize=12)
ax.set_ylabel("Inertia (jumlah jarak ke centroid)", fontsize=12)
ax.set_title("Elbow Method – Menentukan K Optimal\nIF2112 Computer Vision W07", fontsize=12)
ax.grid(True, alpha=0.3)
for k, v in zip(k_range, inertias):
    ax.annotate(f"{v:.0f}", (k, v), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("hasil_elbow_method.png", dpi=150, bbox_inches="tight")
print("Grafik Elbow disimpan: hasil_elbow_method.png")
plt.show()

# ── RINGKASAN ─────────────────────────────────────────────
print("\n=== RINGKASAN EVALUASI ===")
print(f"{'K':>4}  {'Silhouette':>12}  {'DBI':>8}  {'Inertia':>12}")
print("-" * 42)
for k in K_VALUES:
    s = skor[k]
    print(f"{k:>4}  {s['silhouette']:>12.4f}  {s['dbi']:>8.4f}  {s['inertia']:>12.0f}")
best_k = max(K_VALUES, key=lambda k: skor[k]["silhouette"])
print(f"\nK terbaik berdasarkan Silhouette Score: K = {best_k}")