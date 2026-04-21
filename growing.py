"""
Region Growing - Untuk Foto Asli
IF2112 Computer Vision - W06 Feature Detection and Matching

Cara pakai:
1. Install library:
       pip install numpy matplotlib opencv-python
2. Jalankan:
       python region_growing_foto.py
3. Akan muncul jendela foto -> klik piksel mana saja sebagai seed point
4. Tekan ENTER setelah selesai memilih seed -> hasil segmentasi tampil otomatis

Atau ganti path foto di baris: IMAGE_PATH = "..."
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cv2
import sys
import os

# ──────────────────────────────────────────────────────────
# KONFIGURASI - ubah sesuai kebutuhan
# ──────────────────────────────────────────────────────────
IMAGE_PATH = ""       # Kosongkan untuk pilih via dialog, atau isi path foto
DELTA_T    = 15       # Threshold toleransi intensitas (coba 10-30)
MAX_SEEDS  = 5        # Maksimal seed point yang bisa diklik
# ──────────────────────────────────────────────────────────


def load_image(path=""):
    if path and os.path.exists(path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    # Coba tkinter file dialog
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Pilih foto",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )
        root.destroy()
        if not path:
            print("Tidak ada foto dipilih. Program berhenti.")
            sys.exit()
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except Exception:
        print("Tkinter tidak tersedia. Masukkan path foto secara manual.")
        path = input("Path foto: ").strip().strip('"')
        if not os.path.exists(path):
            print("File tidak ditemukan.")
            sys.exit()
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img


def region_growing(gray, seed_points, threshold):
    rows, cols  = gray.shape
    visited     = np.zeros((rows, cols), dtype=bool)
    region_map  = np.zeros((rows, cols), dtype=int)
    directions  = [(-1,0),(1,0),(0,-1),(0,1),
                   (-1,-1),(-1,1),(1,-1),(1,1)]   # 8-tetangga

    for region_id, (sr, sc) in enumerate(seed_points, start=1):
        if visited[sr, sc]:
            continue
        seed_val = float(gray[sr, sc])
        queue    = [(sr, sc)]
        visited[sr, sc]    = True
        region_map[sr, sc] = region_id

        while queue:
            r, c = queue.pop(0)
            for dr, dc in directions:
                nr, nc = r+dr, c+dc
                if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                    if abs(float(gray[nr, nc]) - seed_val) <= threshold:
                        visited[nr, nc]    = True
                        region_map[nr, nc] = region_id
                        queue.append((nr, nc))

    return region_map


def colorize(region_map, n_regions):
    palette = [
        [255,255,255],
        [ 74,144,226], [240,120, 50], [ 80,200,120],
        [220, 70, 70], [150, 80,200], [240,200, 50],
        [ 50,200,200], [200,100,150], [100,180, 80],
    ]
    h, w   = region_map.shape
    output = np.zeros((h, w, 3), dtype=np.uint8)
    for rid in range(1, n_regions+1):
        color = palette[rid % len(palette)]
        mask  = region_map == rid
        output[mask] = color
    # Piksel yang tidak masuk region mana pun -> abu-abu
    output[region_map == 0] = [180, 180, 180]
    return output


def create_overlay(original, region_map, n_regions, alpha=0.5):
    colored  = colorize(region_map, n_regions)
    original_resized = cv2.resize(
        original, (region_map.shape[1], region_map.shape[0])
    )
    overlay  = (alpha * colored + (1-alpha) * original_resized).astype(np.uint8)
    return overlay


# ── MAIN ──────────────────────────────────────────────────
print("=" * 50)
print("  Region Growing - Computer Vision W06")
print("=" * 50)

# 1. Load foto
original = load_image(IMAGE_PATH)
print(f"Foto dimuat: {original.shape[1]}x{original.shape[0]} piksel")

# 2. Resize jika terlalu besar (agar proses cepat)
MAX_DIM = 600
h, w    = original.shape[:2]
if max(h, w) > MAX_DIM:
    scale    = MAX_DIM / max(h, w)
    new_w    = int(w * scale)
    new_h    = int(h * scale)
    original = cv2.resize(original, (new_w, new_h))
    print(f"Foto diresize ke: {new_w}x{new_h} piksel")

# 3. Convert ke grayscale untuk proses growing
gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)

# 4. Pilih seed point dengan klik mouse
seed_points = []

fig_pick, ax_pick = plt.subplots(figsize=(8, 6))
ax_pick.imshow(original)
ax_pick.set_title(
    f"Klik untuk pilih SEED POINT (maks {MAX_SEEDS})\n"
    "Tekan ENTER setelah selesai",
    fontsize=11
)
ax_pick.axis("off")
markers = []

def onclick(event):
    if event.inaxes != ax_pick:
        return
    if len(seed_points) >= MAX_SEEDS:
        print(f"Maksimal {MAX_SEEDS} seed point sudah dipilih.")
        return
    x, y = int(event.xdata), int(event.ydata)
    seed_points.append((y, x))
    m, = ax_pick.plot(x, y, 'r*', markersize=14)
    markers.append(m)
    ax_pick.set_title(
        f"Seed {len(seed_points)}: ({x}, {y})  |  intensitas = {gray[y,x]}\n"
        f"Total: {len(seed_points)}/{MAX_SEEDS} — Tekan ENTER selesai",
        fontsize=10
    )
    fig_pick.canvas.draw()
    print(f"  Seed {len(seed_points)}: piksel ({x},{y}), intensitas={gray[y,x]}")

def onkey(event):
    if event.key == 'enter':
        plt.close(fig_pick)

fig_pick.canvas.mpl_connect('button_press_event', onclick)
fig_pick.canvas.mpl_connect('key_press_event', onkey)

print("\nJendela foto terbuka.")
print("→ Klik piksel yang ingin dijadikan seed point")
print("→ Tekan ENTER jika sudah selesai memilih\n")
plt.tight_layout()
plt.show()

if not seed_points:
    print("Tidak ada seed point dipilih. Program berhenti.")
    sys.exit()

print(f"\nSeed points dipilih: {[(c, r) for r, c in seed_points]}")
print(f"Menjalankan Region Growing dengan ΔT = {DELTA_T} ...")

# 5. Jalankan region growing
region_map = region_growing(gray, seed_points, DELTA_T)
n_regions  = len(seed_points)
print(f"Selesai. {n_regions} region terbentuk.")

# Statistik tiap region
for rid in range(1, n_regions+1):
    mask   = region_map == rid
    count  = np.sum(mask)
    total  = gray.size
    pct    = 100 * count / total
    vals   = gray[mask]
    print(f"  Region {rid}: {count} piksel ({pct:.1f}%) | "
          f"intensitas rata-rata = {vals.mean():.1f}")

unvisited = np.sum(region_map == 0)
print(f"  Tidak masuk region: {unvisited} piksel "
      f"({100*unvisited/gray.size:.1f}%)")

# 6. Tampilkan hasil
colored  = colorize(region_map, n_regions)
overlay  = create_overlay(original, region_map, n_regions, alpha=0.45)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    f"Hasil Region Growing  |  ΔT={DELTA_T}  |  {n_regions} region",
    fontsize=13, fontweight='bold'
)

# Panel 1 - foto asli + seed
axes[0].imshow(original)
for (sr, sc) in seed_points:
    axes[0].plot(sc, sr, 'r*', markersize=14)
axes[0].set_title("Foto asli + seed point (★)", fontsize=11)
axes[0].axis("off")

# Panel 2 - segmentasi warna
axes[1].imshow(colored)
axes[1].set_title("Hasil segmentasi (tiap warna = 1 region)", fontsize=11)
axes[1].axis("off")

# Panel 3 - overlay
axes[2].imshow(overlay)
axes[2].set_title("Overlay (segmentasi + foto asli)", fontsize=11)
axes[2].axis("off")

# Legend warna region
palette_hex = [
    '#4A90E2','#F07832','#50C878',
    '#DC4646','#9650C8','#F0C832',
    '#32C8C8','#C86496','#64B450',
]
legend_patches = [
    mpatches.Patch(color=palette_hex[(i) % len(palette_hex)],
                   label=f"Region {i+1}")
    for i in range(n_regions)
]
legend_patches.append(
    mpatches.Patch(color='#B4B4B4', label='Tidak masuk region')
)
fig.legend(handles=legend_patches, loc='lower center',
           ncol=min(n_regions+1, 5), fontsize=10,
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.06, 1, 1])

# Simpan hasil
out_path = "hasil_region_growing.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"\nHasil disimpan: {out_path}")
plt.show()