import os

# ─────────────────────────────────────────────────────────────────────────────
# ★ [Important] Thread-limiting settings to prevent multiprocessing slowdowns.
# These must be set before importing numpy and similar libraries.
# ─────────────────────────────────────────────────────────────────────────────
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import matplotlib.colors as mcol
from PIL import Image
import magpylib as mag
import random
import uuid
import time
import signal
import sys
from multiprocessing import Pool, cpu_count
from collections import defaultdict
from tqdm import tqdm  # progress-bar library

from .. import paths
from . import physics
from . import palettes

# ── 1. Config ────────────────────────────────────────────────
class Config:
    TOTAL_TARGET_COUNT = 500000  # total number of images to generate
    IMAGES_PER_LABEL = 5        # number of image variants to generate per label
    OUTPUT_DIRECTORY = './data'
    
    MASK_STRUCT_PATH = paths.MASK_PNG
    MASK_CIRCLE_PATH = paths.CIRCLE_PNG
    
    GRID_RES = 200     # output image resolution
    
    MASK_RES_FACTOR = 1

    FIG_SIZE = (6, 6)

    OUTER_RADIUS = physics.OUTER_RADIUS
    GRID_LIM = OUTER_RADIUS + 2
    INNER_RADIUS = physics.INNER_RADIUS

    NUM_MAGNETS = physics.NUM_MAGNETS
    SIDE_LEN = physics.SIDE_LEN
    THICKNESS = physics.THICKNESS
    M0 = physics.M0
    Z_PLANE = 0.5

    NOISE_POS_LIMIT = 0.05
    NOISE_ANG_LIMIT = 0.0

    MASK_SCALE = 0.5
    TAU = palettes.PLASMONIC_TAG_TAU
    GAMMA = palettes.PLASMONIC_TAG_GAMMA

    NAME_MAP = {code: char for char, code in physics.CHAR_TO_CODE.items()}
    NAME_MAP_INV = {v: k for k, v in NAME_MAP.items()}
    ALLOWED_CODES = [1, 2, 3, 4, 5, 6]

    COLORS_HEX = palettes.TAG_DUAL_OUTPUT_POLARIZER_PALETTES[60]
    Z_RGB_HEX = palettes.PLASMONIC_TAG_Z_ALIGNED_COLOR

# ── 2. Utilities and global data ──────────────────────────────────────
GLOBAL_DATA = {}

def init_worker():
    # Ignore SIGINT so worker processes don't become zombies on Ctrl+C.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # On spawn-based platforms (Windows, and macOS by default since Python
    # 3.8), each worker process re-imports this module fresh instead of
    # inheriting the parent's memory via fork's copy-on-write, so GLOBAL_DATA
    # starts out empty here. Populate it locally in that case. On fork
    # platforms GLOBAL_DATA is already inherited from the parent, so this is
    # a no-op there.
    if not GLOBAL_DATA:
        initialize_environment()

def get_palette():
    rgb_palette = np.array([mcol.to_rgb(c) for c in Config.COLORS_HEX])
    z_rgb = np.array(mcol.to_rgb(Config.Z_RGB_HEX))
    return rgb_palette, z_rgb, len(Config.COLORS_HEX)

# ── 3. Initialisation (mask loading and grid generation) ──────────────────────────
def initialize_environment():
    os.makedirs(Config.OUTPUT_DIRECTORY, exist_ok=True)
    
    img_struct = Image.open(paths.asset(Config.MASK_STRUCT_PATH)).convert("RGBA")
    img_circle = Image.open(paths.asset(Config.MASK_CIRCLE_PATH)).convert("RGBA")
    W0, H0 = img_struct.size

    w = int(W0 * Config.MASK_SCALE * Config.MASK_RES_FACTOR)
    h = int(H0 * Config.MASK_SCALE * Config.MASK_RES_FACTOR)
    
    img_struct_resized = img_struct.resize((w, h), Image.NEAREST)
    img_circle_resized = img_circle.resize((w, h), Image.NEAREST)

    full_w = W0 * Config.MASK_RES_FACTOR
    full_h = H0 * Config.MASK_RES_FACTOR
    
    yoff = (full_h - h) // 2
    xoff = (full_w - w) // 2

    structure_bool_full = np.zeros((full_h, full_w), dtype=bool)
    circle_bool_full = np.zeros((full_h, full_w), dtype=bool)

    arr_struct = np.array(img_struct_resized)
    arr_circle = np.array(img_circle_resized)
    
    bool_struct_small = arr_struct[:, :, 3] > 0
    bool_circle_small = arr_circle[:, :, 3] > 0
    
    structure_bool_full[yoff:yoff+h, xoff:xoff+w] = bool_struct_small
    circle_bool_full[yoff:yoff+h, xoff:xoff+w] = bool_circle_small

    x_mask = np.linspace(-Config.GRID_LIM, Config.GRID_LIM, full_w)
    y_mask = np.linspace(Config.GRID_LIM, -Config.GRID_LIM, full_h)
    Xm, Ym = np.meshgrid(x_mask, y_mask)
    pos_m_base = np.column_stack([Xm.ravel(), Ym.ravel(), np.full(Xm.size, Config.Z_PLANE)])
    
    calc_indices = np.flatnonzero(circle_bool_full.ravel())

    # Store the read-only data shared across worker processes.
    GLOBAL_DATA['structure_bool'] = structure_bool_full
    GLOBAL_DATA['circle_bool'] = circle_bool_full
    GLOBAL_DATA['calc_indices'] = calc_indices
    GLOBAL_DATA['Xm_shape'] = Xm.shape
    GLOBAL_DATA['pos_m_base'] = pos_m_base
    GLOBAL_DATA['palette'] = get_palette()

# ── 4. Worker functions ──────────────────────────────────────────────────
def create_ideal_magnet_layout(magnet_arrangement):
    """Thin wrapper kept for backward compatibility; the shared magnet
    model now lives in physics.create_magnets()."""
    return physics.create_magnets(magnet_arrangement)

def get_noisy_grid_subset(pos_m_base, calc_indices):
    noise_dx = random.uniform(-Config.NOISE_POS_LIMIT, Config.NOISE_POS_LIMIT)
    noise_dy = random.uniform(-Config.NOISE_POS_LIMIT, Config.NOISE_POS_LIMIT)
    noise_ang = random.uniform(-Config.NOISE_ANG_LIMIT, Config.NOISE_ANG_LIMIT)
    
    pos_subset = pos_m_base[calc_indices]
    rad = np.deg2rad(noise_ang)
    c, s = np.cos(rad), np.sin(rad)
    x = pos_subset[:, 0]
    y = pos_subset[:, 1]
    z = pos_subset[:, 2]
    x_rot = c * x - s * y
    y_rot = s * x + c * y
    pos_subset_noisy = np.column_stack([x_rot + noise_dx, y_rot + noise_dy, z])
    return pos_subset_noisy, noise_ang

def calculate_field_colors_optimized(magnets, pos_subset_noisy, ang_noise, Xm_shape, calc_indices, palette_data):
    rgb_palette, z_rgb, n_bins = palette_data
    total_pixels = Xm_shape[0] * Xm_shape[1]
    Bx_flat = np.zeros(total_pixels)
    By_flat = np.zeros(total_pixels)
    Bz_flat = np.zeros(total_pixels)

    if magnets and len(pos_subset_noisy) > 0:
        Bm = mag.getB(magnets, pos_subset_noisy, sumup=True)
        if ang_noise != 0:
            rad = np.deg2rad(-ang_noise)
            c, s = np.cos(rad), np.sin(rad)
            bx_local = c * Bm[:, 0] - s * Bm[:, 1]
            by_local = s * Bm[:, 0] + c * Bm[:, 1]
        else:
            bx_local = Bm[:, 0]
            by_local = Bm[:, 1]
            
        Bx_flat[calc_indices] = bx_local
        By_flat[calc_indices] = by_local
        Bz_flat[calc_indices] = Bm[:, 2]

    Bx_m = Bx_flat.reshape(Xm_shape)
    By_m = By_flat.reshape(Xm_shape)
    Bz_m = Bz_flat.reshape(Xm_shape)

    theta_full = np.degrees(np.arctan2(By_m, Bx_m))
    theta_ori = (theta_full + 180) % 180
    f_idx = np.interp(theta_ori, np.linspace(0, 180, n_bins), np.arange(n_bins))
    idx_1 = np.clip(np.floor(f_idx).astype(int), 0, n_bins - 1)
    idx_2 = np.clip(np.ceil(f_idx).astype(int), 0, n_bins - 1)
    frac = (f_idx - idx_1)[..., None]
    
    orig_rgb = (1 - frac) * rgb_palette[idx_1] + frac * rgb_palette[idx_2]
    rh = np.sqrt(Bx_m**2 + By_m**2) / (np.sqrt(Bx_m**2 + By_m**2 + Bz_m**2) + 1e-12)
    blend = np.maximum((rh - Config.TAU)/(1 - Config.TAU), 0)**Config.GAMMA
    
    return blend[..., None] * orig_rgb + (1 - blend[..., None]) * z_rgb

def save_composite_image(blended_img, structure_bool, circle_bool, output_path):
    rgb_final = (np.clip(blended_img, 0, 1) * 255).astype(np.uint8)
    rgb_final[structure_bool] = [0, 0, 0]
    alpha_final = (circle_bool.astype(np.uint8) * 255)
    rgba_final = np.dstack((rgb_final, alpha_final))
    
    pil_img = Image.fromarray(rgba_final)
    bbox = pil_img.getbbox()
    if bbox:
        pil_img.crop(bbox).save(output_path)
    else:
        pil_img.save(output_path)

# ── [Worker function] the unit of work each process performs ───────────────────
def process_one_image(args):
    magnet_arrangement, count_to_generate = args # unpack the arguments

    # Use a different random seed per process.
    random.seed(os.getpid() + time.time())

    label_str = "".join([Config.NAME_MAP.get(code) for code in magnet_arrangement])
    magnets_ideal = create_ideal_magnet_layout(magnet_arrangement)

    # Reference the global data.
    pos_m_base = GLOBAL_DATA['pos_m_base']
    calc_indices = GLOBAL_DATA['calc_indices']
    Xm_shape = GLOBAL_DATA['Xm_shape']
    palette = GLOBAL_DATA['palette']
    struct_bool = GLOBAL_DATA['structure_bool']
    circ_bool = GLOBAL_DATA['circle_bool']
    
    generated_files = []

    try:
        # Generate the requested number of images.
        for _ in range(count_to_generate):
            unique_id = uuid.uuid4().hex[:8]
            filename = f"{label_str}_{unique_id}.png"
            output_path = os.path.join(Config.OUTPUT_DIRECTORY, filename)
            
            pos_subset_noisy, ang_noise = get_noisy_grid_subset(pos_m_base, calc_indices)
            blended_img = calculate_field_colors_optimized(
                magnets_ideal, pos_subset_noisy, ang_noise, Xm_shape, calc_indices, palette
            )
            save_composite_image(blended_img, struct_bool, circ_bool, output_path)
            generated_files.append(filename)
            
    except Exception as e:
        sys.stderr.write(f"\n[ERROR] Worker error on {label_str}: {e}\n")
        return []
        
    return generated_files

# ── 5. Main entry point ──────────────────────────────────────────────────
def main():
    print(f"--- Starting generation (Smart Resume & Deduplication & TQDM) ---")

    initialize_environment()

    total_sets_needed = Config.TOTAL_TARGET_COUNT // Config.IMAGES_PER_LABEL
    print(f"Target: {total_sets_needed} sets total ({Config.IMAGES_PER_LABEL} images per set)")

    # 1. Scan existing files and tally counts.
    label_counts = defaultdict(int)

    if os.path.exists(Config.OUTPUT_DIRECTORY):
        files = os.listdir(Config.OUTPUT_DIRECTORY)
        print(f"Scanning existing files...")
        # Show scan progress with tqdm.
        for f in tqdm(files, desc="Scanning", unit="file"):
            if "_" in f and f.endswith(".png"):
                label_part = f.split("_")[0]
                if len(label_part) == 8:
                    try:
                        code_tuple = tuple(Config.NAME_MAP_INV[c] for c in label_part)
                        label_counts[code_tuple] += 1
                    except KeyError:
                        pass

    # 2. Build the task list.
    task_list = []

    # (1) Top-up sets (sets with fewer images than required).
    completed_sets = 0
    existing_unique_labels = set(label_counts.keys())

    for code, count in label_counts.items():
        if count >= Config.IMAGES_PER_LABEL:
            completed_sets += 1
        else:
            needed = Config.IMAGES_PER_LABEL - count
            task_list.append((code, needed))

    print(f"\nCompleted sets: {completed_sets}")
    print(f"Sets needing top-up: {len(task_list)}")

    # (2) Generate new sets.
    sets_still_needed = total_sets_needed - completed_sets - len(task_list)

    if sets_still_needed > 0:
        print(f"New sets to generate: {sets_still_needed}")
        generated_new = 0
        while generated_new < sets_still_needed:
            new_code = tuple(random.choices(Config.ALLOWED_CODES, k=8))
            if new_code not in existing_unique_labels:
                existing_unique_labels.add(new_code)
                task_list.append((new_code, Config.IMAGES_PER_LABEL))
                generated_new += 1

    if not task_list:
        print("All work is already complete. Exiting.")
        return

    print(f"Total task queue: {len(task_list)} entries")

    # 3. Run with multiprocessing.
    max_cores = max(1, cpu_count() - 2)
    print(f"Using {max_cores} cores")

    start_time = time.time()

    try:
        # maxtasksperchild=50: periodically restart processes to avoid memory leaks.
        with Pool(processes=max_cores, initializer=init_worker, maxtasksperchild=50) as pool:
            results_iter = pool.imap_unordered(process_one_image, task_list)

            success_files = 0

            # Set up the tqdm progress bar.
            with tqdm(total=len(task_list), unit="set", ncols=100, desc="Generating") as pbar:
                for files in results_iter:
                    if not files:
                        pbar.write(f"[Warning] empty result returned")
                    else:
                        success_files += len(files)

                    # Update the progress bar.
                    pbar.update(1)
                    pbar.set_postfix(total_imgs=success_files)

    except KeyboardInterrupt:
        print("\nUser interrupt requested")
        pool.terminate()
        pool.join()
        return

    total_time = time.time() - start_time
    print(f"\nFinished! Total time: {total_time:.2f}s")
    if total_time > 0:
        print(f"Average speed: {success_files / total_time:.2f} images/sec")

if __name__ == "__main__":
    main()