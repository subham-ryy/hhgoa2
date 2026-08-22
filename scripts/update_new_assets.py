import os
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

def process_new_assets():
    # 1. Process new orbit.png
    orbit_path = "raw_assets/orbit.png"
    img = Image.open(orbit_path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    
    # Identify pure white / off-white background
    is_white = (r > 235) & (g > 235) & (b > 235)
    
    # Label connected components of white
    labeled, num_features = label(is_white)
    
    # Find which components touch outer borders
    h, w = is_white.shape
    border_labels = set(labeled[0, :]).union(
        set(labeled[h-1, :]),
        set(labeled[:, 0]),
        set(labeled[:, w-1])
    )
    border_labels.discard(0)
    
    bg_mask = np.isin(labeled, list(border_labels))
    fg_mask = (~bg_mask).astype(np.float32)
    
    # Feather boundary over 25px
    dist_inside = distance_transform_edt(fg_mask)
    feather_px = 25.0
    alpha = np.clip(dist_inside / feather_px, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    alpha = gaussian_filter(alpha, sigma=1.5)
    
    out_arr = arr.copy()
    out_arr[:, :, 3] = alpha * 255.0
    
    out_img = Image.fromarray(out_arr.astype(np.uint8), "RGBA")
    os.makedirs("frontend/public", exist_ok=True)
    out_img.save("frontend/public/orbit_clean.png", "PNG")
    out_img.save("frontend/public/orbit.png", "PNG")
    print(f"Saved clean new orbit: {out_img.size}")
    
    # 2. Copy new map.png
    map_img = Image.open("raw_assets/map.png")
    map_img.save("frontend/public/map_clean.png", "PNG")
    map_img.save("frontend/public/map.png", "PNG")
    print(f"Saved clean new map: {map_img.size}")

if __name__ == "__main__":
    process_new_assets()
