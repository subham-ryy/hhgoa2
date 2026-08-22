import os
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

def process_rings():
    img_path = "raw_assets/rings.png"
    img = Image.open(img_path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    
    # 1. Identify pure white outer background
    is_white = (r > 235) & (g > 235) & (b > 235)
    labeled, num_features = label(is_white)
    
    h, w = is_white.shape
    border_labels = set(labeled[0, :]).union(
        set(labeled[h-1, :]),
        set(labeled[:, 0]),
        set(labeled[:, w-1])
    )
    border_labels.discard(0)
    
    bg_mask = np.isin(labeled, list(border_labels))
    fg_mask = (~bg_mask).astype(np.float32)
    
    # Feather boundary over 30px
    dist_inside = distance_transform_edt(fg_mask)
    feather_px = 30.0
    alpha = np.clip(dist_inside / feather_px, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    alpha = gaussian_filter(alpha, sigma=2.0)
    
    out_arr = arr.copy()
    out_arr[:, :, 3] = alpha * 255.0
    
    out_img = Image.fromarray(out_arr.astype(np.uint8), "RGBA")
    os.makedirs("frontend/public", exist_ok=True)
    out_img.save("frontend/public/rings_clean.png", "PNG")
    out_img.save("frontend/public/rings.png", "PNG")
    out_img.save("frontend/dist/rings_clean.png", "PNG")
    out_img.save("frontend/dist/rings.png", "PNG")
    print(f"Saved clean rings asset: {out_img.size}")

if __name__ == "__main__":
    process_rings()
