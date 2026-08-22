import os
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

def create_pure_luminous_rings():
    img_path = "raw_assets/rings.png"
    img = Image.open(img_path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    
    # 1. Identify outer white background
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
    
    # 2. Extract brightness / luminance of the artwork
    # In the artwork, the constellation lines and nodes are bright, the background of the artwork is dark
    max_channel = np.maximum(np.maximum(r, g), b)
    
    # Smooth foreground feathering
    dist_inside = distance_transform_edt(fg_mask)
    outer_feather = np.clip(dist_inside / 40.0, 0.0, 1.0)
    outer_feather = outer_feather * outer_feather * (3.0 - 2.0 * outer_feather)
    
    # Luminance-based alpha: Black pixels become 0 alpha, glowing gold nodes stay 100% alpha
    # Smooth tone curve
    luma_alpha = np.clip(max_channel / 180.0, 0.0, 1.0)
    luma_alpha = np.power(luma_alpha, 1.2)
    
    # Combined alpha: Only glowing golden particles, threads, and atmospheric highlights exist
    final_alpha = luma_alpha * outer_feather * 255.0
    
    out_arr = arr.copy()
    out_arr[:, :, 3] = final_alpha
    
    out_img = Image.fromarray(out_arr.astype(np.uint8), "RGBA")
    
    os.makedirs("frontend/public", exist_ok=True)
    out_img.save("frontend/public/rings_clean.png", "PNG")
    out_img.save("frontend/public/rings.png", "PNG")
    out_img.save("frontend/dist/rings_clean.png", "PNG")
    out_img.save("frontend/dist/rings.png", "PNG")
    print(f"Generated pure luminous rings: {out_img.size}")

if __name__ == "__main__":
    create_pure_luminous_rings()
