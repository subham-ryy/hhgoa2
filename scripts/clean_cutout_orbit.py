import os
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

def extract_original_orbit():
    img_path = "raw_assets/orbit.png"
    img = Image.open(img_path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    
    # 1. Identify pure white / off-white background
    # White background has all channels high
    is_white = (r > 235) & (g > 235) & (b > 235)
    
    # Label connected components of white
    labeled, num_features = label(is_white)
    
    # Find which components touch the outer borders (corners/edges)
    h, w = is_white.shape
    border_labels = set(labeled[0, :]).union(
        set(labeled[h-1, :]),
        set(labeled[:, 0]),
        set(labeled[:, w-1])
    )
    border_labels.discard(0)
    
    # Mask of the outer white background connected to borders
    bg_mask = np.isin(labeled, list(border_labels))
    
    # Foregound mask = NOT outer white background
    fg_mask = (~bg_mask).astype(np.float32)
    
    # 2. Smoothly feather the foreground boundary using distance transform
    # Inside the foreground: distance from background
    dist_inside = distance_transform_edt(fg_mask)
    
    # Soft alpha ramp: 0 at the edge, ramping to 1.0 over 25 pixels
    feather_px = 25.0
    alpha = np.clip(dist_inside / feather_px, 0.0, 1.0)
    
    # Smoothstep curve for seamless blending
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    
    # Also do a slight smooth gaussian on the alpha
    alpha = gaussian_filter(alpha, sigma=1.5)
    
    # Keep 100% of original RGB intact! No color alteration, no unmultiplying
    out_arr = arr.copy()
    out_arr[:, :, 3] = alpha * 255.0
    
    out_img = Image.fromarray(out_arr.astype(np.uint8), "RGBA")
    
    os.makedirs("frontend/public/processed", exist_ok=True)
    out_img.save("frontend/public/orbit_clean.png", "PNG")
    out_img.save("frontend/public/processed/orbit_clean.png", "PNG")
    print(f"Successfully created clean orbit asset with 100% original colors: {out_img.size}")

if __name__ == "__main__":
    extract_original_orbit()
