import numpy as np
from PIL import Image

def perfect_unmultiply_white(img_path, out_path):
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    
    # In an image rendered on white, min(r,g,b) indicates the white background contribution
    min_rgb = np.minimum(np.minimum(r, g), b)
    
    # Alpha = 1 - (min_rgb / 255.0)
    # We can boost contrast slightly for deep blacks
    alpha = 1.0 - (min_rgb / 255.0)
    alpha = np.clip(alpha, 0.0, 1.0)
    
    # Unmultiply RGB: C_orig = (C - 255*(1-alpha)) / alpha
    # Avoid div by zero
    safe_alpha = np.maximum(alpha, 1e-5)
    
    r_orig = (r - 255.0 * (1.0 - alpha)) / safe_alpha
    g_orig = (g - 255.0 * (1.0 - alpha)) / safe_alpha
    b_orig = (b - 255.0 * (1.0 - alpha)) / safe_alpha
    
    r_orig = np.clip(r_orig, 0, 255)
    g_orig = np.clip(g_orig, 0, 255)
    b_orig = np.clip(b_orig, 0, 255)
    
    # Apply a smooth elliptical boundary feather so outer edges taper softly to 0
    h, w = arr.shape[:2]
    Y, X = np.ogrid[:h, :w]
    center_y, center_x = h / 2.0, w / 2.0
    norm_dist = np.sqrt(((X - center_x) / (w * 0.46))**2 + ((Y - center_y) / (h * 0.46))**2)
    feather = np.clip((1.0 - norm_dist) / 0.25, 0.0, 1.0)
    feather = feather * feather * (3.0 - 2.0 * feather)
    
    final_alpha = alpha * feather * 255.0
    
    out_arr = np.dstack([r_orig, g_orig, b_orig, final_alpha]).astype(np.uint8)
    out_img = Image.fromarray(out_arr, "RGBA")
    out_img.save(out_path, "PNG")
    print(f"Perfect unmultiplied asset saved: {out_path} ({out_img.size})")

if __name__ == "__main__":
    perfect_unmultiply_white("raw_assets/orbit.png", "frontend/public/orbit_clean.png")
    perfect_unmultiply_white("raw_assets/orbit.png", "frontend/public/processed/orbit_clean.png")
