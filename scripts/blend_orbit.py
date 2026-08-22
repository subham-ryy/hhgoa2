import os
import numpy as np
from PIL import Image

def blend_orbit_seamlessly():
    img_path = "raw_assets/orbit.png"
    img = Image.open(img_path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    
    h, w = arr.shape[:2]
    r, g, b, a = arr[:,:,0], arr[:,:,1], arr[:,:,2], arr[:,:,3]
    
    # 1. Remove white background (outer canvas in raw_assets/orbit.png)
    min_rgb = np.minimum(np.minimum(r, g), b)
    white_alpha = np.clip((255.0 - min_rgb) / 45.0 * 255.0, 0, 255)
    
    # 2. Radial / Elliptical soft feather mask to eliminate any rectangular box boundaries
    Y, X = np.ogrid[:h, :w]
    center_y, center_x = h / 2.0, w / 2.0
    
    # Normalized elliptical distance from center
    # Radius X = w * 0.44, Radius Y = h * 0.44
    norm_dist = np.sqrt(((X - center_x) / (w * 0.44))**2 + ((Y - center_y) / (h * 0.44))**2)
    
    # Smoothstep feather from 0.70 to 1.0
    radial_mask = np.clip((1.0 - norm_dist) / 0.30, 0.0, 1.0)
    radial_mask = radial_mask * radial_mask * (3.0 - 2.0 * radial_mask) # cubic smoothstep
    
    # 3. For dark outer nebula, make black pixels blend with screen/additive or smoothly fade to 0
    # Luminance of pixel
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    
    # Final alpha is combined
    final_alpha = (white_alpha / 255.0) * radial_mask * 255.0
    arr[:,:,3] = final_alpha
    
    out_img = Image.fromarray(arr.astype(np.uint8), "RGBA")
    out_img.save("frontend/public/processed/orbit_clean.png", "PNG")
    out_img.save("frontend/public/orbit_clean.png", "PNG")
    print(f"Generated seamlessly blended orbit_clean.png: {out_img.size}")

if __name__ == "__main__":
    blend_orbit_seamlessly()
