import os
import numpy as np
from PIL import Image, ImageFilter

def make_transparent_from_white(img_path, out_path, threshold_white=240, feather=40):
    """
    Converts white/near-white background to transparent alpha, preserving dark and golden features.
    """
    img = Image.open(img_path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    
    r, g, b, a = arr[:,:,0], arr[:,:,1], arr[:,:,2], arr[:,:,3]
    
    # Calculate brightness / whiteness
    # Pixels where r, g, b are all high are white background
    min_rgb = np.minimum(np.minimum(r, g), b)
    
    # Calculate alpha based on how close min_rgb is to 255
    # If min_rgb >= 250 -> alpha = 0
    # If min_rgb <= (255 - feather) -> alpha = 255
    # Linear interpolation in between
    alpha = np.clip((255.0 - min_rgb) / float(feather) * 255.0, 0, 255)
    
    # For dark pixels with gold highlights, also ensure black stays intact
    # If a pixel was purely white, when we make it transparent, its RGB should be scaled or kept
    arr[:,:,3] = alpha
    
    out_img = Image.fromarray(arr.astype(np.uint8), "RGBA")
    out_img.save(out_path, "PNG")
    print(f"Saved: {out_path} ({out_img.size})")

def process_all():
    os.makedirs("frontend/public/processed", exist_ok=True)
    
    # Process orbit.png
    make_transparent_from_white("raw_assets/orbit.png", "frontend/public/processed/orbit_clean.png", threshold_white=235, feather=50)
    
    # Process rings.png
    make_transparent_from_white("raw_assets/rings.png", "frontend/public/processed/rings_clean.png", threshold_white=240, feather=40)
    
    # Process map.png
    make_transparent_from_white("raw_assets/map.png", "frontend/public/processed/map_clean.png", threshold_white=240, feather=45)

if __name__ == "__main__":
    process_all()
