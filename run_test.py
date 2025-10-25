import cv2
import os
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# --- CONFIGURATION ---
# 1. Change this to the name of your sample image
ORIGINAL_IMAGE = "my_image.png" 

# 2. These are the quality settings we will test
# For JPEG (0-100 scale, higher is better)
JPEG_QUALITIES = [90, 70, 50, 30, 10, 5]

# 3. For JPEG 2000 (as a compression ratio, higher is more compressed)
# These values mean: 20:1, 40:1, 60:1, 80:1, 100:1 ratios
JP2K_RATIOS = [20, 40, 60, 80, 100]
# --- END CONFIGURATION ---


def get_file_size(filepath):
    """Returns the file size in kilobytes (KB)."""
    return os.path.getsize(filepath) / 1024

def analyze_image(original_img, compressed_filepath):
    """Calculates file size, PSNR, and SSIM."""
    try:
        # Get file size
        file_size_kb = get_file_size(compressed_filepath)
        
        # Read the compressed image back in for analysis
        compressed_img = cv2.imread(compressed_filepath)
        
        # Ensure compressed image was read correctly
        if compressed_img is None:
            print(f"Error reading {compressed_filepath}")
            return 0, 0, 0
            
        # Ensure dimensions match
        if original_img.shape != compressed_img.shape:
             # This can happen if the image read fails
             print(f"Shape mismatch: {original_img.shape} vs {compressed_img.shape}")
             # Let's try to resize just in case, though this shouldn't happen
             compressed_img = cv2.resize(compressed_img, (original_img.shape[1], original_img.shape[0]))


        # Calculate metrics
        img_psnr = psnr(original_img, compressed_img, data_range=255)
        img_ssim = ssim(original_img, compressed_img, multichannel=True, data_range=255, channel_axis=2)
        
        return file_size_kb, img_psnr, img_ssim
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        return 0, 0, 0

def main():
    if not os.path.exists(ORIGINAL_IMAGE):
        print(f"Error: Original image not found: {ORIGINAL_IMAGE}")
        return

    # Load the original image
    original_img = cv2.imread(ORIGINAL_IMAGE)
    if original_img is None:
        print(f"Error: Could not read image: {ORIGINAL_IMAGE}")
        return
        
    original_size_kb = get_file_size(ORIGINAL_IMAGE)
    print("--- Case Study Data (Version 2) ---")
    print(f"Original Image: {ORIGINAL_IMAGE} (Size: {original_size_kb:.2f} KB)\n")
    print("Format | Setting | File Size (KB) | PSNR (dB) | SSIM (0-1)|")
    print("------ | ------- | -------------- | --------- | --------- |")

    # --- Test JPEG ---
    print("--- JPEG (Quality Scale) ---")
    for quality in JPEG_QUALITIES:
        filename = f"compressed_q{quality}.jpg"
        # Set JPEG quality parameter
        cv2.imwrite(filename, original_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        
        # Analyze
        size, val_psnr, val_ssim = analyze_image(original_img, filename)
        print(f"JPEG   | {quality: <7} | {size: <14.2f} | {val_psnr: <9.2f} | {val_ssim: <9.4f} |")
        
    print("------ | ------- | -------------- | --------- | --------- |")

    # --- Test JPEG 2000 ---
    print("--- JPEG 2000 (Compression Ratio) ---")
    for ratio in JP2K_RATIOS:
        filename = f"compressed_r{ratio}.jp2"
        # Set JPEG 2000 compression ratio
        # Note: 1 means lossless (or 1:1), 100 means 100:1 ratio.
        cv2.imwrite(filename, original_img, [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), ratio])
        
        # Analyze
        size, val_psnr, val_ssim = analyze_image(original_img, filename)
        print(f"JP2K   | {ratio: <7} | {size: <14.2f} | {val_psnr: <9.2f} | {val_ssim: <9.4f} |")

if __name__ == "__main__":
    main()