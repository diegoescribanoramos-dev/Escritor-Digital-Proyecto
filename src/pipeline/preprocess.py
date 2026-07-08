import cv2
import numpy as np
import argparse
from pathlib import Path

def get_skew_angle(cv_image):
    new_image = cv_image.copy()
    gray = cv2.cvtColor(new_image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
    dilate = cv2.dilate(thresh, kernel, iterations=2)
    
    contours, _ = cv2.findContours(dilate, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
        
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest_contour = contours[0]
    minAreaRect = cv2.minAreaRect(largest_contour)
    angle = minAreaRect[-1]

    if angle < -45:
        angle = 90 + angle
    return -1.0 * angle

def deskew(cv_image, angle):
    (h, w) = cv_image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(cv_image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    return rotated

def remove_grid(cv_image):
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    # Threshold to find potentially long lines (grid)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    
    # Check if there is a grid (high density of long lines)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    detected_h = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    detected_v = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    
    # If density is very low, assume no grid and return
    if np.sum(detected_h) / 255 < 500 and np.sum(detected_v) / 255 < 500:
        return cv_image

    # Remove horizontal lines
    cnts = cv2.findContours(detected_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    for c in cnts:
        cv2.drawContours(cv_image, [c], -1, (255,255,255), 2)

    # Remove vertical lines
    cnts = cv2.findContours(detected_v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    for c in cnts:
        cv2.drawContours(cv_image, [c], -1, (255,255,255), 2)
        
    return cv_image

def adaptive_binarize(cv_image):
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    
    # Fast denoising
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    
    # Adaptive threshold with larger block size for more uniform results
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 51, 15)
    
    # Morphological cleaning
    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    return thresh

def process_image(image_path, output_dir):
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Error loading {image_path}")
            return
            
        print(f"Processing {image_path.name}...")
        angle = get_skew_angle(img)
        print(f"  Deskewing by {angle:.2f} degrees")
        deskewed = deskew(img, angle)
        
        print("  Removing grid...")
        no_grid = remove_grid(deskewed)
        
        print("  Binarizing...")
        binarized = adaptive_binarize(no_grid)
        
        output_path = Path(output_dir) / f"{image_path.stem}_prep.png"
        cv2.imwrite(str(output_path), binarized)
        print(f"  Saved to {output_path}")
        
    except Exception as e:
        print(f"Failed to process {image_path}: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocess handwriting scanned pages")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input image file or directory")
    parser.add_argument("--output", "-o", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if input_path.is_file():
        process_image(input_path, output_dir)
    elif input_path.is_dir():
        import glob
        for ext in ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG'):
            for file in input_path.glob(ext):
                # Skip already preprocessed files to prevent looping
                if not file.name.endswith("_prep.png"):
                    process_image(file, output_dir)
