import cv2
import numpy as np
import json
from pathlib import Path
import os

class StyleExtractor:
    def __init__(self, glyphs_dir):
        self.glyphs_dir = Path(glyphs_dir)
        self.profile = {
            "slant": 0.0,
            "x_height": 0.0,
            "stroke_width": 0.0,
            "char_stats": {}
        }

    def extract_slant(self):
        """Estimate slant using the average orientation of all glyphs."""
        slants = []
        # We look at vertical characters to estimate slant
        for char_dir in self.glyphs_dir.iterdir():
            if not char_dir.is_dir() or not char_dir.name.startswith("char_"): continue
            
            try:
                char = chr(int(char_dir.name.split("_")[1]))
            except ValueError:
                continue
                
            for img_path in list(char_dir.glob("*.png"))[:10]: # Sample 10 per char
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
                
                # Use moments to find orientation
                coords = np.column_stack(np.where(thresh > 0))
                if len(coords) < 10: continue
                
                # PCA for orientation
                mean = np.mean(coords, axis=0)
                std_coords = coords - mean
                cov = np.cov(std_coords.T)
                evals, evecs = np.linalg.eig(cov)
                sort_indices = np.argsort(evals)[::-1]
                primary_v = evecs[:, sort_indices[0]]
                
                # Angle from vertical
                angle = np.degrees(np.arctan2(primary_v[1], primary_v[0]))
                # Normalize angle to be relative to vertical (which is ideally 0 in this coordinate system)
                # In image coords, vertical is [1, 0] or [-1, 0]
                slant = 90 - abs(angle) if abs(angle) < 90 else abs(angle) - 90
                slants.append(slant)
        
        if slants:
            self.profile["slant"] = float(np.median(slants))

    def extract_dimensions(self):
        """Calculate x-height and other size stats."""
        x_height_chars = ['a', 'c', 'e', 'm', 'n', 'o', 'r', 's', 'u', 'v', 'w', 'x']
        heights = []
        
        for char in x_height_chars:
            matches = list(self.glyphs_dir.glob(f"char_{ord(char)}*"))
            if not matches: continue
            char_dir = matches[0]
            
            for img_path in char_dir.glob("*.png"):
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                heights.append(img.shape[0])
                
        if heights:
            self.profile["x_height"] = float(np.median(heights))

    def extract_stroke_width(self):
        """Estimate stroke width using absolute thickness."""
        widths = []
        for char_dir in self.glyphs_dir.iterdir():
            if not char_dir.is_dir() or not char_dir.name.startswith("char_"): continue
            
            try:
                char = chr(int(char_dir.name.split("_")[1]))
            except ValueError:
                continue
                
            for img_path in list(char_dir.glob("*.png"))[:5]:
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
                
                dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
                widths.append(np.max(dist) * 2) # Diameter is approx 2 * max distance from center
        
        if widths:
            self.profile["stroke_width"] = float(np.median(widths))

    def run(self, output_file):
        print("Extracting slant...")
        self.extract_slant()
        print("Extracting dimensions...")
        self.extract_dimensions()
        print("Extracting stroke width...")
        self.extract_stroke_width()
        
        # Save profile
        with open(output_file, 'w') as f:
            json.dump(self.profile, f, indent=4)
        print(f"Profile saved to {output_file}")

if __name__ == "__main__":
    extractor = StyleExtractor("data/glyphs/classified")
    extractor.run("data/style_profile.json")
