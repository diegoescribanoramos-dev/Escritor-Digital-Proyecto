import cv2
import numpy as np
import os
import shutil
from pathlib import Path
from sklearn.neighbors import LocalOutlierFactor

class DataSanitizer:
    def __init__(self, data_dir, anomaly_dir):
        self.data_dir = Path(data_dir)
        self.anomaly_dir = Path(anomaly_dir)
        self.anomaly_dir.mkdir(parents=True, exist_ok=True)
        
    def extract_features(self, img_path):
        """Load image, pad to square, resize to 32x32, and flatten."""
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None: return None
        
        # Invert to make text white on black background (better for comparison)
        _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY_INV)
        
        # Pad to square to preserve aspect ratio
        h, w = thresh.shape
        max_dim = max(h, w)
        pad_y = (max_dim - h) // 2
        pad_x = (max_dim - w) // 2
        
        padded = cv2.copyMakeBorder(thresh, pad_y, max_dim-h-pad_y, 
                                  pad_x, max_dim-w-pad_x, 
                                  cv2.BORDER_CONSTANT, value=0)
        
        # Resize safely
        resized = cv2.resize(padded, (32, 32), interpolation=cv2.INTER_AREA)
        return resized.flatten()

    def sanitize_dataset(self, contamination=0.05):
        """Finds and isolates anomalies in each character folder."""
        total_anomalies = 0
        
        print("Iniciando escaneo de anomalías...")
        
        for char_dir in self.data_dir.iterdir():
            if not char_dir.is_dir() or not char_dir.name.startswith("char_"): continue
            
            try:
                char = chr(int(char_dir.name.split("_")[1]))
            except ValueError:
                char = char_dir.name # Fallback for printing if malformed
                
            img_paths = list(char_dir.glob("*.png"))
            
            if len(img_paths) < 10:
                print(f"[{char}] Saltando (insuficientes muestras: {len(img_paths)})")
                continue
                
            features = []
            valid_paths = []
            
            for p in img_paths:
                f = self.extract_features(p)
                if f is not None:
                    features.append(f)
                    valid_paths.append(p)
                    
            if not features: continue
            
            X = np.array(features)
            
            # Local Outlier Factor is great for detecting density-based anomalies
            try:
                # Contamination defines the proportion of outliers in the data set
                clf = LocalOutlierFactor(n_neighbors=min(20, len(X)-1), contamination=contamination)
                preds = clf.fit_predict(X)
                
                # preds is 1 for inliers, -1 for outliers
                outlier_indices = np.where(preds == -1)[0]
                
                if len(outlier_indices) > 0:
                    char_anomaly_dir = self.anomaly_dir / char_dir.name
                    char_anomaly_dir.mkdir(parents=True, exist_ok=True)
                    
                    for idx in outlier_indices:
                        outlier_path = valid_paths[idx]
                        dest_path = char_anomaly_dir / outlier_path.name
                        shutil.move(str(outlier_path), str(dest_path))
                        total_anomalies += 1
                        
                    print(f"[{char}] Detectadas y movidas {len(outlier_indices)} anomalías.")
                else:
                    print(f"[{char}] Muestras consistentes.")
                    
            except Exception as e:
                print(f"[{char}] Error procesando anomalías: {e}")
                
        print(f"\nFinalizado. {total_anomalies} glifos anómalos movidos a {self.anomaly_dir}.")

if __name__ == '__main__':
    sanitizer = DataSanitizer("data/glyphs/classified", "data/glyphs/anomalies")
    # Using 5% contamination as a baseline for typical manual labeling error
    sanitizer.sanitize_dataset(contamination=0.05)
