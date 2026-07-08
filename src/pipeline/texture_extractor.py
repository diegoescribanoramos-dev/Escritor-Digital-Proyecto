import cv2
import numpy as np
import os
from pathlib import Path

def setup_dirs():
    Path("assets/highlighter").mkdir(parents=True, exist_ok=True)
    Path("assets/tippex_materials").mkdir(parents=True, exist_ok=True)

def process_highlighter(img_bgr, img_hsv, basename):
    # Rango para Amarillo/Verde Fosforito en HSV
    # Hue: OpenCV usa 0-179. Amarillo es ~30. Verde claro ~45.
    lower_yellow = np.array([20, 50, 100])
    upper_yellow = np.array([45, 255, 255])
    
    mask = cv2.inRange(img_hsv, lower_yellow, upper_yellow)
    
    # Limpiar ruido
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Encontrar contornos
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    count = 0
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area > 1000: # Ignorar manchas pequeñas
            x, y, w, h = cv2.boundingRect(cnt)
            # Extraer ROI
            roi_mask = mask[y:y+h, x:x+w]
            
            # Guardamos la máscara en escala de grises que representará la OPACIDAD del trazo
            # Como es un subrayador real, queremos capturar la intensidad real. 
            # El Saturation channel puede ser un buen proxy de la intensidad del fosforito.
            roi_sat = img_hsv[y:y+h, x:x+w, 1] 
            
            # Normalizar para que el máximo sea 255
            roi_alpha = cv2.normalize(roi_sat, None, 0, 255, cv2.NORM_MINMAX)
            # Solo mantener donde la mascara detectó color
            roi_alpha = cv2.bitwise_and(roi_alpha, roi_mask)
            
            out_path = f"assets/highlighter/{basename}_stroke_{i}.png"
            cv2.imwrite(out_path, roi_alpha)
            count += 1
            
    return count

def process_tippex_material(img_bgr, img_gray, basename):
    # En lugar de usar umbrales de luz (que fallan con sombras o luces amarillas),
    # como la instrucción es tomar una foto macro al centro de la mancha,
    # simplemente recortamos el centro absoluto de la imagen a lo bestia.
    
    h, w = img_bgr.shape[:2]
    
    # Tomamos el 40% central de la imagen (garantizando que es textura pura si el usuario centró la foto)
    crop_w = int(w * 0.4)
    crop_h = int(h * 0.4)
    
    start_x = (w - crop_w) // 2
    start_y = (h - crop_h) // 2
    
    patch = img_bgr[start_y:start_y+crop_h, start_x:start_x+crop_w]
    
    out_path = f"assets/tippex_materials/{basename}_mat_0.png"
    cv2.imwrite(out_path, patch)
    
    return 1

def main():
    setup_dirs()
    input_dir = Path("data/glyphs/unlabeled")
    if not input_dir.exists():
        print(f"Carpeta no encontrada: {input_dir}")
        return
        
    print("Buscando fotos en data/unlabelled...")
    valid_exts = ['.jpg', '.jpeg', '.png']
    
    total_highlighter = 0
    total_tippex = 0
    
    for img_path in input_dir.iterdir():
        if img_path.suffix.lower() not in valid_exts:
            continue
            
        print(f"\nProcesando: {img_path.name}")
        img_array = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if img is None:
            continue
            
        # Redimensionar si es brutalmente enorme para procesar mas rapido
        if img.shape[1] > 3000:
            scale = 3000 / img.shape[1]
            img = cv2.resize(img, (0, 0), fx=scale, fy=scale)
            
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        basename = img_path.stem
        
        h_count = process_highlighter(img, img_hsv, basename)
        t_count = process_tippex_material(img, img_gray, basename)
        
        print(f"  -> {h_count} trazos de fosforito extraídos.")
        print(f"  -> {t_count} parches de material Tipp-Ex extraídos.")
        
        total_highlighter += h_count
        total_tippex += t_count
        
    print("\n==============================")
    print("RESUMEN DE EXTRACCIÓN ORGÁNICA")
    print(f"Trazos de Fosforito en librería: {total_highlighter}")
    print(f"Parches de material Tipp-Ex en librería: {total_tippex}")
    print("==============================")

if __name__ == "__main__":
    main()
