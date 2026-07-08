import cv2
import numpy as np
import argparse
from pathlib import Path
import math

def is_diacritic(box, median_area, median_w, median_h):
    x, y, w, h = box
    area = w * h
    if area < median_area * 0.3 or h < median_h * 0.4:
        return True
    return False

def find_parent_for_diacritic(diacritic_box, all_boxes):
    dx, dy, dw, dh = diacritic_box
    dcx = dx + dw / 2
    best_parent_idx = -1
    min_dist = float('inf')
    
    for i, pbox in enumerate(all_boxes):
        if pbox == diacritic_box: continue
        px, py, pw, ph = pbox
        pcx = px + pw / 2
        # A valid parent is strictly BELOW the diacritic or overlapping vertically.
        if py + ph/2 > dy + dh/2:
            dist_x = abs(dcx - pcx)
            # It must align horizontally at least partially
            if dist_x < pw * 1.5 or dist_x < dw * 3:
                dist_y = py - (dy+dh)
                # It must be relatively close vertically
                if dist_y < ph * 1.5 and dist_y < min_dist:
                    min_dist = dist_y
                    best_parent_idx = i
                    
    return best_parent_idx

def split_wide_box(inv_img, box, median_w):
    x, y, w, h = box
    # 'm' and 'w' can be ~1.8-2.0x normal width. If wider, it's a ligature (touching letters)
    if w <= median_w * 2.0:
        return [box]
        
    roi = inv_img[y:y+h, x:x+w]
    proj = np.sum(roi / 255.0, axis=0) # vertical projection
    
    if len(proj) < 10: return [box]
    
    kernel_size = max(5, int(median_w // 4))
    if kernel_size % 2 == 0: kernel_size += 1
    # Smooth signal to ignore local stroke imperfections
    smoothed = cv2.GaussianBlur(proj.reshape(1, -1), (kernel_size, 1), 0).flatten()
    
    inv_smoothed = -smoothed # Valles se vuelven picos
    
    filtered_valleys = []
    for i in range(1, len(inv_smoothed) - 1):
        if inv_smoothed[i] > inv_smoothed[i-1] and inv_smoothed[i] >= inv_smoothed[i+1]:
            v = i
            # Avoid splitting right at the edges
            if v > median_w * 0.4 and v < w - median_w * 0.4:
                # Distance between cuts must be roughly a letter's width
                if not filtered_valleys or (v - filtered_valleys[-1]) > median_w * 0.5:
                    filtered_valleys.append(v)
            
    if not filtered_valleys:
        return [box]
        
    new_boxes = []
    curr_x = x
    for v in filtered_valleys:
        cut_x = x + v
        new_w = cut_x - curr_x
        if new_w > 5:
            new_boxes.append((int(curr_x), int(y), int(new_w), int(h)))
        curr_x = cut_x
    new_boxes.append((int(curr_x), int(y), int(x + w - curr_x), int(h)))
    
    return [b for b in new_boxes if b[2] > 5 and b[3] > 5]

def segment_page(image_path, output_dir):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error loading {image_path}")
        return
        
    _, bin_img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(bin_img)
    
    # 1. Componentes conectados puros (ignorando lineas y filas estancadas)
    contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 2 and h > 2:
            bboxes.append((x, y, w, h))
            
    if not bboxes:
        print(f"Ningun recorte encontrado en {image_path.name}")
        return
        
    areas = [w * h for x, y, w, h in bboxes]
    widths = [w for x, y, w, h in bboxes]
    heights = [h for x, y, w, h in bboxes]
    
    # Usar percentil 75% elimina el ruido pero imponemos unos mínimos biológicos para que no colapse en hojas vacías
    median_area = max(400, np.percentile(areas, 75))
    median_w = max(20, np.percentile(widths, 75))
    median_h = max(25, np.percentile(heights, 75))
    
    # 2. Cortar ligaduras y palabras por valles
    split_boxes = []
    for b in bboxes:
        split_boxes.extend(split_wide_box(inv, b, median_w))
        
    # 3. Asociar tildes y puntos por ray-casting
    skip_indices = set()
    split_boxes.sort(key=lambda b: b[1]) # Sort vertical
    
    for i, box in enumerate(split_boxes):
        if i in skip_indices: continue
        
        if is_diacritic(box, median_area, median_w, median_h):
            parent_idx = find_parent_for_diacritic(box, split_boxes)
            if parent_idx != -1 and parent_idx not in skip_indices:
                pbox = split_boxes[parent_idx]
                
                # Para fusionar, relajamos la restriccion: un signo de diacrito (punto superior) 
                # puede fusionarse con otro diacrito (punto inferior) para formar los "dos puntos" (:)
                x1, y1, w1, h1 = box
                x2, y2, w2, h2 = pbox
                min_x = min(x1, x2)
                max_x = max(x1+w1, x2+w2)
                min_y = min(y1, y2)
                max_y = max(y1+h1, y2+h2)
                merged_box = (min_x, min_y, max_x - min_x, max_y - min_y)
                split_boxes[parent_idx] = merged_box
                skip_indices.add(i)
                continue
    
    final_boxes = []
    for i, box in enumerate(split_boxes):
        if i not in skip_indices:
            # Filtro adicional de polvo tras los cortes (Rebajado a 3x3 para signos de puntuacion)
            if box[2] >= 3 and box[3] >= 3:
                final_boxes.append(box)
            
    line_height = max(10, median_h * 0.8)
    final_boxes.sort(key=lambda b: (int(b[1] / line_height), b[0]))
    
    print(f"Cerebro Cortador extrajo {len(final_boxes)} recortes limpios de {image_path.name}")
    base_name = image_path.stem
    out_path = Path(output_dir) / "unlabeled"
    out_path.mkdir(parents=True, exist_ok=True)
    
    for j, (x, y, w, h) in enumerate(final_boxes):
        pad_x, pad_y = int(w * 0.1), int(h * 0.1)
        x_s, y_s = max(0, x - pad_x), max(0, y - pad_y)
        x_e, y_e = min(inv.shape[1], x + w + pad_x), min(inv.shape[0], y + h + pad_y)
        
        char_img = bin_img[y_s:y_e, x_s:x_e] 
        char_filename = out_path / f"{base_name}_glyph{j:03d}.png"
        cv2.imwrite(str(char_filename), char_img)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Segmentar paginas y grids en letras individuales flotantes")
    parser.add_argument("-i", "--input", required=True, help="Input directory")
    parser.add_argument("-o", "--output", default="data/glyphs", help="Output directory")
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if input_path.is_file():
        segment_page(input_path, args.output)
    elif input_path.is_dir():
        for file in input_path.glob("*_prep.png"):
            segment_page(file, args.output)
