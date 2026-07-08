import cv2
import numpy as np
import sys
import os
from pathlib import Path
import random
import json

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.core.synthesis_engine import SynthesisEngine

class Compositor:
    def __init__(self, engine, profile_path):
        self.engine = engine
        with open(profile_path, 'r') as f:
            self.profile = json.load(f)
            
        self.highlighters = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            self.highlighters.extend(list(Path("assets/highlighter").glob(ext)))
            
        self.tippexes = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            self.tippexes.extend(list(Path("assets/tippex_materials").glob(ext)))
            
        self.ligatures = {}
        try:
            with open("ligatures.json", 'r') as f:
                self.ligatures = json.load(f)
        except Exception as e:
            print(f"No se pudo cargar ligatures.json: {e}")

    def _draw_human_line(self, mask, start_x, end_x, y_pos, thickness=2, color=0):
        curr_x = start_x
        curr_y = y_pos
        while curr_x < end_x:
            step = random.randint(15, 40)
            next_x = min(curr_x + step, end_x)
            next_y = y_pos + random.randint(-2, 2)
            cv2.line(mask, (curr_x, curr_y), (next_x, next_y), color, thickness)
            curr_x = next_x
            curr_y = next_y

    def _draw_ligature(self, page, img_A, x_A, y_A, img_B, x_B, y_B):
        h_A, w_A = img_A.shape
        best_a = None
        for y in range(h_A):
            for x in range(w_A-1, int(w_A*0.4), -1):
                if img_A[y, x] < 128:
                    if best_a is None or x > best_a[1] or (x == best_a[1] and y > best_a[0]):
                        best_a = (y, x)
        if not best_a: return
        pt_A = (x_A + best_a[1], y_A + best_a[0])
        
        h_B, w_B = img_B.shape
        best_b = None
        for y in range(h_B):
            for x in range(0, int(w_B*0.4)):
                if img_B[y, x] < 128:
                    if best_b is None or x < best_b[1] or (x == best_b[1] and y > best_b[0]):
                        best_b = (y, x)
        if not best_b: return
        pt_B = (x_B + best_b[1], y_B + best_b[0])
        
        dist_x = pt_B[0] - pt_A[0]
        if dist_x < 2: return # Ya están conectadas o cruzadas
        
        # Curva de Bézier Cúbica simulando la caída de la muñeca
        ctrl1 = (pt_A[0] + int(dist_x * 0.5), pt_A[1] + random.randint(1, 5))
        ctrl2 = (pt_B[0] - int(dist_x * 0.5), pt_B[1] + random.randint(1, 5))
        
        pts = []
        for t in np.linspace(0, 1, max(10, dist_x * 2)):
            x = (1-t)**3 * pt_A[0] + 3*(1-t)**2*t * ctrl1[0] + 3*(1-t)*t**2 * ctrl2[0] + t**3 * pt_B[0]
            y = (1-t)**3 * pt_A[1] + 3*(1-t)**2*t * ctrl1[1] + 3*(1-t)*t**2 * ctrl2[1] + t**3 * pt_B[1]
            pts.append([int(x), int(y)])
            
        pts = np.array(pts, np.int32).reshape((-1, 1, 2))
        
        thickness = random.randint(2, 3)
        temp_mask = np.ones_like(page) * 255
        cv2.polylines(temp_mask, [pts], isClosed=False, color=0, thickness=thickness, lineType=cv2.LINE_AA)
        temp_mask = cv2.GaussianBlur(temp_mask, (3, 3), 0)
        
        min_x = max(0, min(pt_A[0], pt_B[0], ctrl1[0], ctrl2[0]) - 5)
        max_x = min(page.shape[1], max(pt_A[0], pt_B[0], ctrl1[0], ctrl2[0]) + 5)
        min_y = max(0, min(pt_A[1], pt_B[1], ctrl1[1], ctrl2[1]) - 5)
        max_y = min(page.shape[0], max(pt_A[1], pt_B[1], ctrl1[1], ctrl2[1]) + 5)
        
        if min_y < max_y and min_x < max_x:
            roi_page = page[min_y:max_y, min_x:max_x]
            roi_temp = temp_mask[min_y:max_y, min_x:max_x]
            page[min_y:max_y, min_x:max_x] = np.minimum(roi_page, roi_temp)

    def _flush_effect(self, effect_type, start_x, end_x, y_pos, page, h_page, t_page, height, width):
        if end_x <= start_x: return
        if effect_type == 'underline':
            offset_y = y_pos + int(self.profile['x_height'] * 0.35) + random.randint(2, 5)
            self._draw_human_line(page, start_x, end_x, offset_y, thickness=random.randint(2,4))
        elif effect_type == 'highlight':
            if self.highlighters:
                h_img = cv2.imread(str(random.choice(self.highlighters)), cv2.IMREAD_GRAYSCALE)
                if h_img is not None:
                    box_w = end_x - start_x
                    box_h = int(self.profile['x_height'] * 1.8)
                    box_y = y_pos - int(self.profile['x_height'] * 1.2)
                    h_resized = cv2.resize(h_img, (max(1, box_w), box_h), interpolation=cv2.INTER_AREA)
                    y1, y2 = max(0, box_y), min(height, box_y + box_h)
                    x1, x2 = max(0, start_x), min(width, end_x)
                    if y2 > y1 and x2 > x1:
                        h_roi = h_resized[0:(y2-y1), 0:(x2-x1)]
                        h_page[y1:y2, x1:x2] = np.maximum(h_page[y1:y2, x1:x2], h_roi)
            else:
                self._draw_human_line(h_page, start_x, end_x, y_pos - int(self.profile['x_height']*0.5), thickness=int(self.profile['x_height']*1.2), color=255)
        elif effect_type == 'tippex':
            t_img = None
            if self.tippexes:
                t_img = cv2.imread(str(random.choice(self.tippexes)), cv2.IMREAD_COLOR)
                
            box_w = end_x - start_x
            box_h = int(self.profile['x_height'] * 2.1)
            box_y = y_pos - int(self.profile['x_height'] * 1.5)
            
            y1, y2 = max(0, box_y), min(height, box_y + box_h)
            x1, x2 = max(0, start_x), min(width, end_x)
            
            if y2 > y1 and x2 > x1:
                # 1. Crear máscara algorítmica con bordes rasgados orgánicos
                tape_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                pts = []
                # Borde superior (arriba) - Casi recto (cinta de fábrica), a veces se desvía 1px
                y_val = random.randint(0, 1)
                for x_p in range(0, tape_mask.shape[1], 10):
                    if random.random() < 0.15: # 15% de cambiar 1 pixel
                        y_val += random.choice([-1, 1])
                    y_val = max(0, min(3, y_val)) # muy poca variación total
                    pts.append([x_p, y_val])
                pts.append([tape_mask.shape[1], y_val])
                
                # Borde derecho - Rasgado / Roto por el usuario
                x_val = 0
                for y_p in range(0, tape_mask.shape[0], 4):
                    if random.random() < 0.4: x_val += random.choice([-2, -1, 1, 2, 3])
                    else: x_val += random.choice([-1, 0, 1])
                    x_val = max(0, min(10, x_val))
                    pts.append([tape_mask.shape[1] - x_val, y_p])
                pts.append([tape_mask.shape[1] - x_val, tape_mask.shape[0]])
                
                # Borde inferior (abajo) - Casi recto
                y_val = random.randint(0, 1)
                for x_p in range(tape_mask.shape[1], 0, -10):
                    if random.random() < 0.15:
                        y_val += random.choice([-1, 1])
                    y_val = max(0, min(3, y_val))
                    pts.append([x_p, tape_mask.shape[0] - y_val])
                pts.append([0, tape_mask.shape[0] - y_val])
                
                # Borde izquierdo - Rasgado / Roto
                x_val = 0
                for y_p in range(tape_mask.shape[0], 0, -4):
                    if random.random() < 0.4: x_val += random.choice([-2, -1, 1, 2, 3])
                    else: x_val += random.choice([-1, 0, 1])
                    x_val = max(0, min(10, x_val))
                    pts.append([x_val, y_p])
                pts.append([x_val, 0])
                
                pts = np.array(pts, np.int32)
                # LINE_AA para quitar el pixelado (efecto escalera) en la máscara
                cv2.fillPoly(tape_mask, [pts], 255, lineType=cv2.LINE_AA)
                
                # Suavizado ligeramente mayor para eliminar la sensación de píxeles duros
                tape_mask = cv2.GaussianBlur(tape_mask, (5, 5), 0)
                
                if t_img is not None:
                    # 2. Rellenar con patrón infinito de la textura fotográfica real
                    th, tw = t_img.shape[:2]
                    tiled = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
                    for ty in range(0, y2 - y1, th):
                        for tx in range(0, x2 - x1, tw):
                            patch_h = min(th, (y2 - y1) - ty)
                            patch_w = min(tw, (x2 - x1) - tx)
                            tiled[ty:ty+patch_h, tx:tx+patch_w] = t_img[0:patch_h, 0:patch_w]
                            
                    # 3. Estampar en el t_page
                    mask_bool = tape_mask > 0
                    for c in range(3):
                        # Evitar doble premultiplicación: asignamos el color puro de la textura 
                        # en el canal BGR, y dejamos que el canal alfa maneje la mezcla más tarde.
                        t_page[y1:y2, x1:x2, c][mask_bool] = tiled[:, :, c][mask_bool]
                    t_page[y1:y2, x1:x2, 3] = np.maximum(t_page[y1:y2, x1:x2, 3], tape_mask)
                else:
                    # Fallback Sintético mejorado con el mismo borde rasgado
                    mask_bool = tape_mask > 0
                    chalk_color = (250, 248, 240)
                    for c in range(3):
                        t_page[y1:y2, x1:x2, c][mask_bool] = chalk_color[c]
                    t_page[y1:y2, x1:x2, 3] = np.maximum(t_page[y1:y2, x1:x2, 3], tape_mask)

    def compose_document(self, text, width=2480, height=3508, line_height=None, 
                         margin_left=450, margin_right=150, margin_top=250, margin_bottom=250,
                         interlineado_mult=4.0):
        """Standard A4 at 300 DPI is approx 2480x3508.
        Devuelve tuplas (pages, highlight_pages, tippex_pages) list."""
        if line_height is None:
            line_height = int(self.profile['x_height'] * interlineado_mult)
            
        pages = []
        highlight_pages = []
        tippex_pages = []
        page = np.ones((height, width), dtype=np.uint8) * 255
        h_page = np.zeros((height, width), dtype=np.uint8) # Black mask for highlighter
        t_page = np.zeros((height, width, 4), dtype=np.uint8) # RGBA mask for tippex
        
        # Iniciar la deriva biológica del margen izquierdo (Random Walk)
        margin_drift = 0
        # Inclinación base de la línea general (para que no sean puramente paralelas)
        line_slope = random.uniform(-0.010, 0.010)
        
        curr_y = margin_top
        curr_x = margin_left + margin_drift
        max_width = width - margin_left - margin_right
        
        # Initial baseline
        target_y = curr_y + int(self.profile['x_height'] * 2)
        
        paragraphs = text.split('\n')
        
        is_underlining = False
        is_highlighting = False
        is_tippexing = False
        
        ul_start = None
        hl_start = None
        tp_start = None
        
        for paragraph in paragraphs:
            if not paragraph.strip():
                curr_y += line_height
                target_y += line_height
                margin_drift += random.randint(-8, 8)
                margin_drift = max(-25, min(25, margin_drift))
                line_slope = random.uniform(-0.008, 0.015)
                
                if curr_y + line_height > height - margin_bottom:
                    pages.append(page)
                    highlight_pages.append(h_page)
                    tippex_pages.append(t_page)
                    page = np.ones((height, width), dtype=np.uint8) * 255
                    h_page = np.zeros((height, width), dtype=np.uint8)
                    t_page = np.zeros((height, width, 4), dtype=np.uint8)
                    margin_drift = 0
                    line_slope = random.uniform(-0.010, 0.010)
                    curr_y = margin_top
                    target_y = curr_y + int(self.profile['x_height'] * 2)
                continue
                
            words = paragraph.split(' ')
            for word in words:
                if not word: continue
                
                ends_underlining = False
                ends_highlighting = False
                ends_tippexing = False
                
                if word.startswith('_'):
                    is_underlining = True
                    word = word[1:]
                if word.startswith('*'):
                    is_highlighting = True
                    word = word[1:]
                if word.startswith('~'):
                    is_tippexing = True
                    word = word[1:]
                    
                if word.endswith('_'):
                    ends_underlining = True
                    word = word[:-1]
                if word.endswith('*'):
                    ends_highlighting = True
                    word = word[:-1]
                if word.endswith('~'):
                    ends_tippexing = True
                    word = word[:-1]
                    
                if not word:
                    if ends_underlining: is_underlining = False
                    if ends_highlighting: is_highlighting = False
                    if ends_tippexing: is_tippexing = False
                    continue
                    
                word_imgs = self.engine.synthesize_word(word)
                
                word_w = sum(img.shape[1] - random.randint(2, 6) for img in word_imgs)
                
                # LINE WRAP LOGIC
                if curr_x + word_w > margin_left + max_width:
                    # Flush pending effects because line is ending!
                    if is_underlining and ul_start is not None:
                        self._flush_effect('underline', ul_start, curr_x, target_y, page, h_page, t_page, height, width)
                        ul_start = margin_left + margin_drift + random.randint(-10, 10) # start of next line
                    if is_highlighting and hl_start is not None:
                        self._flush_effect('highlight', hl_start, curr_x, target_y, page, h_page, t_page, height, width)
                        hl_start = margin_left + margin_drift + random.randint(-10, 10)
                    if is_tippexing and tp_start is not None:
                        self._flush_effect('tippex', tp_start, curr_x, target_y, page, h_page, t_page, height, width)
                        tp_start = margin_left + margin_drift + random.randint(-10, 10)
                        
                    margin_drift += random.randint(-10, 10)
                    margin_drift = max(-30, min(30, margin_drift))
                    line_slope = random.uniform(-0.010, 0.012)
                    
                    curr_x = margin_left + margin_drift
                    curr_y += line_height
                    target_y += line_height
                    
                if curr_y + line_height > height - margin_bottom:
                    pages.append(page)
                    highlight_pages.append(h_page)
                    tippex_pages.append(t_page)
                    page = np.ones((height, width), dtype=np.uint8) * 255
                    h_page = np.zeros((height, width), dtype=np.uint8)
                    t_page = np.zeros((height, width, 4), dtype=np.uint8)
                    margin_drift = 0
                    curr_y = margin_top
                    curr_x = margin_left + margin_drift
                    target_y = curr_y + int(self.profile['x_height'] * 2)
                    
                word_start_x = curr_x
                
                # Initialize effect starts if they just became active
                if is_underlining and ul_start is None: ul_start = word_start_x
                if is_highlighting and hl_start is None: hl_start = word_start_x - 5
                if is_tippexing and tp_start is None: tp_start = word_start_x - 10
                
                prev_char = None
                prev_img = None
                prev_x = 0
                prev_y = 0
                
                for char, img in zip(word, word_imgs):
                    h, w = img.shape
                    jitter = random.randint(-2, 2)
                    drift = int(np.sin(curr_x / 500) * 5)
                    slope_offset = int((curr_x - margin_left) * line_slope)
                    
                    descender_offset = 0
                    if char.lower() in ['g', 'j', 'p', 'q', 'y', '¿', '¡']:
                        descender_offset = int(h * 0.22)
                        
                    if char in ['.', ',', '_']:
                        y_pos = target_y - h + jitter + drift + slope_offset
                    elif char in ["'", '"', '`', '^', '°']:
                        y_pos = curr_y + jitter + drift + slope_offset
                    elif char in ['-', '<', '>', '~']:
                        y_pos = target_y - h - int(self.profile['x_height'] * 0.4) + jitter + drift + slope_offset
                    elif char.isupper():
                        y_pos = target_y - h - int(self.profile['x_height'] * 0.15) + jitter + drift + slope_offset
                    else:
                        y_pos = target_y - h + jitter + drift + slope_offset + descender_offset
                    
                    if y_pos < 0 or y_pos + h >= page.shape[0]: continue
                    if curr_x + w >= page.shape[1]: break
                    
                    # Separación PRE-letra para signos de cierre o puntuación (evita pisar la letra anterior)
                    if char in ['.', ',', ':', ';', '!', '?', ')', ']', '}', "'", '"']:
                        curr_x += random.randint(5, 10)
                        
                    # Lógica de Ligadura (Unión de rabitos dinámicos)
                    if prev_char and char:
                        if prev_char.islower() and char.islower():
                            accents_map = {'á':'a', 'é':'e', 'í':'i', 'ó':'o', 'ú':'u', 'ü':'u'}
                            p_base = accents_map.get(prev_char, prev_char)
                            c_base = accents_map.get(char, char)
                            
                            if p_base in self.ligatures and c_base in self.ligatures[p_base]:
                                self._draw_ligature(page, prev_img, prev_x, prev_y, img, curr_x, y_pos)
                        
                    roi = page[y_pos:y_pos+h, curr_x:curr_x+w]
                    page[y_pos:y_pos+h, curr_x:curr_x+w] = np.minimum(roi, img)
                    
                    prev_char = char
                    prev_img = img
                    prev_x = curr_x
                    prev_y = y_pos
                    
                    # Kerning y espaciado POST-letra
                    if char in ['¿', '¡', '(', '[', '{']:
                        # Separación para signos de apertura (evita que la siguiente letra los pise)
                        curr_x += w + random.randint(4, 8)
                    elif char in ['.', ',', ':', ';', '!', '?', ')', ']', '}', "'", '"']:
                        # Los signos de puntuación no deben fusionarse mucho con lo que sigue
                        curr_x += w + random.randint(2, 6)
                    else:
                        # Espaciado normal entre letras: limitamos la varianza máxima para que no se amontonen (ej. media 6, max 9)
                        overlap = random.randint(4, 9)
                        overlap = min(overlap, int(w * 0.25)) # Nunca solapar más del 25% de la letra
                        curr_x += w - overlap
                    
                word_end_x = curr_x
                space_width = random.randint(30, 70)
                
                curr_x += space_width
                
                # Flush effects if they just ended!
                if ends_underlining:
                    self._flush_effect('underline', ul_start, word_end_x, target_y, page, h_page, t_page, height, width)
                    ul_start = None
                    is_underlining = False
                if ends_highlighting:
                    self._flush_effect('highlight', hl_start, word_end_x + 5, target_y, page, h_page, t_page, height, width)
                    hl_start = None
                    is_highlighting = False
                if ends_tippexing:
                    self._flush_effect('tippex', tp_start, word_end_x + 10, target_y, page, h_page, t_page, height, width)
                    tp_start = None
                    is_tippexing = False
                
            margin_drift += random.randint(-8, 8)
            margin_drift = max(-25, min(25, margin_drift))
            
            curr_x = margin_left + margin_drift
            curr_y += line_height
            target_y += line_height
            
            if curr_y + line_height > height - margin_bottom:
                pages.append(page)
                highlight_pages.append(h_page)
                tippex_pages.append(t_page)
                page = np.ones((height, width), dtype=np.uint8) * 255
                h_page = np.zeros((height, width), dtype=np.uint8)
                t_page = np.zeros((height, width, 4), dtype=np.uint8)
                margin_drift = 0
                curr_y = margin_top
                target_y = curr_y + int(self.profile['x_height'] * 2)
                
        if page.min() < 255 or not pages:
            pages.append(page)
            highlight_pages.append(h_page)
            tippex_pages.append(t_page)
            
        return pages, highlight_pages, tippex_pages

import json
if __name__ == "__main__":
    from src.core.synthesis_engine import SynthesisEngine
    
    engine = SynthesisEngine("data/glyphs/classified", "data/style_profile.json")
    comp = Compositor(engine, "data/style_profile.json")
    
    test_text = """Hola Diego, 
    Este es un mensaje de prueba sintetizado con tu propia letra.
    Hemos capturado tu ADN caligrafico:
    - Inclinacion
    - Altura de 'x'
    - Grosor de trazo
    
    El sistema utiliza fragmentos reales de tus apuntes para 
    asegurar el maximo realismo posible. 
    Espero que te guste el resultado!"""
    
    page = comp.compose_page(test_text)
    cv2.imwrite("data/synthesis_result.png", page)
    print("Full page synthesis saved to data/synthesis_result.png")
