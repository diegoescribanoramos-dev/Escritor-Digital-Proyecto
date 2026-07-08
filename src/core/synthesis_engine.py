import cv2
import numpy as np
import random
from pathlib import Path
import json

class SynthesisEngine:
    def __init__(self, glyphs_dir, profile_path):
        self.glyphs_dir = Path(glyphs_dir)
        with open(profile_path, 'r') as f:
            self.profile = json.load(f)
        
        self.pool = self._load_pool()

    def _load_pool(self):
        pool = {}
        for char_dir in self.glyphs_dir.iterdir():
            if char_dir.is_dir() and char_dir.name.startswith("char_"):
                try:
                    char_code = int(char_dir.name.split("_")[1])
                    char = chr(char_code)
                except ValueError:
                    continue
                    
                images = list(char_dir.glob("*.png"))
                if images:
                    pool[char] = images
        return pool

    def _apply_perturbations(self, img, is_upper=False):
        # 1. Random Scale: Incremento general del 8% y extra para mayúsculas
        if is_upper:
            s = random.uniform(1.15, 1.25)
        else:
            s = random.uniform(1.05, 1.13)
            
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_CUBIC)
        
        # 2. Random Rotation (+/- 2 degrees)
        angle = random.uniform(-2, 2)
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        # Interpolacion mejorada para no pixelar el trazo inclinado
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
        
        # Sin distorsion elástica (el papel no es de gotelé)
        return img

    def synthesize_word(self, word):
        word_glyphs = []
        for char in word:
            # Fallback to lowercase if uppercase not found
            char_key = char
            if char.isupper() and char_key not in self.pool:
                char_key = char.lower()
                
            if char_key in self.pool:
                # Pick random instance
                img_path = random.choice(self.pool[char_key])
                # Usa imdecode para soportar rutas con tildes o 'ñ' en Windows sin que OpenCV pise la memoria C++
                img_array = np.fromfile(str(img_path), dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
                
                # 0. Vector-like Smoothing (Fusión de Escalones Extrema)
                # Escalar x5 para microscopía, manteniendo escalones crudos
                img_up = cv2.resize(img, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
                # Difuminado colosal para derretir por completo vértices
                img_up = cv2.GaussianBlur(img_up, (15, 15), 0)
                # Re-binarización desplazada. Bajamos de 70 a 60 para ailar al máximo el núcleo
                # y conseguir ese efecto de bolígrafo Bic ultra-fino.
                _, img_up = cv2.threshold(img_up, 60, 255, cv2.THRESH_BINARY)
                # 0.5. Micro-desenfoque PRE-reducción para generar grises perfectos sub-píxel
                img_up = cv2.GaussianBlur(img_up, (7, 7), 0)
                # Reducción fotográfica interpolada
                img = cv2.resize(img_up, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
                
                # Perturb
                img = self._apply_perturbations(img, is_upper=char.isupper())
                
                # If it's 'i' or 'j', we might need to add a dot if it's missing
                if (char_key == 'i' or char_key == 'j') and img.shape[0] < self.profile['x_height'] * 1.2:
                    dot_y = int(self.profile['x_height'] * 0.3)
                    new_h = img.shape[0] + dot_y + 10
                    canvas = np.ones((new_h, img.shape[1]), dtype=np.uint8) * 255
                    canvas[dot_y+10:, :] = img
                    cv2.circle(canvas, (img.shape[1]//2, 5), random.randint(2,3), 0, -1)
                    img = canvas
                
                word_glyphs.append(img)
            else:
                # Placeholder for unknown chars (like spaces or punctuation if missing)
                if char != ' ':
                    h = int(self.profile['x_height'])
                    word_glyphs.append(np.ones((h, h//2), dtype=np.uint8) * 255)
        
        return word_glyphs

if __name__ == "__main__":
    # Test
    engine = SynthesisEngine("data/glyphs/classified", "data/style_profile.json")
    word_imgs = engine.synthesize_word("antigravity")
    
    # Save a preview
    if word_imgs:
        max_h = max(i.shape[0] for i in word_imgs)
        total_w = sum(i.shape[1] for i in word_imgs) + (len(word_imgs)-1)*2
        canvas = np.ones((max_h + 20, total_w + 20), dtype=np.uint8) * 255
        
        curr_x = 10
        for img in word_imgs:
            h, w = img.shape
            y_off = (max_h - h) // 2 + 10
            canvas[y_off:y_off+h, curr_x:curr_x+w] = img
            curr_x += w + 2
            
        cv2.imwrite("data/debug_synthesis.png", canvas)
        print("Synthesis test saved to data/debug_synthesis.png")
