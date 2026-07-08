import cv2
import numpy as np
import random
from pathlib import Path

class PostProcessor:
    def __init__(self, background_path=None):
        self.background_path = background_path

    def apply_ink_effect(self, text_mask):
        """Simula la absorción capilar, variación de presión (micro-opacidad) y accidentes biológicos."""
        # 0. Invertir máscara original -> Ahora Tinta es 255.
        inv_mask = cv2.bitwise_not(text_mask)
        
        # --- ACCIDENTES: Derroches de tinta (Splatters) ---
        # Eliminados a petición del usuario.
        ink_coords = np.column_stack(np.where(inv_mask > 0))
        
        # 1. Antialiasing Fotográfico y Supersampling del contorno Binario
        mask_f = inv_mask.astype(np.float32) / 255.0
        
        # Desenfoque leve para destruir la malla de cuadrados de los píxeles
        mask_f = cv2.GaussianBlur(mask_f, (3, 3), 0.8)
        mask_f = np.power(mask_f, 0.85)
        
        # --- ACCIDENTES: Arrastre de mano (Smears / Motion Blur) ---
        if len(ink_coords) > 100: # 100% de probabilidad
            num_smears = random.randint(1, 3) # Entre 1 y 3 arrastres bestias por hoja
            for _ in range(num_smears):
                idx = random.randint(0, len(ink_coords) - 1)
                y, x = ink_coords[idx]
                roi_y1 = max(0, y - 80)
                roi_y2 = min(mask_f.shape[0], y + 80)
                roi_x1 = max(0, x - 30)
                roi_x2 = min(mask_f.shape[1], x + 350) # Arrastre hacia la derecha súper largo
                
                if roi_y2 > roi_y1 and roi_x2 > roi_x1:
                    roi = mask_f[roi_y1:roi_y2, roi_x1:roi_x2].copy()
                    kernel_size = random.randint(80, 150) # Trazos de arrastre muy anchos
                    kernel_motion = np.zeros((kernel_size, kernel_size))
                    # Fuerte inclinacion descendente en el arrastre
                    cv2.line(kernel_motion, (0, kernel_size//2), (kernel_size-1, kernel_size//2 + random.randint(0, 15)), 1, thickness=1)
                    kernel_motion = kernel_motion / np.sum(kernel_motion)
                    
                    smear = cv2.filter2D(roi, -1, kernel_motion)
                    
                    # Generar una máscara de desvanecimiento (feather) para que el borrón no termine en una línea recta (forma de caja)
                    h_roi, w_roi = smear.shape
                    feather = np.zeros((h_roi, w_roi), dtype=np.float32)
                    pad_y = min(h_roi // 4, 40)
                    pad_x = min(w_roi // 4, 40)
                    if pad_y > 0 and pad_x > 0:
                        feather[pad_y:-pad_y, pad_x:-pad_x] = 1.0
                        # Desenfocamos agresivamente el cuadrado blanco para crear un gradiente radial perfecto
                        feather = cv2.GaussianBlur(feather, (pad_x*2+1, pad_y*2+1), 0)
                    else:
                        feather += 1.0

                    # Aumentamos la opacidad bestialmente a [0.40 - 0.85] y la multiplicamos por el desvanecimiento
                    mask_f[roi_y1:roi_y2, roi_x1:roi_x2] = np.maximum(
                        mask_f[roi_y1:roi_y2, roi_x1:roi_x2], 
                        smear * feather * random.uniform(0.40, 0.85)
                    )        
        # Generar un campo de ruido Gaussiano de baja frecuencia (simulando los trazos fuertes/debiles de la muñeca)
        noise_shape = (text_mask.shape[0] // 4, text_mask.shape[1] // 4)
        noise = np.random.normal(loc=0.85, scale=0.15, size=noise_shape)
        # Limitar la opacidad real entre 0.3 y 1.0 (nunca desaparece del todo la tinta)
        noise = np.clip(noise, 0.3, 1.0) 
        # Escalar el ruido al tamaño de la máscara
        noise_scaled = cv2.resize(noise, (text_mask.shape[1], text_mask.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        # Aplicar el mapa de opacidad al contorno binario de la tinta
        pressure_mask_f = mask_f * noise_scaled
        
        # 2. Sangrado Morfológico (Bleeding Lineal)
        # La tinta es líquida y se difumina minúsculamente hacia afuera por el papel
        kernel_bleed = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        # Dilatamos debilmente
        dilated_f = cv2.dilate(pressure_mask_f, kernel_bleed, iterations=1)
        # Suavizado Gaussiano pesado en los bordes para imitar el papel mojado
        bleed_f = cv2.GaussianBlur(dilated_f, (5, 5), 0.8)
        
        # Reforzar el núcleo del trazo dejándolo sólido para que se lea (mezclamos original con sangrado)
        wet_ink_f = cv2.addWeighted(pressure_mask_f, 0.6, bleed_f, 0.4, 0)
        
        return wet_ink_f # Retorna una mascara en escala float [0.0 - 1.0] la tinta es blanca, fondo negro

    def composite_on_paper(self, wet_ink_mask_f, paper_img=None):
        """Aplica modo 'Multiplicar' de la tinta húmeda sobre un lienzo orgánico (folios arrugados o texturizados)"""
        if paper_img is None and self.background_path and Path(self.background_path).exists():
            paper_img = cv2.imread(str(self.background_path))
            
        if paper_img is None:
            # Si el usuario no tiene fondo físico ('paper_texture.jpg'), fabricamos algorítmicamente uno:
            h, w = wet_ink_mask_f.shape
            paper_img = np.ones((h, w, 3), dtype=np.uint8) * 240 # Gris hueso super claro
            
            # Ruido gausiano general (porosidad del papiro)
            paper_noise = np.random.randint(-12, 12, paper_img.shape, dtype=np.int16)
            paper_img = np.clip(paper_img + paper_noise, 0, 255).astype(np.uint8)
            
            # Vetas horizontales sutiles
            vetas = np.random.randint(-5, 5, (h, 1, 3), dtype=np.int16)
            vetas = cv2.resize(vetas, (w, h), interpolation=cv2.INTER_LINEAR)
            paper_img = np.clip(paper_img + vetas, 0, 255).astype(np.uint8)

        # 1. Asegurar misma arquitectura dimensional
        h, w = wet_ink_mask_f.shape
        paper_resized = cv2.resize(paper_img, (w, h))
        
        # 2. Convertir el color BGR de la Tinta Humeda
        # Color "Azul Bic" calibrado: más vibrante y menos oscuro
        tinta_bgr = np.array([185, 75, 45], dtype=np.float32) 
        
        # Preparar matrices para algebra
        paper_f = paper_resized.astype(np.float32)
        # Expandimos mascara a 3 canales
        mask_3ch = np.stack((wet_ink_mask_f,)*3, axis=-1)
        
        # 3. MODO DE FUSION: MULTIPLY BLENDING (ABSORCIÓN DEL PAPEL)
        # La tinta oscura se multiplica por el brillo y texturas del papel base, para no asfixiar el poro del folio
        # Result = Papel * (1 - Alpha) + (Papel * (Tinta / 255)) * Alpha
        
        tinta_norm = tinta_bgr / 255.0
        # Color final de la tinta mojada tras reaccionar con el lienzo de celulosa
        papel_tintado = paper_f * tinta_norm
        
        # Composición física de mezcla Alpha:
        blended_f = paper_f * (1.0 - mask_3ch) + papel_tintado * mask_3ch
        
        return np.clip(blended_f, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    # Test on existing result
    mask = cv2.imread("data/synthesis_result.png", cv2.IMREAD_GRAYSCALE)
    if mask is not None:
        pp = PostProcessor()
        final = pp.composite_on_paper(mask)
        cv2.imwrite("data/final_synthesis.png", final)
        print("Final polished synthesis saved to data/final_synthesis.png")
