import cv2
import sys
import os
from pathlib import Path
import json
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from src.core.synthesis_engine import SynthesisEngine
from src.core.compositor import Compositor
from src.core.post_processor import PostProcessor

def main():
    print("--- ANTIGRAVITY: Escritor Digital ---")
    
    # Paths & Configuration
    glyphs_dir = "data/glyphs/classified"
    profile_path = "data/style_profile.json"
    input_text_path = "entrada.txt"
    
    # --- CALIBRACIÓN DE MÁRGENES (en píxeles, para un A4 a 300DPI) ---
    # Sube el margen izquierdo para saltarte los agujeros y la línea roja de tus libretas
    MARGEN_IZQ = 400 
    MARGEN_DER = 150
    MARGEN_ARRIBA = 112
    MARGEN_ABAJO = 75
    
    # --- CALIBRACIÓN BIOLÓGICA ---
    INTERLINEADO_MULT = 2.0 # Era 4.0, lo reducimos a la mitad para líneas más juntas
    
    if not os.path.exists(profile_path):
        print("Error: No se encuentra el perfil de estilo. ¿Has clasificado las letras?")
        return

    # Load text
    if os.path.exists(input_text_path):
        with open(input_text_path, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        text = "Escribe lo que quieras en el archivo entrada.txt y vuelve a ejecutarme."
        with open(input_text_path, 'w', encoding='utf-8') as f:
            f.write(text)

    print("Sintetizando escritura...")
    engine = SynthesisEngine(glyphs_dir, profile_path)
    comp = Compositor(engine, profile_path)
    
    # Compose
    masks, h_masks, t_masks = comp.compose_document(
        text, 
        margin_left=MARGEN_IZQ, margin_right=MARGEN_DER, 
        margin_top=MARGEN_ARRIBA, margin_bottom=MARGEN_ABAJO,
        interlineado_mult=INTERLINEADO_MULT
    )
    
    # Create history folder
    hist_dir = Path("data/pruebas_historial")
    hist_dir.mkdir(parents=True, exist_ok=True)
    
    # Buscador Inteligente de Fondos por Caras
    anversos = list(Path("assets/fondos_papel/anverso").glob("*.*"))
    reversos = list(Path("assets/fondos_papel/reverso").glob("*.*"))
    
    # Para retrocompatibilidad si metieron todo suelto
    papeles_sueltos = list(Path("assets/fondos_papel").glob("*.*"))
    # filter out directories
    papeles_sueltos = [p for p in papeles_sueltos if p.is_file()]
    
    import random
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Post-process cada página generada
    for i, (mask, h_mask, t_mask) in enumerate(zip(masks, h_masks, t_masks)):
        page_num = i + 1
        print(f"\n--- Procesando Página {page_num}/{len(masks)} ---")
        
        # Lógica de asignación de fondos
        fondo_elegido = None
        if page_num % 2 != 0: # Impar -> Anverso
            if anversos: fondo_elegido = random.choice(anversos)
        else: # Par -> Reverso
            if reversos: fondo_elegido = random.choice(reversos)
            
        # Fallback a sueltos si no están organizados
        if not fondo_elegido and papeles_sueltos:
            fondo_elegido = random.choice(papeles_sueltos)
            
        paper_img = None
        if fondo_elegido:
            paper_img = cv2.imread(str(fondo_elegido))
            pp = PostProcessor(background_path=str(fondo_elegido))
            print(f"Lienzo físico montado: {fondo_elegido.name}")
        else:
            pp = PostProcessor()
            print("Lienzo sintético montado.")

        print("Aplicando realismo (química de tinta y texturas)...")
        wet_ink = pp.apply_ink_effect(mask)
        
        # --- APLICAR TIPP-EX AL PAPEL (ANTES DE LA TINTA) ---
        if t_mask is not None and t_mask.shape[2] == 4 and t_mask[:, :, 3].max() > 0:
            print("Aplicando cinta correctora Tipp-Ex...")
            h, w = wet_ink.shape
            if paper_img is None:
                paper_img = np.ones((h, w, 3), dtype=np.uint8) * 240
                paper_noise = np.random.randint(-12, 12, paper_img.shape, dtype=np.int16)
                paper_img = np.clip(paper_img + paper_noise, 0, 255).astype(np.uint8)
                vetas = np.random.randint(-5, 5, (h, 1, 3), dtype=np.int16)
                vetas = cv2.resize(vetas, (w, h), interpolation=cv2.INTER_LINEAR)
                paper_img = np.clip(paper_img + vetas, 0, 255).astype(np.uint8)
            else:
                paper_img = cv2.resize(paper_img, (w, h))

            t_color = t_mask[:, :, :3].astype(float)
            
            # El alfa ya viene perfectamente suavizado (anti-aliasing) desde el compositor
            alpha_t = t_mask[:, :, 3].astype(float) / 255.0
            
            # --- TÉCNICA 3D REVISADA: Grosor Irregular ---
            # 1. Variación de grosor (ruido de baja frecuencia) en el cuerpo del yeso
            h_t, w_t = t_color.shape[:2]
            thickness_noise = np.random.normal(loc=1.0, scale=0.04, size=(max(1, h_t//15), max(1, w_t//15)))
            thickness_noise = cv2.resize(thickness_noise, (w_t, h_t), interpolation=cv2.INTER_CUBIC)
            for c in range(3):
                t_color[:,:,c] = np.clip(t_color[:,:,c] * thickness_noise, 0, 255)
            
            for c in range(3):
                paper_img[:,:,c] = paper_img[:,:,c] * (1 - alpha_t) + t_color[:,:,c] * alpha_t
            paper_img = paper_img.astype(np.uint8)
            
        final = pp.composite_on_paper(wet_ink, paper_img=paper_img)
        
        # --- APLICAR MARCADOR FLUORESCENTE SINTÉTICO ---
        if h_mask is not None and h_mask.max() > 0:
            print("Pintando subrayador amarillo flúor...")
            # Amarilo fosforescente = BGR(0, 240, 255)
            yellow = np.array([0, 240, 255], dtype=np.uint8)
            yellow_layer = np.full_like(final, yellow)
            alpha_h = cv2.GaussianBlur(h_mask.astype(float) / 255.0, (15, 15), 0)
            
            # Mezcla Multiply
            multiplied = cv2.multiply(final.astype(float)/255.0, yellow_layer.astype(float)/255.0) * 255.0
            
            for c in range(3):
                final[:,:,c] = final[:,:,c] * (1 - alpha_h) + multiplied[:,:,c] * alpha_h
            final = final.astype(np.uint8)
        
        # Save Final
        output_name = f"resultado_pagina_{page_num}.png"
        out_path = Path("data") / output_name
        cv2.imwrite(str(out_path), final)
        
        # Save History Backup
        hist_path = hist_dir / f"prueba_{timestamp}_pag_{page_num}.png"
        cv2.imwrite(str(hist_path), final)
        
        print(f"Página {page_num} generada en: {out_path}")
        if page_num == 1:
            primer_out = out_path

    print("\n¡Éxito! Generación multipágina completada.")
    print("Abriendo la primera página del resultado...")
    if 'primer_out' in locals():
        os.startfile(os.path.abspath(primer_out))

if __name__ == "__main__":
    main()
