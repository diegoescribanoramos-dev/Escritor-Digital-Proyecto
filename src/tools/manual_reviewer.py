import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import os
from pathlib import Path
import shutil

class GlyphReviewer:
    def __init__(self, root, input_dir, output_dir):
        self.root = root
        self.root.title("Handwriting Style Extractor - Manual Reviewer")
        
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.glyph_paths = sorted(list(self.input_dir.glob("*.png")))
        self.current_index = 0
        
        # UI Elements
        self.image_label = tk.Label(root)
        self.image_label.pack(pady=20)
        
        self.info_label = tk.Label(root, text="")
        self.info_label.pack()
        
        self.entry_label = tk.Label(root, text="Keys: [a-z] to classify | [Space] skip 1 | [Right] skip 10 | [Ctrl+Right] skip 100 | [Delete] discard")
        self.entry_label.pack()
        
        # Add buttons for Spanish special characters to avoid dead-key OS issues
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)
        
        spanish_chars = ['á', 'é', 'í', 'ó', 'ú', 'ñ']
        for c in spanish_chars:
            btn = tk.Button(btn_frame, text=c, font=("Arial", 16, "bold"), 
                            command=lambda char=c: self.classify_char(char))
            btn.pack(side=tk.LEFT, padx=5)

        btn_frame_up = tk.Frame(root)
        btn_frame_up.pack(pady=5)
        for c in [x.upper() for x in spanish_chars]:
            btn = tk.Button(btn_frame_up, text=c, font=("Arial", 12), 
                            command=lambda char=c: self.classify_char(char))
            btn.pack(side=tk.LEFT, padx=5)
            
        punct_frame = tk.Frame(root)
        punct_frame.pack(pady=10)
        punct_chars = ['.', ',', ':', ';', '(', ')', '?', '¿', '!', '¡', '"', "'", '-', '>', '<']
        for c in punct_chars:
            btn = tk.Button(punct_frame, text=c, font=("Arial", 14, "bold"), 
                            command=lambda char=c: self.classify_char(char), width=2)
            btn.pack(side=tk.LEFT, padx=2)
            
        self.root.bind("<Key>", self.handle_keypress)
        self.root.bind("<Right>", lambda e: self.skip(10))
        self.root.bind("<Control-Right>", lambda e: self.skip(100))
        self.root.bind("<Left>", lambda e: self.skip(-1))
        
        self.update_display()
        
    def skip(self, amount):
        self.current_index = max(0, min(len(self.glyph_paths) - 1, self.current_index + amount))
        self.update_display()
        
    def update_display(self):
        if self.current_index >= len(self.glyph_paths):
            messagebox.showinfo("Done", "No more glyphs to review!")
            self.root.destroy()
            return
            
        path = self.glyph_paths[self.current_index]
        img = Image.open(path)
        # Resize for display if too small/large
        img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
        self.tk_img = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.tk_img)
        self.info_label.config(text=f"Glyph {self.current_index + 1}/{len(self.glyph_paths)}: {path.name}")
        
    def get_human_suffix(self, char):
        if char == '.': return "punto"
        if char == ',': return "coma"
        if char == 'ñ': return "enie_minuscula"
        if char == 'Ñ': return "enie_mayuscula"
        if char in "áéíóú": return f"a_tilde_minuscula".replace("a", char) # keep it very explicit
        if char in "ÁÉÍÓÚ": return f"a_tilde_mayuscula".replace("a", char.lower()) # keep it very explicit
        if char.isalpha():
            return f"{char}_minuscula" if char.islower() else f"{char.lower()}_mayuscula"
        if char.isdigit(): return f"numero_{char}"
        return "simbolo"

    def classify_char(self, key):
        safe_folder_name = f"char_{ord(key)}_{self.get_human_suffix(key)}"
        target_folder = self.output_dir / safe_folder_name
        target_folder.mkdir(exist_ok=True)
        
        source = self.glyph_paths[self.current_index]
        destination = target_folder / source.name
        shutil.move(str(source), str(destination))
        
        self.current_index += 1
        self.update_display()

    def handle_keypress(self, event):
        key = event.char
        keysym = event.keysym
        
        if keysym == "Escape":
            self.root.destroy()
            return
            
        if keysym == "space":
            # Skip
            self.current_index += 1
            self.update_display()
            return
            
        if keysym == "Delete":
            # Delete/Discard
            self.glyph_paths[self.current_index].unlink()
            self.current_index += 1
            self.update_display()
            return
            
        # Ignore dead keys (tildes, diéresis) so they don't consume an image
        # Windows/Tkinter sends these when you press the accent key before the vowel.
        if keysym.startswith('dead_') or key in ['´', '`', '~', '^', '¨']:
            return
            
        if len(key) == 1:
            self.classify_char(key)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/glyphs/unlabeled")
    parser.add_argument("--output", default="data/glyphs/classified")
    args = parser.parse_args()
    
    root = tk.Tk()
    app = GlyphReviewer(root, args.input, args.output)
    root.mainloop()
