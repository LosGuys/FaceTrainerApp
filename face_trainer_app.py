"""
Face Trainer App for LoRA Training

Installation Requirements:
pip install opencv-python pillow

Tkinter is included with Python.

Run: python face_trainer_app.py
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
import cv2
import os
from pathlib import Path
import numpy as np

class FaceTrainerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Trainer App")
        self.geometry("1200x800")

        # Variables
        self.image_list = []
        self.current_index = 0
        self.person_name = tk.StringVar(value="personname")
        self.cropped_images = []  # list of (image, filename)
        self.output_dir = Path("output")
        self.images_dir = None
        self.captions_dir = self.output_dir / "captions"
        self.log_file = self.output_dir / "processing_log.txt"
        self.face_detect_var = tk.BooleanVar()
        self.zoom_var = tk.DoubleVar(value=1.0)
        self.training_tags = tk.StringVar()
        self.drag_start = None
        self.current_rect = None

        # GUI elements
        self.create_widgets()
        self.load_face_cascade()

    def create_widgets(self):
        # Top frame for controls
        top_frame = tk.Frame(self)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        tk.Label(top_frame, text="Person Name:").pack(side=tk.LEFT)
        tk.Entry(top_frame, textvariable=self.person_name).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="Load Directory", command=self.load_directory).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="Previous", command=self.previous_image).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="Next", command=self.next_image).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="Skip", command=self.skip_image).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="Undo", command=self.undo_crop).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="Commit", command=self.commit_crop).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="+", command=self.zoom_in).pack(side=tk.LEFT, padx=5)
        tk.Button(top_frame, text="-", command=self.zoom_out).pack(side=tk.LEFT, padx=5)

        # Main frame
        main_frame = tk.Frame(self)
        main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Image display
        self.image_canvas = tk.Canvas(main_frame, bg='gray')
        self.image_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.image_canvas.bind("<ButtonPress-1>", self.on_press)
        self.image_canvas.bind("<B1-Motion>", self.on_drag)
        self.image_canvas.bind("<ButtonRelease-1>", self.on_release)

        # Side panel
        side_frame = tk.Frame(main_frame, width=300)
        side_frame.pack(side=tk.RIGHT, fill=tk.Y)

        self.preview_label = tk.Label(side_frame, text="Crop Preview")
        self.preview_label.pack()
        self.preview_image_label = tk.Label(side_frame)
        self.preview_image_label.pack()

        # Training tags
        tags_frame = tk.Frame(side_frame)
        tags_frame.pack(pady=10)
        tk.Label(tags_frame, text="Training Tags:").pack()
        self.tags_entry = tk.Entry(tags_frame, textvariable=self.training_tags, width=30)
        self.tags_entry.pack()
        common_tags = ["smiling", "side view", "front view", "laughing", "serious", "glasses", "hat"]
        for tag in common_tags:
            tk.Button(tags_frame, text=tag, command=lambda t=tag: self.add_tag(t)).pack(side=tk.LEFT, padx=2)

        # Progress
        self.progress_label = tk.Label(side_frame, text="No images loaded")
        self.progress_label.pack(side=tk.BOTTOM)

        # Face detection checkbox
        tk.Checkbutton(side_frame, text="Auto Face Detection", variable=self.face_detect_var, command=self.toggle_face_detect).pack(side=tk.BOTTOM)

    def load_face_cascade(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def is_blurry(self, image, threshold=100):
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var < threshold

    def load_directory(self):
        dir_path = filedialog.askdirectory()
        if dir_path:
            self.image_list = [os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
            self.current_index = 0
            self.cropped_images = []
            self.update_images_dir()
            self.update_display()

    def update_images_dir(self):
        self.images_dir = self.output_dir / "images" / self.person_name.get()
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.captions_dir.mkdir(parents=True, exist_ok=True)

    def update_display(self):
        self.image_canvas.delete("all")
        if self.image_list:
            img_path = self.image_list[self.current_index]
            try:
                img = Image.open(img_path)
                # Auto rotate
                img = ImageOps.exif_transpose(img)
                orig_w, orig_h = img.size
                zoom = self.zoom_var.get()
                zoomed_w = int(orig_w * zoom)
                zoomed_h = int(orig_h * zoom)
                if zoom != 1.0:
                    img = img.resize((zoomed_w, zoomed_h), Image.Resampling.LANCZOS)
                # For display, limit to canvas size
                canvas_w = self.image_canvas.winfo_width()
                canvas_h = self.image_canvas.winfo_height()
                if canvas_w <= 1: canvas_w = 800
                if canvas_h <= 1: canvas_h = 600
                img.thumbnail((canvas_w, canvas_h), Image.Resampling.LANCZOS)
                self.display_img = ImageTk.PhotoImage(img)
                self.display_width = img.size[0]
                self.display_height = img.size[1]
                self.image_canvas.create_image(canvas_w//2, canvas_h//2, image=self.display_img, anchor=tk.CENTER)
                self.progress_label.config(text=f"Processing image {self.current_index + 1} of {len(self.image_list)}")
                if self.face_detect_var.get():
                    self.detect_face(img_path)
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
                self.skip_image()
        else:
            self.image_canvas.delete("all")
            self.progress_label.config(text="No images loaded")

    def detect_face(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        if faces.any():
            # Take first face
            x, y, w, h = faces[0]
            self.suggested_center = (x + w//2, y + h//2)
        else:
            self.suggested_center = None

    def on_press(self, event):
        self.drag_start = (event.x, event.y)
        if self.current_rect:
            self.image_canvas.delete(self.current_rect)
        self.current_rect = None

    def on_drag(self, event):
        if self.drag_start:
            x1, y1 = self.drag_start
            x2, y2 = event.x, event.y
            # Make square
            dx = x2 - x1
            dy = y2 - y1
            side = max(abs(dx), abs(dy))
            if dx > 0:
                x2 = x1 + side
            else:
                x2 = x1 - side
            if dy > 0:
                y2 = y1 + side
            else:
                y2 = y1 - side
            if self.current_rect:
                self.image_canvas.coords(self.current_rect, x1, y1, x2, y2)
            else:
                self.current_rect = self.image_canvas.create_rectangle(x1, y1, x2, y2, outline='red', width=2)

    def on_release(self, event):
        if self.drag_start and self.current_rect:
            coords = self.image_canvas.coords(self.current_rect)
            x1, y1, x2, y2 = coords
            # Convert to orig coords
            canvas_w = self.image_canvas.winfo_width()
            canvas_h = self.image_canvas.winfo_height()
            offset_x = (canvas_w - self.display_width) / 2
            offset_y = (canvas_h - self.display_height) / 2
            rel_x1 = x1 - offset_x
            rel_y1 = y1 - offset_y
            rel_x2 = x2 - offset_x
            rel_y2 = y2 - offset_y
            if rel_x1 < 0 or rel_y1 < 0 or rel_x2 > self.display_width or rel_y2 > self.display_height:
                return  # Invalid
            zoom = self.zoom_var.get()
            orig_img = Image.open(self.image_list[self.current_index])
            orig_img = ImageOps.exif_transpose(orig_img)
            orig_w, orig_h = orig_img.size
            scale_x = orig_w / self.display_width / zoom
            scale_y = orig_h / self.display_height / zoom
            crop_x1 = int(rel_x1 * scale_x)
            crop_y1 = int(rel_y1 * scale_y)
            crop_x2 = int(rel_x2 * scale_x)
            crop_y2 = int(rel_y2 * scale_y)
            self.set_crop_area(crop_x1, crop_y1, crop_x2, crop_y2)
        self.drag_start = None

    def set_crop_area(self, x1, y1, x2, y2):
        img_path = self.image_list[self.current_index]
        try:
            img = Image.open(img_path)
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            # Ensure within bounds
            x1 = max(0, min(x1, w))
            y1 = max(0, min(y1, h))
            x2 = max(0, min(x2, w))
            y2 = max(0, min(y2, h))
            cropped = img.crop((x1, y1, x2, y2))
            # Resize if larger than 1024
            max_size = 1024
            if cropped.size[0] > max_size or cropped.size[1] > max_size:
                cropped.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            # Check quality
            if cropped.size[0] < 512 or cropped.size[1] < 512:
                messagebox.showwarning("Warning", "Cropped image resolution is low")
            if self.is_blurry(cropped):
                messagebox.showwarning("Warning", "Cropped image appears blurry")
            # Preview
            preview_size = (200, 200)
            preview = cropped.copy()
            preview.thumbnail(preview_size, Image.Resampling.LANCZOS)
            self.preview_img = ImageTk.PhotoImage(preview)
            self.preview_image_label.config(image=self.preview_img)
            # Store
            self.current_crop = cropped
            self.current_filename = f"{self.person_name.get()}_{len(self.cropped_images)+1:03d}.jpg"
        except Exception as e:
            messagebox.showerror("Error", f"Failed to crop: {e}")

    def commit_crop(self):
        if hasattr(self, 'current_crop'):
            self.save_crop()
            # Clear preview
            self.preview_image_label.config(image='')
            if self.current_rect:
                self.image_canvas.delete(self.current_rect)
                self.current_rect = None
            self.training_tags.set("")

    def save_crop(self):
        if hasattr(self, 'current_crop'):
            self.update_images_dir()
            img_file = self.images_dir / self.current_filename
            self.current_crop.save(img_file, quality=95)
            # Caption
            tags = self.training_tags.get().strip()
            caption = f"{self.person_name.get()}, photo of {self.person_name.get()}"
            if tags:
                caption += f", {tags}"
            caption_file = self.captions_dir / f"{self.current_filename}.txt"
            with open(caption_file, 'w') as f:
                f.write(caption)
            self.cropped_images.append((self.current_crop, self.current_filename))
            # Log
            with open(self.log_file, 'a') as f:
                f.write(f"Saved {self.current_filename} with tags: {tags}\n")

    def next_image(self):
        self.current_index += 1
        if self.current_index >= len(self.image_list):
            self.current_index = len(self.image_list) - 1
        self.update_display()
        self.training_tags.set("")  # Reset tags

    def previous_image(self):
        self.current_index -= 1
        if self.current_index < 0:
            self.current_index = 0
        self.update_display()

    def skip_image(self):
        self.current_index += 1
        if self.current_index >= len(self.image_list):
            self.current_index = len(self.image_list) - 1
        self.update_display()

    def undo_crop(self):
        if self.cropped_images:
            last = self.cropped_images.pop()
            img_file = self.images_dir / last[1]
            cap_file = self.captions_dir / f"{last[1]}.txt"
            if img_file.exists():
                img_file.unlink()
            if cap_file.exists():
                cap_file.unlink()

    def batch_process(self):
        # Save all pending crops
        if hasattr(self, 'current_crop'):
            self.save_crop()
        # Summary
        processed = len(self.cropped_images)
        skipped = len(self.image_list) - self.current_index - 1
        summary = f"Processed {processed} images, skipped {skipped}, ready for training"
        messagebox.showinfo("Batch Complete", summary)
        # Log
        with open(self.log_file, 'a') as f:
            f.write(f"{summary}\n")

    def add_tag(self, tag):
        current = self.training_tags.get()
        if current:
            self.training_tags.set(f"{current}, {tag}")
        else:
            self.training_tags.set(tag)

    def zoom_in(self):
        self.zoom_var.set(self.zoom_var.get() * 1.2)
        self.update_display()

    def zoom_out(self):
        self.zoom_var.set(max(0.1, self.zoom_var.get() / 1.2))
        self.update_display()

    def toggle_face_detect(self):
        self.update_display()

if __name__ == "__main__":
    app = FaceTrainerApp()
    app.mainloop()