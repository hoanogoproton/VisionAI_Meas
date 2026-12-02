import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from batch_detect import (
    _discover_images, run_single_image, print_summary, save_annotated_image,
    CSV_COLUMNS,
)
from modules.csv_loader import load_product_csv
from modules.camera_selector import get_used_cameras


PRODUCTS_DIR = "config/products"


class TextHandler:
    def __init__(self, text_widget):
        self.text_widget = text_widget

    def write(self, message):
        self.text_widget.after(0, self._append, message)

    def _append(self, message):
        self.text_widget.insert(tk.END, message)
        self.text_widget.see(tk.END)

    def flush(self):
        pass


class BatchGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Batch Detection GUI")
        self.root.geometry("1200x800")

        self.product_codes = self._scan_product_codes()
        self.image_folder = tk.StringVar(value="images")
        self.camera_filter = tk.StringVar(value="")
        self.save_annotated = tk.BooleanVar(value=False)
        self.selected_product = tk.StringVar()
        self.running = False
        self._stop_flag = False

        self._build_ui()

    def _scan_product_codes(self):
        if not os.path.isdir(PRODUCTS_DIR):
            return []
        files = sorted(
            f for f in os.listdir(PRODUCTS_DIR) if f.lower().endswith(".csv")
        )
        codes = []
        for f in files:
            code = os.path.splitext(f)[0]
            csv_path = os.path.join(PRODUCTS_DIR, f)
            try:
                rules = load_product_csv(csv_path)
                cams = get_used_cameras(rules)
                cam_str = ", ".join(cams) if cams else "?"
                codes.append((code, cam_str, str(len(rules))))
            except Exception:
                codes.append((code, "?", "?"))
        return codes

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # --- Control panel ---
        control_frame = ttk.LabelFrame(main_frame, text="Configuration", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))

        # Product code
        row = 0
        ttk.Label(control_frame, text="Product Code:").grid(
            row=row, column=0, sticky=tk.W, padx=(0, 5), pady=3
        )
        product_values = [c[0] for c in self.product_codes]
        self.product_combo = ttk.Combobox(
            control_frame, textvariable=self.selected_product,
            values=product_values, state="readonly", width=30,
        )
        if product_values:
            self.product_combo.current(0)
        self.product_combo.grid(row=row, column=1, sticky=tk.W, padx=(0, 10), pady=3)

        self.product_info = ttk.Label(control_frame, text="", foreground="gray")
        self.product_info.grid(row=row, column=2, sticky=tk.W, pady=3)
        self.product_combo.bind("<<ComboboxSelected>>", self._on_product_select)
        self._on_product_select()

        # Image folder
        row = 1
        ttk.Label(control_frame, text="Image Folder:").grid(
            row=row, column=0, sticky=tk.W, padx=(0, 5), pady=3
        )
        self.folder_entry = ttk.Entry(
            control_frame, textvariable=self.image_folder, width=60,
        )
        self.folder_entry.grid(row=row, column=1, sticky=tk.W + tk.E, pady=3)
        ttk.Button(
            control_frame, text="Browse...", command=self._browse_folder,
        ).grid(row=row, column=2, padx=(5, 0), pady=3)

        # Camera filter
        row = 2
        ttk.Label(control_frame, text="Camera Filter (optional):").grid(
            row=row, column=0, sticky=tk.W, padx=(0, 5), pady=3
        )
        ttk.Entry(control_frame, textvariable=self.camera_filter, width=30).grid(
            row=row, column=1, sticky=tk.W, pady=3
        )
        ttk.Checkbutton(
            control_frame, text="Save annotated images",
            variable=self.save_annotated,
        ).grid(row=row, column=2, sticky=tk.W, padx=(10, 0), pady=3)

        # Action buttons
        row = 3
        btn_frame = ttk.Frame(control_frame)
        btn_frame.grid(row=row, column=0, columnspan=3, pady=(8, 0))

        self.start_btn = ttk.Button(
            btn_frame, text="Start Processing", command=self._start_processing,
            width=18,
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.stop_btn = ttk.Button(
            btn_frame, text="Stop", command=self._stop_processing,
            state=tk.DISABLED, width=10,
        )
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            btn_frame, text="Open Output Folder",
            command=self._open_output_folder,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(
            btn_frame, text="Clear Log", command=self._clear_log,
        ).pack(side=tk.LEFT)

        # --- Progress panel ---
        progress_frame = ttk.LabelFrame(main_frame, text="Progress", padding=5)
        progress_frame.pack(fill=tk.X, pady=(0, 10))

        self.progress_bar = ttk.Progressbar(
            progress_frame, mode="determinate", value=0,
        )
        self.progress_bar.pack(fill=tk.X, pady=(0, 3))

        self.status_label = ttk.Label(progress_frame, text="Ready")
        self.status_label.pack(anchor=tk.W)

        # --- Results table ---
        result_frame = ttk.LabelFrame(
            main_frame, text="Results (last batch)", padding=5,
        )
        result_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        columns = ("image", "roi", "camera", "result", "reason", "measurements")
        self.tree = ttk.Treeview(
            result_frame, columns=columns, show="headings", height=8,
        )
        self.tree.heading("image", text="Image")
        self.tree.heading("roi", text="ROI")
        self.tree.heading("camera", text="Camera")
        self.tree.heading("result", text="Result")
        self.tree.heading("reason", text="Reason")
        self.tree.heading("measurements", text="Measurements")

        self.tree.column("image", width=120)
        self.tree.column("roi", width=80)
        self.tree.column("camera", width=60)
        self.tree.column("result", width=50)
        self.tree.column("reason", width=300)
        self.tree.column("measurements", width=180)

        vsb = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Log panel ---
        log_frame = ttk.LabelFrame(main_frame, text="Log", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=False)

        self.log_text = tk.Text(log_frame, height=10, state=tk.NORMAL, wrap=tk.WORD)
        log_scroll = ttk.Scrollbar(
            log_frame, orient=tk.VERTICAL, command=self.log_text.yview,
        )
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Redirect stdout
        self._log_handler = TextHandler(self.log_text)

        # --- Summary bar ---
        self.summary_var = tk.StringVar(value="")
        summary_bar = ttk.Label(
            main_frame, textvariable=self.summary_var,
            relief=tk.SUNKEN, anchor=tk.W, padding=(5, 2),
        )
        summary_bar.pack(fill=tk.X)

    def _on_product_select(self, event=None):
        code = self.selected_product.get()
        for c, cam_str, n_roi in self.product_codes:
            if c == code:
                self.product_info.config(text=f"{n_roi} ROIs | cameras: {cam_str}")
                return
        self.product_info.config(text="")

    def _browse_folder(self):
        folder = filedialog.askdirectory(
            title="Select Image Folder",
            initialdir=self.image_folder.get() or os.getcwd(),
        )
        if folder:
            self.image_folder.set(folder)

    def _clear_log(self):
        self.log_text.delete(1.0, tk.END)

    def _open_output_folder(self):
        path = os.path.abspath("output")
        os.makedirs(path, exist_ok=True)
        os.startfile(path)

    def log(self, message):
        self._log_handler.write(message + "\n")

    def _start_processing(self):
        product = self.selected_product.get()
        if not product:
            messagebox.showwarning("Warning", "Please select a product code.")
            return

        folder = self.image_folder.get()
        if not folder or not os.path.isdir(folder):
            messagebox.showwarning(
                "Warning", "Please select a valid image folder.",
            )
            return

        self.running = True
        self._stop_flag = False
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.tree.delete(*self.tree.get_children())
        self.progress_bar["value"] = 0
        self.summary_var.set("")

        self._old_stdout = sys.stdout
        sys.stdout = self._log_handler

        self.log(f"[{datetime.now():%H:%M:%S}] Starting batch processing")
        self.log(f"  Product: {product}")
        self.log(f"  Folder:  {folder}")
        self.log(f"  Camera:  {self.camera_filter.get() or 'auto'}")

        self._thread = threading.Thread(
            target=self._process, args=(product, folder), daemon=True,
        )
        self._thread.start()

    def _stop_processing(self):
        self._stop_flag = True
        self.log("[STOP] User requested stop (after current image)")

    def _process(self, product_code, image_folder):
        try:
            csv_path = f"{PRODUCTS_DIR}/{product_code}.csv"
            roi_rules = load_product_csv(csv_path)
            used_cameras = get_used_cameras(roi_rules)

            self.log(f"  ROI rules: {len(roi_rules)}, cameras: {used_cameras}")

            cam_filter = self.camera_filter.get().strip() or None
            image_assignments = _discover_images(
                image_folder, used_cameras, cam_filter,
            )
            matched = [ia for ia in image_assignments if ia[2] is not None]
            unmatched = [ia for ia in image_assignments if ia[2] is None]

            if unmatched:
                self.log(f"  Skipped {len(unmatched)} images (no camera match):")
                for fname, _, _ in unmatched:
                    self.log(f"    {fname}")

            if not matched:
                self.log("[DONE] No images to process.")
                self.root.after(0, self._finish)
                return

            self.log(f"  Processing {len(matched)} images...")

            all_rows = []
            total_start = time.time()
            total_images = len(matched)

            for idx, (fname, full_path, cam) in enumerate(matched, start=1):
                if self._stop_flag:
                    self.log(f"\n[STOPPED] at {idx}/{total_images}")
                    break

                self.root.after(0, self._update_progress, idx, total_images, fname)
                self.log(f"\n[{idx}/{total_images}] Processing {fname} -> {cam}")

                rows, gui_items = run_single_image(full_path, fname, cam, roi_rules)
                print_summary(fname, rows)

                # Update results table
                self.root.after(0, self._append_rows, rows)

                all_rows.extend(rows)

                if self.save_annotated.get() and gui_items:
                    save_annotated_image("output/batch_annotated", fname, gui_items)

            total_elapsed = time.time() - total_start
            processed = len(matched) if not self._stop_flag else idx

            # Save CSV
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_csv = f"batch_results_{product_code}_{timestamp}.csv"

            import csv
            with open(output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(all_rows)

            total_ok = sum(1 for r in all_rows if r["pass"] == "OK")
            total_ng = sum(1 for r in all_rows if r["pass"] == "NG")

            summary = (
                f"DONE - {processed}/{total_images} images | "
                f"{len(all_rows)} ROI results | "
                f"{total_ok} OK, {total_ng} NG | "
                f"Time: {total_elapsed:.2f}s | "
                f"Output: {output_csv}"
            )
            self.root.after(0, self._show_summary, summary, output_csv)

        except Exception as e:
            self.log(f"[ERROR] {e}")
            import traceback
            self.log(traceback.format_exc())
            self.root.after(0, self._finish)

    def _update_progress(self, idx, total, fname):
        pct = int(idx / total * 100)
        self.progress_bar["value"] = pct
        self.status_label.config(text=f"[{idx}/{total}] {fname}")

    def _append_rows(self, rows):
        for r in rows:
            meas_parts = []
            for k in ("median_width_mm", "median_thickness_mm", "length_mm"):
                v = r.get(k)
                if v is not None:
                    label = k.replace("median_", "").replace("_mm", "")
                    if label == "width":
                        label = "w"
                    elif label == "thickness":
                        label = "t"
                    meas_parts.append(f"{label}={v:.3f}")
            meas_str = ", ".join(meas_parts)

            self.tree.insert(
                "", tk.END,
                values=(
                    r["image_file"], r["roi_id"], r["camera"],
                    r["pass"], r["reason"], meas_str,
                ),
            )

    def _show_summary(self, summary, output_csv):
        self.summary_var.set(summary)
        self.log(f"\n{'='*60}")
        self.log(summary)
        self.log(f"{'='*60}")
        self._finish()

        result = messagebox.askyesno(
            "Processing Complete",
            f"{summary}\n\nOpen output CSV file?",
        )
        if result and os.path.exists(output_csv):
            os.startfile(os.path.abspath(output_csv))

    def _finish(self):
        self.running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        sys.stdout = self._old_stdout


def main():
    root = tk.Tk()
    app = BatchGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()