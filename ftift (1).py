import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_pdf import PdfPages
import csv

# -------- Compatibility for NumPy 1.x / 2.x --------
try:
    trapz_func = np.trapezoid
except AttributeError:
    trapz_func = np.trapz

# -------- Fourier Transform (numerical) --------
def numerical_ft(time, x, freqs):
    t = np.asarray(time)
    x = np.asarray(x)
    freqs = np.asarray(freqs)
    E = np.exp(-1j * 2 * np.pi * np.outer(freqs, t))
    X = trapz_func(x * E, t, axis=1)
    return X

def numerical_ift(freqs, Xf, time_out):
    freqs = np.asarray(freqs)
    Xf = np.asarray(Xf)
    t = np.asarray(time_out)
    E = np.exp(1j * 2 * np.pi * np.outer(t, freqs))
    x_rec = trapz_func(Xf * E, freqs, axis=1)
    return x_rec

# -------- CSV Reader --------
def read_csv_signal(filepath):
    times, values = [], []
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                if len(row) == 1:
                    values.append(float(row[0]))
                else:
                    times.append(float(row[0]))
                    values.append(float(row[1]))
            except:
                continue
    values = np.array(values)
    if len(times) == 0:
        return None, values
    else:
        return np.array(times), values

# -------- Main Application --------
class FTIFTApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fourier Transform / Inverse Transform (Classic GUI)")
        self.root.geometry("950x600")

        self.time = None
        self.signal = None
        self.freqs = None
        self.Xf = None
        self.fs = 1000.0  # default (auto-adjusted later)

        self._build_ui()

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # --- Left control panel ---
        left = ttk.LabelFrame(main, text="Controls", padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=5)

        ttk.Button(left, text="Upload CSV Signal", command=self.load_csv).pack(fill=tk.X, pady=3)

        ttk.Label(left, text="Frequency Range:").pack(anchor="w", pady=(8, 0))
        self.range_var = tk.StringVar(value="half")
        ttk.Combobox(left, textvariable=self.range_var,
                     values=["half (0 to fs/2)", "full (-fs/2 to fs/2)"],
                     state="readonly").pack(fill=tk.X, pady=2)

        ttk.Button(left, text="Compute FT", command=self.compute_ft).pack(fill=tk.X, pady=(10, 2))
        ttk.Button(left, text="Compute IFT", command=self.compute_ift).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Save Graphs as PDF", command=self.save_pdf).pack(fill=tk.X, pady=(10, 2))
        ttk.Button(left, text="Exit", command=self.root.destroy).pack(fill=tk.X, pady=(15, 2))

        # --- Right plot panel ---
        right = ttk.LabelFrame(main, text="Plots", padding=10)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig, (self.ax_time, self.ax_freq) = plt.subplots(2, 1, figsize=(7, 6))
        plt.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._plot_empty()

    # ---------- Core Methods ----------
    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not path:
            return
        t, x = read_csv_signal(path)
        self.signal = x
        if t is None:
            self.fs = 1000.0
            self.time = np.arange(len(x)) / self.fs
        else:
            self.time = t
            dt = np.mean(np.diff(t))
            self.fs = 1.0 / dt

        self.ax_time.clear()
        self.ax_time.plot(self.time, self.signal, color="b")
        self.ax_time.set_title("Original Signal")
        self.ax_time.set_xlabel("Time (s)")
        self.ax_time.set_ylabel("Amplitude")
        self.canvas.draw()
        messagebox.showinfo("Signal Loaded", f"Loaded {len(x)} samples.\nEstimated fs = {self.fs:.2f} Hz")

    def compute_ft(self):
        if self.signal is None:
            messagebox.showwarning("No Signal", "Please upload a CSV signal first.")
            return
        npoints = 1024  # auto frequency resolution
        if self.range_var.get().startswith("half"):
            self.freqs = np.linspace(0, self.fs / 2, npoints)
        else:
            self.freqs = np.linspace(-self.fs / 2, self.fs / 2, npoints)

        self.Xf = numerical_ft(self.time, self.signal, self.freqs)

        self.ax_freq.clear()
        self.ax_freq.plot(self.freqs, np.abs(self.Xf), color="r")
        self.ax_freq.set_title("Fourier Transform (|X(f)|)")
        self.ax_freq.set_xlabel("Frequency (Hz)")
        self.ax_freq.set_ylabel("Magnitude")
        self.canvas.draw()

    def compute_ift(self):
        if self.Xf is None or self.freqs is None:
            messagebox.showwarning("No FT", "Compute the Fourier Transform first.")
            return
        x_rec = numerical_ift(self.freqs, self.Xf, self.time)
        self.ax_time.clear()
        self.ax_time.plot(self.time, np.real(x_rec), color="g")
        self.ax_time.set_title("Reconstructed Signal (IFT)")
        self.ax_time.set_xlabel("Time (s)")
        self.ax_time.set_ylabel("Amplitude")
        self.canvas.draw()

    def save_pdf(self):
        if self.signal is None:
            messagebox.showwarning("No Data", "Load and compute FT before saving.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".pdf",
                                            filetypes=[("PDF files", "*.pdf")])
        if not path:
            return
        try:
            with PdfPages(path) as pdf:
                plt.figure(figsize=(8, 3))
                plt.plot(self.time, self.signal, color="b")
                plt.title("Time-domain Signal")
                plt.xlabel("Time (s)")
                plt.ylabel("Amplitude")
                pdf.savefig()
                plt.close()

                if self.Xf is not None:
                    plt.figure(figsize=(8, 3))
                    plt.plot(self.freqs, np.abs(self.Xf), color="r")
                    plt.title("Fourier Transform |X(f)|")
                    plt.xlabel("Frequency (Hz)")
                    plt.ylabel("Magnitude")
                    pdf.savefig()
                    plt.close()

                    x_rec = numerical_ift(self.freqs, self.Xf, self.time)
                    plt.figure(figsize=(8, 3))
                    plt.plot(self.time, np.real(x_rec), color="g")
                    plt.title("Reconstructed Signal (IFT)")
                    plt.xlabel("Time (s)")
                    plt.ylabel("Amplitude")
                    pdf.savefig()
                    plt.close()

            messagebox.showinfo("Saved", f"Plots saved successfully as:\n{path}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save PDF:\n{e}")

    def _plot_empty(self):
        self.ax_time.set_title("Time Domain")
        self.ax_freq.set_title("Frequency Domain")
        self.canvas.draw()

# -------- Run App --------
if __name__ == "__main__":
    root = tk.Tk()
    app = FTIFTApp(root)
    root.mainloop()
