import math
import os
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D

from modal_core import (
    DEFAULT_ALPHA,
    DEFAULT_DURATION,
    DEFAULT_SR,
    compute_modes,
    displacement_field,
    synthesize,
    write_wav,
)

PRESETS = [
    ("Snare 14\"",         0.178, 195, 0.27, 28.0, 0.012, 5.5, 6, 5, 0.045),
    ("Piccolo snare 13\"", 0.165, 265, 0.25, 34.0, 0.010, 6.0, 6, 5, 0.040),
    ("Rack tom 10\"",      0.127, 195, 0.23, 12.0, 0.013, 4.2, 5, 4, 0.018),
    ("Rack tom 12\"",      0.152, 148, 0.24, 10.0, 0.016, 4.5, 5, 4, 0.020),
    ("Floor tom 16\"",     0.203,  82, 0.26,  7.5, 0.022, 5.0, 5, 4, 0.025),
    ("Kick 22\"",          0.279,  40, 0.32,  6.5, 0.055, 8.0, 4, 4, 0.0),
    ("Timpani 26\"",       0.330,  68, 0.29,  3.2, 0.038, 4.8, 4, 5, 0.040),
]


class MembraneApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Модальный синтез мембраны")
        self.root.geometry("1100x720")

        self.modes = []
        self.anim_job = None
        self.anim_t = 0.0
        self.anim_running = False
        self.anim_paused = False
        self.last_pcm = None
        self.last_sr = DEFAULT_SR
        self.temp_wav = None
        self._cache_key = None
        self._cached_modes = None
        self._cached_c = None
        self._cached_pcm = None
        self._cached_sr = None
        self._cached_wav = None

        self._build_ui()
        self._load_preset(0)

    def _build_ui(self):
        left = ttk.Frame(self.root, padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(left, text="Пресет").pack(anchor="w")
        self.preset_var = tk.StringVar()
        self.preset_combo = ttk.Combobox(
            left, textvariable=self.preset_var, state="readonly",
            values=[p[0] for p in PRESETS], width=22
        )
        self.preset_combo.pack(fill=tk.X, pady=(0, 8))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset)

        # параметры
        self.vars = {}
        params = [
            ("gamma", "γ (1/с)", 0.1, 80.0),
            ("T", "T (Н/м)", 10.0, 20000.0),
            ("rho", "ρ (кг/м²)", 0.05, 1.0),
            ("f", "Сила удара", 0.1, 20.0),
            ("radius", "Радиус a (м)", 0.05, 0.5),
            ("duration", "Длительность (с)", 0.2, 5.0),
            ("alpha", "α (объём/точка)", 0.0, 1.0),
            ("sigma", "Ширина удара (м)", 0.005, 0.1),
            ("modes_m", "Макс. m", 1, 8),
            ("modes_n", "Число n", 1, 6),
            ("impact_offset", "Смещение удара (м)", 0.0, 0.3),
        ]
        for key, label, lo, hi in params:
            ttk.Label(left, text=label).pack(anchor="w")
            var = tk.DoubleVar(value=0.0)
            self.vars[key] = var
            ent = ttk.Entry(left, textvariable=var, width=12)
            ent.pack(fill=tk.X, pady=(0, 4))

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(left, text="Скорость анимации").pack(anchor="w")
        self.speed_var = tk.DoubleVar(value=0.15)
        ttk.Scale(left, from_=0.02, to=1.5, variable=self.speed_var,
                  orient=tk.HORIZONTAL).pack(fill=tk.X)

        ttk.Button(left, text="Удар", command=self.on_strike).pack(fill=tk.X, pady=(12, 4))
        self.pause_btn = ttk.Button(left, text="Пауза", command=self.on_pause_resume)
        self.pause_btn.pack(fill=tk.X, pady=4)
        ttk.Button(left, text="Стоп", command=self.on_stop).pack(fill=tk.X, pady=4)
        ttk.Button(left, text="Играть звук", command=self.on_play).pack(fill=tk.X, pady=4)

        self.status = ttk.Label(left, text="Готово", wraplength=180)
        self.status.pack(anchor="w", pady=8)

        right = ttk.Frame(self.root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_empty()

    def _draw_empty(self):
        self.ax.clear()
        self.ax.set_title("Мембрана")
        self.ax.set_xlabel("x, м")
        self.ax.set_ylabel("y, м")
        self.ax.set_zlabel("u, м")
        self.canvas.draw_idle()

    def _on_preset(self, _event=None):
        idx = self.preset_combo.current()
        if idx >= 0:
            self._load_preset(idx)

    def _load_preset(self, idx: int):
        name, a, f0, rho, gamma, sigma, f_str, mm, mn, offset = PRESETS[idx]
        # T из f0
        from modal_core import f0_to_T
        T, _ = f0_to_T(f0, a, rho)
        self.vars["gamma"].set(gamma)
        self.vars["T"].set(round(T, 1))
        self.vars["rho"].set(rho)
        self.vars["f"].set(f_str)
        self.vars["radius"].set(a)
        self.vars["duration"].set(DEFAULT_DURATION)
        self.vars["alpha"].set(DEFAULT_ALPHA)
        self.vars["sigma"].set(sigma)
        self.vars["modes_m"].set(mm)
        self.vars["modes_n"].set(mn)
        self.vars["impact_offset"].set(offset)
        self.preset_var.set(name)
        self.status.config(text=f"Пресет: {name}")

    def _read_params(self):
        try:
            return {
                "gamma": float(self.vars["gamma"].get()),
                "T": float(self.vars["T"].get()),
                "rho": float(self.vars["rho"].get()),
                "f_strength": float(self.vars["f"].get()),
                "radius": float(self.vars["radius"].get()),
                "duration": float(self.vars["duration"].get()),
                "alpha": float(self.vars["alpha"].get()),
                "sigma": float(self.vars["sigma"].get()),
                "max_m": int(self.vars["modes_m"].get()),
                "max_n": int(self.vars["modes_n"].get()),
                "impact_offset": float(self.vars["impact_offset"].get()),
            }
        except (tk.TclError, ValueError) as e:
            messagebox.showerror("Ошибка", f"Некорректные параметры: {e}")
            return None

    def _param_key(self, p: dict):
        return (
            round(p["gamma"], 6),
            round(p["T"], 4),
            round(p["rho"], 6),
            round(p["f_strength"], 6),
            round(p["radius"], 6),
            round(p["duration"], 4),
            round(p["alpha"], 4),
            round(p["sigma"], 6),
            p["max_m"],
            p["max_n"],
            round(p["impact_offset"], 6),
        )

    def _ensure_modes(self, p: dict):
        key = self._param_key(p)
        if self._cache_key == key and self._cached_modes is not None:
            return self._cached_modes, self._cached_c, False
        modes, c = compute_modes(
            gamma=p["gamma"],
            T=p["T"],
            rho=p["rho"],
            f_strength=p["f_strength"],
            radius=p["radius"],
            max_m=p["max_m"],
            max_n=p["max_n"],
            sigma=p["sigma"],
            point_r=p["radius"] * 0.35,
            impact_offset=p["impact_offset"],
        )
        self._cache_key = key
        self._cached_modes = modes
        self._cached_c = c
        self._cached_pcm = None
        self._cached_sr = None
        self._cached_wav = None
        return modes, c, True

    def _ensure_pcm(self, p: dict):
        key = self._param_key(p)
        if self._cache_key == key and self._cached_pcm is not None:
            return self._cached_pcm, self._cached_sr, False
        pcm, sr = synthesize(
            gamma=p["gamma"],
            T=p["T"],
            rho=p["rho"],
            f_strength=p["f_strength"],
            duration=p["duration"],
            sr=DEFAULT_SR,
            radius=p["radius"],
            max_m=p["max_m"],
            max_n=p["max_n"],
            sigma=p["sigma"],
            alpha=p["alpha"],
            point_r=p["radius"] * 0.35,
            impact_offset=p["impact_offset"],
        )
        self._cache_key = key
        self._cached_pcm = pcm
        self._cached_sr = sr
        return pcm, sr, True

    def on_strike(self):
        self.on_stop()
        p = self._read_params()
        if p is None:
            return
        self.status.config(text="Считаю моды...")
        self.root.update_idletasks()

        try:
            modes, c, fresh = self._ensure_modes(p)
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            self.status.config(text="Ошибка")
            return

        if not modes:
            self.status.config(text="Нет мод")
            return

        self.modes = modes
        self.anim_t = 0.0
        self.anim_running = True
        self.anim_paused = False
        self.pause_btn.config(text="Пауза")
        src = "пересчёт" if fresh else "из кэша"
        self.status.config(text=f"Анимация ({len(modes)} мод, c={c:.1f} м/с, {src})")
        self._animate_step(p)

    def _animate_step(self, p):
        if not self.anim_running:
            return
        speed = max(0.02, self.speed_var.get())
        dt = 0.0015 * speed
        self.anim_t += dt
        if self.anim_t > p["duration"]:
            self.anim_running = False
            self.anim_paused = False
            self.pause_btn.config(text="Пауза")
            self.status.config(text="Анимация завершена")
            return

        try:
            X, Y, Z = displacement_field(self.modes, p["radius"], self.anim_t, n_r=30, n_th=40)
            self.ax.clear()
            self.ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=False)
            self.ax.set_xlim(-p["radius"], p["radius"])
            self.ax.set_ylim(-p["radius"], p["radius"])
            zmax = max(1e-4, np.max(np.abs(Z)) * 1.5)
            self.ax.set_zlim(-zmax, zmax)
            self.ax.view_init(elev=28, azim=-60)
            self.ax.set_title(f"t = {self.anim_t:.3f} с")
            self.ax.set_xlabel("x")
            self.ax.set_ylabel("y")
            self.ax.set_zlabel("u (вниз < 0)")
            self.canvas.draw_idle()
        except Exception as e:
            self.status.config(text=f"Ошибка отрисовки: {e}")
            self.anim_running = False
            return

        delay = 40
        self.anim_job = self.root.after(delay, lambda: self._animate_step(p))

    def on_pause_resume(self):
        if self.anim_running:
            self.anim_running = False
            self.anim_paused = True
            if self.anim_job is not None:
                self.root.after_cancel(self.anim_job)
                self.anim_job = None
            self.pause_btn.config(text="Продолжить")
            self.status.config(text=f"Пауза (t = {self.anim_t:.3f} с)")
            return

        if self.anim_paused and self.modes:
            p = self._read_params()
            if p is None:
                return
            self.anim_running = True
            self.anim_paused = False
            self.pause_btn.config(text="Пауза")
            self.status.config(text=f"Продолжение (t = {self.anim_t:.3f} с)")
            self._animate_step(p)
            return

        self.status.config(text="Нечего продолжать — сначала «Удар»")

    def on_stop(self):
        self.anim_running = False
        self.anim_paused = False
        if self.anim_job is not None:
            self.root.after_cancel(self.anim_job)
            self.anim_job = None
        self.pause_btn.config(text="Пауза")
        self.status.config(text="Остановлено")

    def on_play(self):
        p = self._read_params()
        if p is None:
            return

        key = self._param_key(p)
        if self._cache_key == key and self._cached_wav and os.path.exists(self._cached_wav):
            self._play_wav(self._cached_wav)
            self.status.config(text="Звук из кэша")
            return

        self.status.config(text="Синтезирую звук...")
        self.root.update_idletasks()

        def work():
            try:
                pcm, sr, fresh = self._ensure_pcm(p)
                if self._cached_wav is None or not os.path.exists(self._cached_wav):
                    fd, path = tempfile.mkstemp(suffix=".wav")
                    os.close(fd)
                    write_wav(path, pcm, sr)
                    self._cached_wav = path
                    self.temp_wav = path
                self._play_wav(self._cached_wav)
                src = "синтез" if fresh else "кэш"
                self.root.after(0, lambda: self.status.config(text=f"Звук играет ({src})"))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Ошибка", str(e)))
                self.root.after(0, lambda: self.status.config(text="Ошибка звука"))

        threading.Thread(target=work, daemon=True).start()

    def _play_wav(self, path: str):
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        elif sys.platform == "darwin":
            subprocess.Popen(["afplay", path])
        else:
            for player in ("aplay", "paplay", "ffplay"):
                try:
                    subprocess.Popen([player, "-nodisp", "-autoexit", path] if player == "ffplay"
                                     else [player, path],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except FileNotFoundError:
                    continue
            self.root.after(0, lambda: self.status.config(text=f"WAV сохранён: {path}"))


def main():
    root = tk.Tk()
    MembraneApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
