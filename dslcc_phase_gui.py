"""
Double-Sided LCC (DS-LCC) WPT Phase-Difference & Power-Variation GUI Simulator

Reproduces and interactively explores the ΔP_tr vs. Voltage phase difference δ [deg]
(and top axis Synchronization error Δt [ns]) plot for multiple ΔL_st and coupling k values.

Dependencies: numpy, matplotlib, tkinter (standard library)
"""

from __future__ import annotations

import csv
import math
import os
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Tuple

import matplotlib
import numpy as np

# Use TkAgg only when running interactively; allow headless testing via MPLBACKEND
if os.environ.get("MPLBACKEND", "").lower() != "agg":
    matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

DEFAULT_SAVE_DIR = r"C:\Users\hatab\Box\【学外共有可能】25961604_幡野　貴哉\onedrive251029\GNSS論文"


@dataclass
class DSLCCConfig:
    # Operating conditions
    f_sw_khz: float = 85.0
    E_p: float = 200.0
    E_s: float = 200.0

    # Sweep settings
    delta_min_deg: float = 84.0
    delta_max_deg: float = 93.0
    delta_ref_deg: float = 90.0
    num_points: int = 181
    max_harmonic: int = 11

    # Coupling & inductance variation
    k_high: float = 0.238
    k_low: float = 0.130
    dLst_list_pct: Tuple[float, ...] = (-10.0, 0.0, 10.0)

    # Primary LCC (uH, nF)
    L_pt_uH: float = 200.0
    L_pc_uH: float = 45.0
    C_pt_nF: float = 22.619
    C_pc_nF: float = 77.909

    # Secondary LCC (uH, nF)
    L_st_uH: float = 200.0
    L_sc_uH: float = 45.0
    C_st_nF: float = 22.619
    C_sc_nF: float = 77.909

    # Equivalent series resistances [Ohm]
    r_pt: float = 0.10
    r_pc: float = 0.05
    r_st: float = 0.10
    r_sc: float = 0.05
    r_C: float = 0.015
    r_on: float = 0.03


def compute_resonant_caps_nF(
    f_sw_khz: float, L_pt_uH: float, L_pc_uH: float, L_st_uH: float, L_sc_uH: float
) -> Dict[str, float]:
    """Compute exact resonant capacitances in nF for a Double-Sided LCC network."""
    w0 = 2.0 * math.pi * (f_sw_khz * 1e3)
    w0_sq = w0 * w0
    L_pt = L_pt_uH * 1e-6
    L_pc = L_pc_uH * 1e-6
    L_st = L_st_uH * 1e-6
    L_sc = L_sc_uH * 1e-6
    if L_pt <= L_pc or L_st <= L_sc:
        raise ValueError("L_pt must be > L_pc and L_st must be > L_sc for series resonance.")
    return {
        "C_pc_nF": (1.0 / (w0_sq * L_pc)) * 1e9,
        "C_pt_nF": (1.0 / (w0_sq * (L_pt - L_pc))) * 1e9,
        "C_sc_nF": (1.0 / (w0_sq * L_sc)) * 1e9,
        "C_st_nF": (1.0 / (w0_sq * (L_st - L_sc))) * 1e9,
    }


def solve_dslcc_power(
    cfg: DSLCCConfig,
    k: float,
    dLst_pct: float,
    delta_deg_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve the 4-mesh DS-LCC multi-harmonic steady-state circuit over an array of
    voltage phase differences delta [deg] (theta_s = -delta).

    Returns:
        P_tr_W : Transferred power [W] at each delta
        eff_pct: Power transfer efficiency [%] at each delta
    """
    f_sw = cfg.f_sw_khz * 1e3
    L_pt = cfg.L_pt_uH * 1e-6
    L_pc = cfg.L_pc_uH * 1e-6
    C_pt = cfg.C_pt_nF * 1e-9
    C_pc = cfg.C_pc_nF * 1e-9

    L_st = cfg.L_st_uH * 1e-6 * (1.0 + dLst_pct / 100.0)
    L_sc = cfg.L_sc_uH * 1e-6
    C_st = cfg.C_st_nF * 1e-9
    C_sc = cfg.C_sc_nF * 1e-9

    M = k * math.sqrt(L_pt * L_st)
    theta_s_arr = -np.radians(delta_deg_arr)

    P_in = np.zeros_like(delta_deg_arr, dtype=np.float64)
    P_tr = np.zeros_like(delta_deg_arr, dtype=np.float64)

    harmonics = range(1, max(1, int(cfg.max_harmonic)) + 1, 2)
    for n in harmonics:
        w = n * 2.0 * math.pi * f_sw
        Z_Cpc = cfg.r_C + 1.0 / (1j * w * C_pc)
        Z_Cpt = cfg.r_C + 1.0 / (1j * w * C_pt)
        Z_Csc = cfg.r_C + 1.0 / (1j * w * C_sc)
        Z_Cst = cfg.r_C + 1.0 / (1j * w * C_st)

        Z_Lpc = (cfg.r_pc + cfg.r_on) + 1j * w * L_pc
        Z_Lpt = cfg.r_pt + 1j * w * L_pt
        Z_Lst = cfg.r_st + 1j * w * L_st
        Z_Lsc = (cfg.r_sc + cfg.r_on) + 1j * w * L_sc
        Z_M = 1j * w * M

        Z = np.array(
            [
                [Z_Lpc + Z_Cpc, -Z_Cpc, 0.0, 0.0],
                [-Z_Cpc, Z_Cpc + Z_Cpt + Z_Lpt, -Z_M, 0.0],
                [0.0, -Z_M, Z_Lst + Z_Cst + Z_Csc, -Z_Csc],
                [0.0, 0.0, -Z_Csc, Z_Csc + Z_Lsc],
            ],
            dtype=np.complex128,
        )
        Y = np.linalg.inv(Z)

        V_p = -1j * 4.0 * cfg.E_p / (n * math.pi)
        V_s = (-1j * 4.0 * cfg.E_s / (n * math.pi)) * np.exp(1j * n * theta_s_arr)

        # rhs = [V_p, 0, 0, -V_s] -> only columns 0 and 3 of Y are needed
        I_p = Y[0, 0] * V_p - Y[0, 3] * V_s
        I_s = Y[3, 0] * V_p - Y[3, 3] * V_s

        P_in += 0.5 * np.real(V_p * np.conj(I_p))
        P_tr += 0.5 * np.real(V_s * np.conj(I_s))

    eff = np.where((P_in > 1e-6) & (P_tr > 0.0), (P_tr / P_in) * 100.0, 0.0)
    return P_tr, eff


def run_sweep(cfg: DSLCCConfig) -> Dict[str, object]:
    """Run the full sweep across all (dLst_pct, k_label) combinations."""
    delta_arr = np.linspace(cfg.delta_min_deg, cfg.delta_max_deg, max(11, int(cfg.num_points)))
    ref_arr = np.array([cfg.delta_ref_deg], dtype=np.float64)

    curves: List[Dict[str, object]] = []
    for dLst_pct in cfg.dLst_list_pct:
        for k_label, k_val, linestyle in [
            ("High $k$", cfg.k_high, "-"),
            ("Low $k$", cfg.k_low, "--"),
        ]:
            P_tr, eff = solve_dslcc_power(cfg, k_val, dLst_pct, delta_arr)
            P_ref, _ = solve_dslcc_power(cfg, k_val, dLst_pct, ref_arr)
            dP_tr = P_tr - P_ref[0]
            curves.append(
                {
                    "dLst_pct": dLst_pct,
                    "k_label": k_label,
                    "k_val": k_val,
                    "linestyle": linestyle,
                    "P_tr_W": P_tr,
                    "dP_tr_W": dP_tr,
                    "P_ref_W": float(P_ref[0]),
                    "eff_pct": eff,
                }
            )

    dt_ns = (delta_arr - cfg.delta_ref_deg) / (360.0 * cfg.f_sw_khz * 1e3) * 1e9
    return {
        "delta_deg": delta_arr,
        "dt_ns": dt_ns,
        "curves": curves,
    }


def render_figure(fig: Figure, cfg: DSLCCConfig, data: Dict[str, object], plot_mode: str = "dP_tr") -> None:
    """Render the publication-style DS-LCC figure onto a Matplotlib Figure."""
    fig.clear()
    ax = fig.add_subplot(111)

    delta_arr: np.ndarray = data["delta_deg"]  # type: ignore[assignment]
    curves: List[Dict[str, object]] = data["curves"]  # type: ignore[assignment]

    # Match Matplotlib tab10 palette by dLst group (blue, orange, green, ...)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    unique_dLst = list(cfg.dLst_list_pct)

    for c in curves:
        dLst_pct = float(c["dLst_pct"])  # type: ignore[arg-type]
        idx = unique_dLst.index(dLst_pct)
        color = palette[idx % len(palette)]
        if dLst_pct > 0:
            val_str = f"+{dLst_pct:.0f}"
        elif dLst_pct < 0:
            val_str = f"-{abs(dLst_pct):.0f}"
        else:
            val_str = "0"
        label = rf"$\Delta L_{{st}} = {val_str}\%$, {c['k_label']}"

        if plot_mode == "dP_tr":
            y = c["dP_tr_W"]
        elif plot_mode == "P_tr":
            y = c["P_tr_W"]
        else:
            y = c["eff_pct"]

        ax.plot(
            delta_arr,
            y,
            color=color,
            linestyle=str(c["linestyle"]),
            linewidth=1.6,
            label=label,
        )

    # Vertical reference line at delta_ref (90 deg)
    ax.axvline(cfg.delta_ref_deg, color="#888888", linestyle="--", linewidth=0.8, alpha=0.7)

    # Bottom X-axis
    ax.set_xlim(cfg.delta_min_deg, cfg.delta_max_deg)
    ax.set_xlabel(r"Voltage phase difference $\delta$ [deg]", fontsize=10)

    # Nice ticks when using default 84..93 range
    if abs(cfg.delta_min_deg - 84.0) < 1e-6 and abs(cfg.delta_max_deg - 93.0) < 1e-6:
        ax.set_xticks([84, 86, 88, 90, 92, 93])

    # Y-axis label
    if plot_mode == "dP_tr":
        ax.set_ylabel(r"$\Delta P_{tr}$ [W]", fontsize=10)
    elif plot_mode == "P_tr":
        ax.set_ylabel(r"$P_{tr}$ [W]", fontsize=10)
    else:
        ax.set_ylabel(r"Efficiency $\eta$ [%]", fontsize=10)

    ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.25)

    # Top X-axis: Synchronization error Δt [ns]
    f_sw_hz = cfg.f_sw_khz * 1e3
    ns_per_deg = 1e9 / (360.0 * f_sw_hz)

    def deg_to_ns(x: np.ndarray) -> np.ndarray:
        return (x - cfg.delta_ref_deg) * ns_per_deg

    def ns_to_deg(t: np.ndarray) -> np.ndarray:
        return cfg.delta_ref_deg + t / ns_per_deg

    secax = ax.secondary_xaxis("top", functions=(deg_to_ns, ns_to_deg))
    secax.set_xlabel(r"Synchronization error $\Delta t$ [ns]", fontsize=10)

    # Match top ticks cleanly (e.g. -196, -98, 0, 98 for 84..93 deg at 85 kHz)
    if abs(cfg.delta_min_deg - 84.0) < 1e-6 and abs(cfg.delta_max_deg - 93.0) < 1e-6:
        top_deg_ticks = np.array([84.0, 87.0, 90.0, 93.0])
        top_ns_ticks = deg_to_ns(top_deg_ticks)
        secax.set_xticks(top_ns_ticks)
        secax.set_xticklabels([f"{int(round(v))}" for v in top_ns_ticks])

    # Legend (2 columns, lower center, matching reference figure)
    ax.legend(
        loc="lower center",
        ncol=2,
        fontsize=8.5,
        frameon=True,
        framealpha=0.92,
        edgecolor="#cccccc",
    )

    fig.tight_layout()


class DSLCCPhaseApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Double-Sided LCC Phase-Error & Power-Variation Simulator")
        self.geometry("1180x700")
        self.minsize(960, 580)

        self.cfg = DSLCCConfig()
        self.last_data: Dict[str, object] = {}
        self.vars: Dict[str, tk.StringVar] = {}
        self.plot_mode_var = tk.StringVar(value="dP_tr")
        self.dpi_var = tk.StringVar(value="300")

        self._build_ui()
        self.update_plot()

    def _build_ui(self) -> None:
        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # --- Left scrollable control panel ---
        left_container = ttk.Frame(main_pane, width=340)
        main_pane.add(left_container, weight=0)

        canvas = tk.Canvas(left_container, width=330, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient=tk.VERTICAL, command=canvas.yview)
        self.ctrl_frame = ttk.Frame(canvas)

        self.ctrl_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=self.ctrl_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Mouse wheel scrolling
        def _on_mousewheel(event: tk.Event) -> None:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # Parameter sections
        self._add_section(
            "Operating & Sweep",
            [
                ("f_sw_khz", "Switching freq f_sw [kHz]", str(self.cfg.f_sw_khz)),
                ("E_p", "Primary DC voltage E_p [V]", str(self.cfg.E_p)),
                ("E_s", "Secondary DC voltage E_s [V]", str(self.cfg.E_s)),
                ("delta_min_deg", "δ min [deg]", str(self.cfg.delta_min_deg)),
                ("delta_max_deg", "δ max [deg]", str(self.cfg.delta_max_deg)),
                ("delta_ref_deg", "δ ref [deg]", str(self.cfg.delta_ref_deg)),
                ("num_points", "Sweep points", str(self.cfg.num_points)),
                ("max_harmonic", "Max odd harmonic n", str(self.cfg.max_harmonic)),
            ],
        )

        self._add_section(
            "Coupling & ΔL_st Sweep",
            [
                ("k_high", "High coupling k", str(self.cfg.k_high)),
                ("k_low", "Low coupling k", str(self.cfg.k_low)),
                ("dLst_list", "ΔL_st [%] (comma-sep)", "-10, 0, 10"),
            ],
        )

        self._add_section(
            "Primary LCC",
            [
                ("L_pt_uH", "L_pt [µH]", str(self.cfg.L_pt_uH)),
                ("L_pc_uH", "L_pc [µH]", str(self.cfg.L_pc_uH)),
                ("C_pt_nF", "C_pt [nF]", str(self.cfg.C_pt_nF)),
                ("C_pc_nF", "C_pc [nF]", str(self.cfg.C_pc_nF)),
            ],
        )

        self._add_section(
            "Secondary LCC",
            [
                ("L_st_uH", "L_st0 [µH]", str(self.cfg.L_st_uH)),
                ("L_sc_uH", "L_sc [µH]", str(self.cfg.L_sc_uH)),
                ("C_st_nF", "C_st [nF]", str(self.cfg.C_st_nF)),
                ("C_sc_nF", "C_sc [nF]", str(self.cfg.C_sc_nF)),
            ],
        )

        auto_btn = ttk.Button(
            self.ctrl_frame,
            text="Auto-Tune Resonant C (f_sw, L)",
            command=self.auto_tune_c,
        )
        auto_btn.pack(fill=tk.X, padx=6, pady=(2, 6))

        self._add_section(
            "ESR [Ω]",
            [
                ("r_pt", "r_pt (Pri coil)", str(self.cfg.r_pt)),
                ("r_pc", "r_pc (Pri comp L)", str(self.cfg.r_pc)),
                ("r_st", "r_st (Sec coil)", str(self.cfg.r_st)),
                ("r_sc", "r_sc (Sec comp L)", str(self.cfg.r_sc)),
                ("r_C", "r_C (Capacitors)", str(self.cfg.r_C)),
                ("r_on", "r_on (Bridge 2*Rds)", str(self.cfg.r_on)),
            ],
        )

        # Plot mode selector
        mode_frame = ttk.LabelFrame(self.ctrl_frame, text="Plot Mode & Export")
        mode_frame.pack(fill=tk.X, padx=6, pady=4)

        for val, text in [
            ("dP_tr", "ΔP_tr [W]  (P_tr(δ) - P_tr(δ_ref))"),
            ("P_tr", "P_tr [W]  (Transferred Power)"),
            ("eff", "Efficiency η [%]"),
        ]:
            ttk.Radiobutton(
                mode_frame,
                text=text,
                value=val,
                variable=self.plot_mode_var,
                command=self.update_plot,
            ).pack(anchor="w", padx=6, pady=1)

        dpi_row = ttk.Frame(mode_frame)
        dpi_row.pack(fill=tk.X, padx=6, pady=4)
        ttk.Label(dpi_row, text="Export DPI:").pack(side=tk.LEFT)
        ttk.Entry(dpi_row, textvariable=self.dpi_var, width=8).pack(side=tk.RIGHT)

        # Action buttons
        btn_frame = ttk.Frame(self.ctrl_frame)
        btn_frame.pack(fill=tk.X, padx=6, pady=6)

        ttk.Button(btn_frame, text="Update Plot", command=self.update_plot).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(btn_frame, text="Save Figure (PNG/PDF/SVG)", command=self.save_figure).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(btn_frame, text="Export CSV", command=self.export_csv).pack(
            fill=tk.X, pady=2
        )

        # --- Right plot & summary panel ---
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=1)

        self.fig = Figure(figsize=(6.4, 3.8), dpi=110)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar_frame = ttk.Frame(right_frame)
        toolbar_frame.pack(fill=tk.X)
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        self.toolbar.update()

        # Summary text box
        summary_frame = ttk.LabelFrame(right_frame, text="Summary at δ_ref and δ_min")
        summary_frame.pack(fill=tk.X, padx=4, pady=(4, 0))
        self.summary_text = tk.Text(summary_frame, height=5, font=("Consolas", 9), state=tk.DISABLED)
        self.summary_text.pack(fill=tk.X, padx=4, pady=4)

        self.bind("<Return>", lambda _e: self.update_plot())

    def _add_section(self, title: str, fields: List[Tuple[str, str, str]]) -> None:
        frame = ttk.LabelFrame(self.ctrl_frame, text=title)
        frame.pack(fill=tk.X, padx=6, pady=4)
        for key, label, default in fields:
            row = ttk.Frame(frame)
            row.pack(fill=tk.X, padx=6, pady=1)
            ttk.Label(row, text=label).pack(side=tk.LEFT)
            var = tk.StringVar(value=default)
            self.vars[key] = var
            entry = ttk.Entry(row, textvariable=var, width=12, justify="right")
            entry.pack(side=tk.RIGHT)

    def _read_config(self) -> DSLCCConfig:
        dLst_raw = [s.strip() for s in self.vars["dLst_list"].get().split(",") if s.strip()]
        if not dLst_raw:
            raise ValueError("ΔL_st list cannot be empty.")
        dLst_tuple = tuple(float(x) for x in dLst_raw)

        return DSLCCConfig(
            f_sw_khz=float(self.vars["f_sw_khz"].get()),
            E_p=float(self.vars["E_p"].get()),
            E_s=float(self.vars["E_s"].get()),
            delta_min_deg=float(self.vars["delta_min_deg"].get()),
            delta_max_deg=float(self.vars["delta_max_deg"].get()),
            delta_ref_deg=float(self.vars["delta_ref_deg"].get()),
            num_points=int(float(self.vars["num_points"].get())),
            max_harmonic=int(float(self.vars["max_harmonic"].get())),
            k_high=float(self.vars["k_high"].get()),
            k_low=float(self.vars["k_low"].get()),
            dLst_list_pct=dLst_tuple,
            L_pt_uH=float(self.vars["L_pt_uH"].get()),
            L_pc_uH=float(self.vars["L_pc_uH"].get()),
            C_pt_nF=float(self.vars["C_pt_nF"].get()),
            C_pc_nF=float(self.vars["C_pc_nF"].get()),
            L_st_uH=float(self.vars["L_st_uH"].get()),
            L_sc_uH=float(self.vars["L_sc_uH"].get()),
            C_st_nF=float(self.vars["C_st_nF"].get()),
            C_sc_nF=float(self.vars["C_sc_nF"].get()),
            r_pt=float(self.vars["r_pt"].get()),
            r_pc=float(self.vars["r_pc"].get()),
            r_st=float(self.vars["r_st"].get()),
            r_sc=float(self.vars["r_sc"].get()),
            r_C=float(self.vars["r_C"].get()),
            r_on=float(self.vars["r_on"].get()),
        )

    def auto_tune_c(self) -> None:
        try:
            caps = compute_resonant_caps_nF(
                float(self.vars["f_sw_khz"].get()),
                float(self.vars["L_pt_uH"].get()),
                float(self.vars["L_pc_uH"].get()),
                float(self.vars["L_st_uH"].get()),
                float(self.vars["L_sc_uH"].get()),
            )
            for k, v in caps.items():
                self.vars[k].set(f"{v:.3f}")
            self.update_plot()
        except Exception as exc:
            messagebox.showerror("Auto-Tune Error", str(exc))

    def update_plot(self) -> None:
        try:
            cfg = self._read_config()
            if cfg.delta_max_deg <= cfg.delta_min_deg:
                raise ValueError("δ max must be greater than δ min.")
            self.cfg = cfg
            self.last_data = run_sweep(cfg)
            render_figure(self.fig, cfg, self.last_data, plot_mode=self.plot_mode_var.get())
            self.canvas.draw()
            self._update_summary()
        except Exception as exc:
            messagebox.showerror("Simulation Error", str(exc))

    def _update_summary(self) -> None:
        curves: List[Dict[str, object]] = self.last_data.get("curves", [])  # type: ignore[assignment]
        lines = [
            f"{'Case':<24} | {'P_tr(δ_ref) [W]':>15} | {'ΔP_tr(δ_min) [W]':>16} | {'ΔP_tr(δ_max) [W]':>16}"
        ]
        lines.append("-" * 79)
        for c in curves:
            dLst = float(c["dLst_pct"])  # type: ignore[arg-type]
            k_lbl = str(c["k_label"]).replace("$", "")
            case_name = f"dLst={dLst:+.0f}%, {k_lbl}"
            dP = c["dP_tr_W"]
            lines.append(
                f"{case_name:<24} | {float(c['P_ref_W']):>15.2f} | {float(dP[0]):>16.3f} | {float(dP[-1]):>16.3f}"
            )
        self.summary_text.configure(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, "\n".join(lines))
        self.summary_text.configure(state=tk.DISABLED)

    def save_figure(self) -> None:
        init_dir = DEFAULT_SAVE_DIR if os.path.isdir(DEFAULT_SAVE_DIR) else os.getcwd()
        path = filedialog.asksaveasfilename(
            title="Save Figure",
            initialdir=init_dir,
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("PDF Document", "*.pdf"),
                ("SVG Vector", "*.svg"),
                ("EPS Vector", "*.eps"),
            ],
        )
        if not path:
            return
        try:
            dpi = int(float(self.dpi_var.get()))
            self.fig.savefig(path, dpi=dpi, bbox_inches="tight")
            messagebox.showinfo("Saved", f"Figure saved to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def export_csv(self) -> None:
        if not self.last_data:
            return
        init_dir = DEFAULT_SAVE_DIR if os.path.isdir(DEFAULT_SAVE_DIR) else os.getcwd()
        path = filedialog.asksaveasfilename(
            title="Export CSV",
            initialdir=init_dir,
            defaultextension=".csv",
            filetypes=[("CSV File", "*.csv")],
        )
        if not path:
            return
        try:
            delta_arr: np.ndarray = self.last_data["delta_deg"]  # type: ignore[assignment]
            dt_ns: np.ndarray = self.last_data["dt_ns"]  # type: ignore[assignment]
            curves: List[Dict[str, object]] = self.last_data["curves"]  # type: ignore[assignment]

            headers = ["delta_deg", "dt_ns"]
            for c in curves:
                tag = f"dLst_{float(c['dLst_pct']):+.0f}pct_{str(c['k_label']).replace('$', '').replace(' ', '_')}"
                headers.extend([f"dP_tr_W_{tag}", f"P_tr_W_{tag}", f"eff_pct_{tag}"])

            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                for i in range(len(delta_arr)):
                    row = [f"{delta_arr[i]:.4f}", f"{dt_ns[i]:.4f}"]
                    for c in curves:
                        row.extend(
                            [
                                f"{float(c['dP_tr_W'][i]):.6f}",
                                f"{float(c['P_tr_W'][i]):.6f}",
                                f"{float(c['eff_pct'][i]):.4f}",
                            ]
                        )
                    writer.writerow(row)
            messagebox.showinfo("Exported", f"CSV exported to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))


if __name__ == "__main__":
    app = DSLCCPhaseApp()
    app.mainloop()
