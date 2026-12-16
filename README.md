# Double-Sided LCC Phase-Error & Power-Variation GUI

Interactive simulator for analyzing transferred power variation ($\Delta P_{tr}$) vs. voltage phase difference ($\delta$) and synchronization error ($\Delta t$) in a Double-Sided LCC (DS-LCC) WPT system across multiple secondary inductance variations ($\Delta L_{st}$) and coupling coefficients ($k$).

## Live Web GUI (GitHub Pages)

Open directly in your browser:
- https://takachikasan.github.io/dslcc-phase-gui/

## Desktop Python GUI (Tkinter + Matplotlib)

### Requirements
```bash
pip install -r requirements.txt
```

### Run
```bash
python dslcc_phase_gui.py
```

### Features
- 4-mesh multi-harmonic steady-state DS-LCC circuit solver
- Dual X-axis plot: Voltage phase difference $\delta$ [deg] (bottom) and Synchronization error $\Delta t$ [ns] (top)
- Sweep over $\Delta L_{st}$ (e.g. `-10%, 0%, +10%`) and High/Low coupling $k$
- Auto-tune resonant capacitors ($C_{pt}, C_{pc}, C_{st}, C_{sc}$)
- Switchable plot modes: $\Delta P_{tr}$ [W], $P_{tr}$ [W], Efficiency $\eta$ [%]
- High-resolution figure export (PNG / PDF / SVG / EPS) and CSV export
