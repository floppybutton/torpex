# Torpex — Torpedo Room 3D Visualizer & Engineering Salvo Simulator

Torpex is an interactive 3D submarine torpedo room visualization and coupled transient physics simulator built with Python, Streamlit, and Three.js. It models single-tube launch sequences, multi-round salvos, reloads, and hardware trade studies using **US Customary System (USCS)** engineering units (`ft`, `in`, `lb`, `ft³`, `gal`, `psi`, `kpsi`, `gpm`, `scfm`, `°F`, `ft/s`).

## Features

### Interactive 3D Torpedo Room Viewer
- **Three navigation modes:**
  - **Orbit:** Drag to rotate, right-drag/Shift-drag to pan, scroll to zoom.
  - **Flythrough:** Free 3D movement (`W/A/S/D`, `Space`/`Ctrl`, `Shift` boost, scroll to adjust speed) with optional pointer-lock mouse look.
  - **Avatar:** First-person walk-around mode with crouch (`Ctrl`/`C`) and full collision detection against the hull, bulkheads, stow racks, launch console, and angled tubes.
- **Detailed room modeling:** Four ±5° angled torpedo tubes integrated into a continuous teardrop bow hull, sliding hull-conforming muzzle doors, brushed brass breeches, connected forward/aft stowage racks (32 stowed weapons), watertight machinery-grey bulkheads, diamondplate deck, dual-sided seafoam-green interior / translucent glass exterior hull and overhead, prismatic-covered fluorescent lighting, and a live animated launch console readout.
- **60 FPS macro playback:** Play, pause, scrub, and adjust playback speed (`1x`–`50x`) for animated `Full Salvo`, `Prep`, `Fire`, and `Reload` sequences showing weapon transfers, ramming, firing, tube seawater fill, door motion, active piping flow glow, and impulse tank pressure changes.

### Coupled Transient Physics & Salvo Engine
- **Pneumatics & thermodynamics:** Polytropic high-pressure air bank and dual impulse tank dynamics with thermal relaxation, choked/subsonic compressible orifice flow, and compressor recharge.
- **ATP / Water-ram ejection:** Dynamic weapon acceleration, hydrodynamic drag, added mass, guide-rail friction, annular bypass leakage, and regulated peak ejection pressure.
- **Hydraulics, flood & drain:** Bladder accumulator N₂ gas law, HPU recharge, parabolic centrifugal pump curves solved against Haaland/Darcy-Weisbach pipe friction and valve `Cv`, configurable muzzle valve opening modifiers/floors, and single-weapon hydraulic loader serialization.
- **Per-branch pipe routing:** 26 independently editable header and per-tube pipe run lengths (`ft`) to evaluate real-world routing asymmetry without modifying the 3D geometry.

### Engineering Optimizers & Telemetry
- **Optimize Salvo (Current Hardware):** Evaluates firing sequence priorities, reload round allocations, concurrent prep limits, and inter-tube delays while keeping physical hardware and pipe runs fixed.
- **Optimize Physical Conditions:** Tunes pipe diameters, operating pressures, and pump/compressor capacities within user-configurable min/max envelopes and peak-G limits while holding all 26 pipe run lengths fixed.
- **Interactive Telemetry:** ECharts reservoir pressure/temperature (`psi` / `°F`), per-tube pressure and seawater fill (`psia` / `%`), salvo & reload Gantt chart (highlighting hydraulic loader queue waits), and launch event logs.
- **Unbounded Parameter Editor:** 8 tabbed parameter panels backed by `config/manifest.yaml` with JSON manifest export and one-click reset to defaults.

## Project Structure

```text
torpex/
├── config/
│   ├── config_manager.py     # Configuration loader & schema models
│   ├── manifest_loader.py    # YAML/JSON manifest parser
│   └── manifest.yaml         # Default engineering parameters (USCS)
├── core/
│   ├── components.py         # Tube, tank, pipe, gas vessel, and accumulator models
│   └── physics.py            # Hydrostatics, Haaland/Darcy-Weisbach, compressible flow, pumps
├── sim/
│   ├── engine.py             # High-level steady-state and salvo calculation entry points
│   ├── simulation.py         # Analytical launch & salvo timing estimators
│   ├── transient.py          # Coupled time-domain ODE salvo solver & 3D animation keyframes
│   └── optimizer.py          # Salvo schedule and physical parameter optimizers
├── ui/
│   ├── dashboard.py          # Streamlit engineering dashboard, parameter editor & ECharts
│   └── torpedo_viewer.py     # 3D room geometry builder & Three.js CCv2 interactive viewer
├── tests/
│   ├── test_engine.py
│   ├── test_optimizer.py
│   ├── test_physics.py
│   └── test_transient.py
└── requirements.txt
```

## Getting Started

### Prerequisites
- Python 3.10+
- `streamlit >= 1.57` (required for `st.components.v2` and `st.echarts_chart`)
- `plotly`, `numpy`, `pandas`

### Installation

```powershell
git clone https://github.com/floppybutton/torpex.git
cd torpex
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install "streamlit>=1.57" plotly numpy pandas
```

### Run the Dashboard

```powershell
streamlit run ui/dashboard.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

### Run the Test Suite

```powershell
python -m unittest discover -s tests -v
```

## Configuration

All physical constants, reservoir volumes, valve coefficients, actuator volumes, handling speeds, and 26 pipe run lengths live in `config/manifest.yaml` and can be edited either directly in that file or from the bottom parameter tabs in the Streamlit dashboard.
