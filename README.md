# Quaternion Visualization System (Unified)

This package provides a **ready-to-run** Python module for a **live quaternion gesture visualization** in Jupyter, featuring:

- 3D unit-sphere with **n-th roots** of incoming quaternions
- **Heatmap density** of root positions (live)
- **Predictive smoothing** (EMA) lines
- **Raw markers** colored by confidence
- **Real-time suggestions** + **historical trails**
- **2D projection panel** (XY / XZ / YZ) synced with 3D
- **Multi-sensor support**
- **Performance optimizations**: batched plotting, optional downsampling, pre-allocated buffers

## Requirements

- Python 3.9+
- Jupyter Notebook / JupyterLab (for interactive display)
- `plotly`, `ipywidgets`, `numpy`

```bash
pip install numpy plotly ipywidgets
jupyter nbextension enable --py widgetsnbextension
```

## Quick Start (Jupyter)

```python
import numpy as np
from quaternion_viz_system import QuaternionVizSystem, make_brownian_imu_stream

# Create a few mock IMU streams (replace with your real streams)
imu_streams = [make_brownian_imu_stream(noise=0.03) for _ in range(2)]

viz = QuaternionVizSystem(
    n=3,                         # cube roots on the unit sphere
    imu_streams=imu_streams,     # list of callables returning [w,x,y,z]
    trail_len=120,               # history length for lines
    sequence_len=30,             # window for feature extraction (if extended)
    smoothing_alpha=0.25,        # EMA smoothing factor
    update_interval_s=0.05,      # ~20 FPS render
    downsample=1                 # visualize every sample; increase if streams are very fast
)

viz.start()

# To stop later:
# viz.stop()
```

## Notes

- The module is **hardware-agnostic** and uses standard Python + Plotly + ipywidgets.
- For use outside Jupyter, you'll see the figure object but not the live loop UI. We recommend Jupyter for the full experience.
- Replace the `make_brownian_imu_stream` with your sensor callback(s) for real data.
- If your stream rate is very high (e.g., >200 Hz), consider `downsample=2` or higher to reduce render load.

## File Overview
- `quaternion_viz_system.py` – main module with math, heatmap, and visualization class.
- `demo.ipynb` – tiny notebook showing how to run the visualizer with mock streams.

## License
MIT
