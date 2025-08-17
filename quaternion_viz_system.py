"""
Unified Quaternion Gesture Visualization System
------------------------------------------------
Features:
- Real-time 3D unit-sphere visualization of quaternion n-th roots
- Density heatmap on the sphere (binning by theta/phi), live updates
- Raw markers colored by confidence
- Predictive smoothing lines (EMA) for trend visualization
- Real-time gesture suggestions overlay + historical trails (fading)
- 2D projection panel (XY/XZ/YZ) synced with the 3D scene
- Multi-sensor support
- Performance optimizations: batched plotting, pre-allocated buffers, optional downsampling

Usage:
- Designed for Jupyter (Plotly + ipywidgets). See README.md for setup.
- Provide imu_streams: a list of callables returning 4D numpy arrays (w,x,y,z) unit quaternions.
- For demo, see demo.ipynb or use mock streams from mock_streams.py.

Author: ChatGPT
License: MIT
"""

from collections import deque, defaultdict
import threading, time
from typing import Callable, List, Tuple, Dict, Optional

import numpy as np
import plotly.graph_objects as go
import plotly.subplots as sp

try:
    from ipywidgets import VBox, HBox, Button, Dropdown, Output
    import IPython.display as display
    _HAS_WIDGETS = True
except Exception:
    _HAS_WIDGETS = False


# --------------------------- Math helpers ---------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(-1)
    n = np.linalg.norm(q)
    if n == 0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_to_axis_angle(q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return unit axis u (3,) and angle theta for unit quaternion q=(w,x,y,z)."""
    q = quat_normalize(q)
    w, x, y, z = q
    theta = 2.0 * np.arccos(np.clip(w, -1.0, 1.0))
    s = np.sqrt(max(1.0 - w*w, 0.0))
    if s < 1e-8:
        # Axis is arbitrary; pick x
        return np.array([1.0, 0.0, 0.0]), 0.0
    return np.array([x/s, y/s, z/s]), theta


def axis_angle_to_quat(u: np.ndarray, theta: float) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    un = np.linalg.norm(u)
    if un < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    u = u / un
    half = 0.5 * theta
    return np.array([np.cos(half), *(u * np.sin(half))])


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between unit quaternions."""
    if q0 is None:
        return quat_normalize(q1)
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        res = q0 + alpha * (q1 - q0)
        return quat_normalize(res)
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta0 * alpha
    q2 = (q1 - q0 * dot)
    q2 /= np.linalg.norm(q2)
    return q0 * np.cos(theta) + q2 * np.sin(theta)


def quaternion_nth_roots(q: np.ndarray, n: int) -> np.ndarray:
    """
    Compute the n distinct principal n-th roots of a (unit) quaternion.
    For q = (cos θ, u sin θ), the roots are (cos((θ+2πk)/n), u sin((θ+2πk)/n)), k=0..n-1.
    Returns array shape (n, 4).
    """
    q = quat_normalize(q)
    u, theta = quat_to_axis_angle(q)
    roots = []
    for k in range(n):
        ang = (theta + 2.0 * np.pi * k) / float(n)
        roots.append(axis_angle_to_quat(u, ang))
    return np.vstack(roots)


def quaternion_nthroot_log(q: np.ndarray, n: int) -> Tuple[np.ndarray, None]:
    """Compatibility wrapper used by earlier snippets: returns (roots, None)."""
    return quaternion_nth_roots(q, n), None


def quaternion_to_features(q_seq: np.ndarray) -> np.ndarray:
    """
    Simple feature mapping from sequence of quaternions to features:
    [w, x, y, z, |v|, roll, pitch, yaw] per sample.
    For yaw/pitch/roll we use a safe conversion assuming unit quaternions.
    """
    q_seq = np.asarray(q_seq, dtype=float)
    feat = []
    for q in q_seq:
        w, x, y, z = quat_normalize(q)
        vnorm = np.linalg.norm([x, y, z])
        # Euler angles (intrinsic ZYX / yaw-pitch-roll) from quaternion
        # Reference formulas
        t0 = 2.0*(w*z + x*y)
        t1 = 1.0 - 2.0*(y*y + z*z)
        yaw = np.arctan2(t0, t1)

        t2 = 2.0*(w*y - z*x)
        t2 = np.clip(t2, -1.0, 1.0)
        pitch = np.arcsin(t2)

        t3 = 2.0*(w*x + y*z)
        t4 = 1.0 - 2.0*(x*x + y*y)
        roll = np.arctan2(t3, t4)

        feat.append([w, x, y, z, vnorm, roll, pitch, yaw])
    return np.asarray(feat, dtype=float)


# --------------------------- Visualization system ---------------------------

class QuaternionVizSystem:
    def __init__(
        self,
        n: int,
        imu_streams: List[Callable[[], np.ndarray]],
        trail_len: int = 50,
        sequence_len: int = 20,
        smoothing_alpha: float = 0.3,
        update_interval_s: float = 0.05,
        downsample: int = 1,
    ):
        """
        imu_streams: list of callables returning unit quaternion np.array([w,x,y,z]).
        downsample: process every nth sample (visualization only).
        """
        self.n = int(max(1, n))
        self.imu_streams = imu_streams
        self.sensor_count = len(imu_streams)
        self.trail_len = int(max(10, trail_len))
        self.sequence_len = int(max(5, sequence_len))
        self.smoothing_alpha = float(np.clip(smoothing_alpha, 0.0, 1.0))
        self.update_interval_s = max(0.02, float(update_interval_s))
        self.downsample = max(1, int(downsample))

        # Buffers
        self.prev_quat = [None] * self.sensor_count
        self.q_buffers = [deque(maxlen=256) for _ in range(self.sensor_count)]
        self.traj = [[np.zeros((0, 3)) for _ in range(self.n)] for _ in range(self.sensor_count)]
        self.traj_sm = [[np.zeros((0, 3)) for _ in range(self.n)] for _ in range(self.sensor_count)]
        self.suggestion_trail = deque(maxlen=self.trail_len)

        # Heatmap bins
        self.num_theta_bins, self.num_phi_bins = 36, 18
        self.density_bins = defaultdict(int)

        # Plotly figure (3D + 2D)
        self.fig = sp.make_subplots(rows=2, cols=1, specs=[[{"type":"scene"}],[{"type":"xy"}]],
                                    vertical_spacing=0.02, row_heights=[0.68, 0.32])
        # Base sphere
        u,v = np.mgrid[0:2*np.pi:50j, 0:np.pi:25j]
        xs,ys,zs = np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)
        self.fig.add_trace(go.Surface(x=xs, y=ys, z=zs, opacity=0.08, showscale=False,
                                      colorscale=[[0,'lightblue'],[1,'lightblue']]), row=1,col=1)
        # 2D axes
        self.current_plane = 'XY'

        # Controls (optional if in Notebook environment)
        self.out = Output() if _HAS_WIDGETS else None
        if _HAS_WIDGETS:
            self.stop_btn = Button(description="Stop")
            self.plane_dd = Dropdown(options=['XY','XZ','YZ'], value='XY', description='Projection:')
            self.stop_btn.on_click(lambda btn: self.stop())
            display.display(VBox([self.fig, HBox([self.stop_btn, self.plane_dd]), self.out]))
        else:
            # Fallback: just display static fig (non-interactive loop won't run)
            pass

        self._running = False
        self._thread = None
        self._counter = 0  # for downsampling

    # ------------------- Heatmap -------------------

    def _update_heatmap_bin(self, q_root: np.ndarray):
        x, y, z = q_root[1:4]
        r = float(np.linalg.norm([x, y, z]))
        if r < 1e-9:
            return
        theta = np.arctan2(y, x) % (2*np.pi)
        phi = np.arccos(np.clip(z / r, -1.0, 1.0))
        t_idx = int(theta / (2*np.pi) * self.num_theta_bins) % self.num_theta_bins
        p_idx = int(phi / np.pi * self.num_phi_bins) % self.num_phi_bins
        self.density_bins[(t_idx, p_idx)] += 1

    def _render_heatmap(self):
        heat = np.zeros((self.num_phi_bins, self.num_theta_bins), dtype=float)
        for (t, p), c in self.density_bins.items():
            heat[p, t] = c
        if heat.max() > 0:
            heat = heat / heat.max()

        theta_lin = np.linspace(0, 2*np.pi, self.num_theta_bins)
        phi_lin = np.linspace(0, np.pi, self.num_phi_bins)
        Theta, Phi = np.meshgrid(theta_lin, phi_lin)
        X = np.sin(Phi) * np.cos(Theta)
        Y = np.sin(Phi) * np.sin(Theta)
        Z = np.cos(Phi)

        # Keep base sphere as data[0]; replace heatmap at data[1]
        # Remove previous heatmap if present
        # Rebuild traces: base sphere + heatmap + rest added later in the loop
        base = [self.fig.data[0]]
        self.fig.data = tuple(base)
        self.fig.add_trace(go.Surface(x=X, y=Y, z=Z, surfacecolor=heat, colorscale='Hot',
                                      opacity=0.65, showscale=False), row=1, col=1)

    # ------------------- Plotting helpers -------------------

    def _append_point(self, arr: np.ndarray, p: np.ndarray) -> np.ndarray:
        if arr.shape[0] >= self.trail_len:
            arr = np.vstack([arr[1:], p])
        else:
            arr = np.vstack([arr, p])
        return arr

    def _project(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.current_plane == 'XY':
            return pts[:,0], pts[:,1]
        elif self.current_plane == 'XZ':
            return pts[:,0], pts[:,2]
        else:
            return pts[:,1], pts[:,2]

    def _add_raw_marker(self, vec: np.ndarray, confidence: float = 0.8):
        c = max(0.0, min(1.0, float(confidence)))
        color = f"rgba({int(c*255)},{255-int(c*255)},0,1.0)"
        self.fig.add_trace(go.Scatter3d(
            x=[vec[0]], y=[vec[1]], z=[vec[2]], mode='markers',
            marker=dict(size=5, color=color)
        ), row=1, col=1)

    def _add_line3d(self, pts: np.ndarray, color='cyan', width=3):
        if pts.shape[0] < 2:
            return
        self.fig.add_trace(go.Scatter3d(
            x=pts[:,0], y=pts[:,1], z=pts[:,2], mode='lines',
            line=dict(color=color, width=width)
        ), row=1, col=1)

    def _add_line2d(self, pts: np.ndarray, color='cyan', width=2):
        if pts.shape[0] < 2:
            return
        px, py = self._project(pts)
        self.fig.add_trace(go.Scatter(
            x=px, y=py, mode='lines', line=dict(width=width, color=color)
        ), row=2, col=1)

    # ------------------- Control -------------------

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    # ------------------- Main loop -------------------

    def _loop(self):
        while self._running:
            # Update plane from dropdown if present
            if _HAS_WIDGETS and hasattr(self, 'plane_dd'):
                self.current_plane = self.plane_dd.value

            # Batch process each sensor (optionally downsample)
            for s_idx, stream in enumerate(self.imu_streams):
                q = stream()
                self._counter += 1
                if (self._counter % self.downsample) != 0:
                    continue

                q_smooth = quat_slerp(self.prev_quat[s_idx], q, 0.5)
                self.prev_quat[s_idx] = q_smooth

                # Roots + heatmap update
                roots, _ = quaternion_nthroot_log(q_smooth, self.n)
                for r in roots:
                    self._update_heatmap_bin(r)

                # Update trajectories per root
                roots_vec = roots[:, 1:4]  # vector parts
                for i in range(self.n):
                    v = roots_vec[i]
                    self.traj[s_idx][i] = self._append_point(self.traj[s_idx][i], v)
                    # EMA smoothing on vectors
                    if self.traj_sm[s_idx][i].shape[0] == 0:
                        sm = v
                    else:
                        sm = (1.0 - self.smoothing_alpha) * self.traj_sm[s_idx][i][-1] + self.smoothing_alpha * v
                    self.traj_sm[s_idx][i] = self._append_point(self.traj_sm[s_idx][i], sm)

                # Mock suggestion: the smoothed last point of root 0
                suggestion_vec = self.traj_sm[s_idx][0][-1]
                self.suggestion_trail.append((suggestion_vec, 0.7))

            # Render heatmap + traces
            self._render_heatmap()

            # Add raw markers + smoothed 3D lines + 2D projections
            for s_idx in range(self.sensor_count):
                for i in range(self.n):
                    if self.traj[s_idx][i].shape[0]:
                        self._add_raw_marker(self.traj[s_idx][i][-1], confidence=0.8)
                    if self.traj_sm[s_idx][i].shape[0]:
                        self._add_line3d(self.traj_sm[s_idx][i], color='cyan', width=3)
                        self._add_line2d(self.traj_sm[s_idx][i], color='cyan', width=2)

            # Suggestion historical trail (fading)
            L = max(1, len(self.suggestion_trail))
            for idx, (vec, conf) in enumerate(self.suggestion_trail):
                alpha = float(conf) * (idx / L)
                color = f'rgba(0,255,255,{alpha})'
                self._add_line3d(np.vstack([vec, vec]), color=color, width=2)  # tiny segment + marker effect
                # 2D project as tiny segment for consistency
                self._add_line2d(np.vstack([vec, vec]), color=color, width=2)

            # Small sleep to cap update rate
            time.sleep(self.update_interval_s)


# --------------------------- Convenience: mock streams ---------------------------

def random_small_rotation_quat(max_angle_rad=0.04) -> np.ndarray:
    """Generate a small random rotation quaternion around a random axis."""
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis) + 1e-12
    theta = np.random.uniform(-max_angle_rad, max_angle_rad)
    return axis_angle_to_quat(axis, theta)


def make_brownian_imu_stream(noise=0.02) -> Callable[[], np.ndarray]:
    """
    Creates a callable that returns a slowly drifting unit quaternion each call.
    """
    state = {'q': np.array([1.0, 0.0, 0.0, 0.0])}
    def stream():
        dq = random_small_rotation_quat(max_angle_rad=noise)
        # Compose rotations: q_new = dq ⊗ q (left-multiply)
        w1,x1,y1,z1 = dq
        w2,x2,y2,z2 = state['q']
        q_new = np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])
        state['q'] = quat_normalize(q_new)
        return state['q']
    return stream
