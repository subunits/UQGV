import numpy as np
import time
from collections import deque
import plotly.graph_objs as go
from plotly.subplots import make_subplots

# Quaternion helper functions
def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def quaternion_to_axis_angle(q):
    w, x, y, z = q / np.linalg.norm(q)
    angle = 2 * np.arccos(w)
    s = np.sqrt(1 - w*w)
    if s < 1e-8:
        axis = np.array([1, 0, 0])
    else:
        axis = np.array([x, y, z]) / s
    return axis, angle

# Visualization class
class QuaternionVisualizer:
    def __init__(self, history_len=200):
        self.history = deque(maxlen=history_len)
        self.fig = make_subplots(rows=1, cols=2, specs=[[{'type':'scatter3d'}, {'type':'scatter'}]],
                                 subplot_titles=("3D Quaternion Orientation", "2D Projection"))
        self.fig.update_layout(height=600, width=1000)

    def update(self, q):
        axis, angle = quaternion_to_axis_angle(q)
        self.history.append((axis, angle))

        xs = [a[0][0] for a in self.history]
        ys = [a[0][1] for a in self.history]
        zs = [a[0][2] for a in self.history]
        angles = [a[1] for a in self.history]

        # 3D trace
        self.fig.data = []
        self.fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="lines+markers",
            marker=dict(size=4, color=angles, colorscale="Viridis"),
            line=dict(width=2, color="blue")
        ), row=1, col=1)

        # 2D projection
        self.fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines+markers",
            marker=dict(size=4, color=angles, colorscale="Viridis"),
            line=dict(width=2, color="blue")
        ), row=1, col=2)

    def show(self):
        self.fig.show()

# Demo run
if __name__ == "__main__":
    viz = QuaternionVisualizer()

    # Simulate quaternion stream (rotation about z-axis)
    for t in np.linspace(0, 4*np.pi, 100):
        q = np.array([np.cos(t/2), 0, 0, np.sin(t/2)])
        viz.update(q)

    viz.show()
