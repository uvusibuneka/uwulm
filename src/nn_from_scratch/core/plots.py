import numpy as np
import plotly.graph_objects as go


def plot_scatter_3d(
    points: np.ndarray,
    labels: np.ndarray,
    output_path: str,
    title: str = "Embeddings 3D",
):
    """Save a generic 3D scatter of precomputed 3D points."""
    labels = np.asarray(labels)
    fig = go.Figure()
    for cls in np.unique(labels):
        mask = labels == cls
        fig.add_trace(
            go.Scatter3d(
                x=points[mask, 0],
                y=points[mask, 1],
                z=points[mask, 2],
                mode="markers",
                marker={"size": 3, "opacity": 0.6},
                name=str(cls),
            )
        )
    fig.update_layout(title=title, margin={"l": 0, "r": 0, "b": 0, "t": 40})
    fig.write_html(output_path)
    return fig
