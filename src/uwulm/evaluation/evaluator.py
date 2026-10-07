# src/uwulm/evaluation/plots.py
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def plot_tsne_3d(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: str,
    perplexity: float = 30.0,
    title: str = "t-SNE 3D",
):
    """
    Строит 3D scatter через Plotly.

    embeddings : (n_samples, n_features) — высокомерные эмбеддинги
    labels : (n_samples,) — метки классов (0/1)
    output_path : куда сохранить .html
    """
    from .tsne import tsne  # наш numpy-tsne

    Y = tsne(embeddings, n_components=3, perplexity=perplexity)

    labels = np.asarray(labels)
    color_map = {0: "tab:blue", 1: "tab:red"}
    name_map = {0: "non-toxic", 1: "toxic"}

    fig = go.Figure()

    for cls in np.unique(labels):
        mask = labels == cls
        fig.add_trace(
            go.Scatter3d(
                x=Y[mask, 0],
                y=Y[mask, 1],
                z=Y[mask, 2],
                mode="markers",
                marker=dict(size=3, color=color_map.get(cls, "gray"), opacity=0.6),
                name=name_map.get(cls, str(cls)),
            )
        )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="t-SNE 1",
            yaxis_title="t-SNE 2",
            zaxis_title="t-SNE 3",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    fig.write_html(output_path)
    return fig
