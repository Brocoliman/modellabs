import torch
import torch.nn as nn

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons

def visualize(model, arrows_func, trajectory, target, T, y):
    # Create uniform grid
    lim = 2.2
    resolution = 25

    coords = torch.linspace(-lim, lim, resolution)
    X, Y = torch.meshgrid(coords, coords, indexing='xy')
    grid = torch.stack([X.flatten(), Y.flatten()], dim=1)

    # Precompute score fields
    device = 'cpu'
    grid = grid.to(device)
    scores = torch.zeros((T + 1, len(grid), 2))

    if isinstance(model, nn.Module): model.eval()
    with torch.no_grad():
        for t in range(1, T + 1):
            times = torch.full((len(grid),), t, device=device)
            arrows = arrows_func(model(grid, times, y), t)

            arrows = arrows / (arrows.norm(dim=1, keepdim=True) + 1e-8) / 10
            # score = score / 20

            scores[t] = arrows.cpu()

    scores = scores.numpy()
    X, Y = X.numpy(), Y.numpy()

    # Initialize figure
    fig, ax = plt.subplots(figsize=(8, 9))
    fig.subplots_adjust(bottom=0.2)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.grid(alpha=0.15)

    # Initialize scatter plots
    target_plot = ax.scatter(
        *target.T,
        s=10, c='red', alpha=0.35, label='Target'
    )

    generated_plot = ax.scatter(
        *trajectory[T].T,
        s=10, c='royalblue', alpha=0.7, label='Generated'
    )

    # Initialize score field
    quiver = ax.quiver(
        X, Y,
        scores[T, :, 0].reshape(X.shape),
        scores[T, :, 1].reshape(Y.shape),
        color='black', alpha=0.5,
        angles='xy', scale_units='xy', scale=0.8,
        width=0.003
    )

    title = ax.set_title(f'Score field at t = {T}')
    ax.legend()

    # Timestep slider
    slider_ax = fig.add_axes([0.2, 0.12, 0.65, 0.03])
    slider = Slider(
        slider_ax, 't',
        valmin=0, valmax=T,
        valinit=T, valstep=1
    )

    # Display checkboxes
    check_ax = fig.add_axes([0.35, 0.01, 0.3, 0.09])
    checks = CheckButtons(
        check_ax,
        ['Original target', 'Score field'],
        [True, True]
    )

    # Update existing graphical objects
    def update(_=None):
        t = int(slider.val)
        show_target, show_score = checks.get_status()

        generated_plot.set_offsets(trajectory[t])
        target_plot.set_visible(show_target)

        quiver.set_visible(show_score and t > 0)

        if show_score and t > 0:
            quiver.set_UVC(
                scores[t, :, 0],
                scores[t, :, 1]
            )

        title.set_text(f'Score field at t = {t}')
        fig.canvas.draw_idle()

    # Register callbacks
    slider.on_changed(update)
    checks.on_clicked(update)

    plt.show()
        