from pathlib import Path

import numpy as np


def save_gif(path, states, actions, mines, won, timeout, policy_label="Minesweeper"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    path = Path(path)
    if path.suffix.lower() != ".gif":
        raise ValueError("Video output path must use the .gif extension")
    if not states or len(states) != len(actions) or mines is None:
        raise ValueError("A completed game with board states is required to save a GIF")

    path.parent.mkdir(parents=True, exist_ok=True)
    colors = ["#263238", "#f4f1de"]
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.subplots_adjust(left=0.08, right=0.92, top=0.84, bottom=0.08)
    image = ax.imshow(np.zeros((9, 9)), cmap=ListedColormap(colors), vmin=0, vmax=1)
    ax.set_xticks(np.arange(-0.5, 9, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 9, 1), minor=True)
    ax.grid(which="minor", color="#455a64", linewidth=1)
    ax.tick_params(which="both", bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    selection = Rectangle((-0.5, -0.5), 1, 1, fill=False, edgecolor="#ff9800", linewidth=3)
    ax.add_patch(selection)
    labels = [
        ax.text(column, row, "", ha="center", va="center",
                color="#263238", fontsize=13, fontweight="bold")
        for row in range(9)
        for column in range(9)
    ]
    title = ax.set_title("")
    mine_markers = []

    def draw(frame):
        state = states[frame].reshape(9, 9)
        display = (state != 0).astype(np.uint8)
        image.set_data(display)
        for cell, label in enumerate(labels):
            clue = int(state.flat[cell]) - 1
            label.set_text(str(clue) if clue >= 0 else "")
        for mine_marker in mine_markers:
            mine_marker.remove()
        mine_markers.clear()
        action = actions[frame]
        selection.set_xy((action % 9 - 0.5, action // 9 - 0.5))
        if frame == len(states) - 1:
            for mine in mines:
                mine_markers.append(
                    ax.scatter(mine % 9, mine // 9, marker="x", s=90,
                               color="#b71c1c", linewidths=2)
                )
            result = "Won" if won else "Timed out" if timeout else "Hit a mine"
            title.set_text(
                f"{policy_label} | {result} | {int(np.count_nonzero(state))}/71 safe"
            )
        else:
            title.set_text(
                f"{policy_label} | Move {frame + 1} | "
                f"{int(np.count_nonzero(state))}/71 safe"
            )
        return [image, selection, title, *labels, *mine_markers]

    animation = FuncAnimation(fig, draw, frames=len(states), interval=500, blit=False)
    animation.save(path, writer=PillowWriter(fps=2))
    plt.close(fig)
