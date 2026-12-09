"""Plots and interactive structure overlays for lecture 6."""

import math

import matplotlib.pyplot as plt
import numpy as np


def plot_sgd_paths(paths):
    p = np.linspace(-2.5, 4.5, 250)
    fig, ax = plt.subplots()
    ax.plot(p, (p - 1)**2, color='0.45', label='Squared error for target 1')
    for lr, path in paths.items():
        ax.plot(path, (np.asarray(path) - 1)**2, 'o--', label=f'{len(path)-1} SGD steps, lr={lr}')
    ax.scatter([1], [0], marker='*', color='black', label='Minimum')
    ax.set(xlabel='Prediction p', ylabel='MSE')
    ax.legend()
    plt.show()


def plot_sine_fits(x, steps_to_draw, runs):
    """Compare losses and snapshots using one color per training configuration."""
    loss_fig, history = plt.subplots(figsize=(8, 3), layout='constrained')
    cols = min(3, len(steps_to_draw))
    rows = math.ceil(len(steps_to_draw) / cols)
    fit_fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.6 * rows),
                                 sharex=True, sharey=True, squeeze=False, layout='constrained')
    fit_axes = dict(zip(steps_to_draw, axes.flat))
    for ax in list(axes.flat)[len(steps_to_draw):]:
        ax.remove()
    for step, ax in fit_axes.items():
        ax.plot(x, np.sin(x), 'k--', linewidth=1.5, zorder=5)
        ax.set(title=f'{step:,} SGD updates', ylim=(-1.5, 1.5))

    for (lr, clip), (losses, predictions) in runs.items():
        label = f"lr={lr}, {clip or 'no'} clipping"
        if not math.isfinite(losses[-1]):
            label += f" (diverged at {len(losses) - 1})"
        line, = history.semilogy(losses, label=label)
        for step, prediction in predictions.items():
            fit_axes[step].plot(x, prediction, color=line.get_color())

    history.set_xscale('symlog', linthresh=10)
    history.set(xlabel='Completed SGD updates', ylabel='Training MSE')
    history.legend(ncol=2)
    fit_fig.supxlabel('Input x')
    fit_fig.supylabel('Prediction')
    plt.show()


def plot_cached_attention(names, full_weights, cached_row):
    """Show the full causal matrix and the final row from cached decoding."""
    full = np.ma.masked_array(full_weights, mask=np.triu(np.ones_like(full_weights, dtype=bool), k=1))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
    colors = plt.cm.Blues.with_extremes(bad='#e4e6e8')
    for ax, weights in zip(axes, (full, cached_row)):
        ax.imshow(weights, cmap=colors, vmin=0, vmax=1, interpolation='nearest')
        for (i, j), weight in np.ndenumerate(np.ma.getdata(weights)):
            if not np.ma.is_masked(weights[i, j]):
                ax.text(j, i, f'{weight:.2f}', ha='center', va='center',
                        color='white' if weight > 0.55 else 'black')
        ax.tick_params(length=0)
        ax.set_ylabel('Query token')

    axes[0].set(title='Without cache · recompute all rows',
                xticks=range(len(names)), xticklabels=names, yticks=range(len(names)), yticklabels=names,
                xlabel='Key / value token')
    axes[1].set(title='With cache · compute one row',
                xticks=range(len(names)), yticks=[0], yticklabels=names[-1:],
                xticklabels=[name + '\n' + origin for name, origin in
                             zip(names, ['cached'] * (len(names) - 1) + ['new'])],
                xlabel='Key / value token')
    plt.show()


def plot_finetuning_losses(full_losses, lora_losses):
    """Compare masked-token training loss at each optimizer update."""
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(7, 3.2), layout='constrained')
    for losses, label, style in [(full_losses, 'Full fine-tuning', 'o-'), (lora_losses, 'LoRA', 's--')]:
        ax.plot(range(1, len(losses) + 1), losses, style, label=label, markersize=4)
    ax.set(xlabel='Adam update', ylabel='Masked-token cross-entropy')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    plt.show()


def show_structures(reference, before, after, lora=None):
    """Overlay each aligned prediction on the reference in linked cartoon views."""
    import py3Dmol
    from IPython.display import HTML, display

    panels = [('Before fine-tuning', before), ('Full fine-tuning', after)]
    if lora is not None:
        panels.append(('LoRA', lora))
    width = 864  # Divides evenly into two or three WebGL viewports.
    titles = ''.join(
        f'<span style="flex:1"><b>{label}</b> · Cα RMSD {rmsd:.2f} Å</span>'
        for label, (_, rmsd) in panels
    )
    display(HTML(f"""
    <div style="width:{width}px;max-width:100%;font-family:sans-serif">
      <p><b style="color:#2268a0">Blue</b> · ESM-2 prediction &emsp;
         <b style="color:#666">Gray</b> · {reference.name}</p>
      <div style="display:flex;text-align:center">{titles}</div>
    </div>"""))
    view = py3Dmol.view(width=width, height=350, viewergrid=(1, len(panels)), linked=True)
    for column, (_, (prediction, _rmsd)) in enumerate(panels):
        panel = (0, column)
        view.addModel(reference.pdb, 'pdb', viewer=panel)
        view.addModel(prediction, 'pdb', viewer=panel)
        view.setStyle({'model': 0}, {'cartoon': {'arrows': True, 'color': '#a0a5aa'}}, viewer=panel)
        view.setStyle({'model': 1}, {'cartoon': {'arrows': True, 'color': '#277ab5'}}, viewer=panel)
    view.zoomTo({'model': 0})
    view.zoom(0.9)
    view.show()


def show_prediction(prediction):
    """Display a single predicted structure as a cartoon."""
    import py3Dmol

    view = py3Dmol.view(width=432, height=320)
    view.addModel(prediction, 'pdb')
    view.setStyle({}, {'cartoon': {'arrows': True, 'color': '#277ab5'}})
    view.zoomTo()
    view.show()
