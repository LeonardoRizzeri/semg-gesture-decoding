from __future__ import annotations

from sklearn.metrics import confusion_matrix
import numpy as np


def plot_results(output, metrics, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = metrics.groupby(['variant', 'protocol'])[
        ['accuracy', 'balanced_accuracy', 'macro_f1', 'cohen_kappa', 'movement_accuracy']].agg(['mean', 'std'])
    summary.to_csv(output / 'summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, protocol, title in zip(axes, ['course_pure', 'continuous'],
                                   ['Benchmark: finestre pure 200 ms', 'Flusso continuo: incluse transizioni']):
        table = metrics[metrics.protocol == protocol].groupby('variant')['balanced_accuracy'].agg(['mean', 'std'])
        table['std'] = table['std'].fillna(0)
        ax.bar(table.index, table['mean'], yerr=table['std'], capsize=5, color='#287d8e')
        for j, value in enumerate(table['mean']): ax.text(j, value + .02, f'{100 * value:.1f}%', ha='center')
        ax.set_title(title); ax.set_ylim(0, 1); ax.set_ylabel('Balanced accuracy: media +/- SD soggetti')
    fig.tight_layout(); fig.savefig(output / 'comparison.png', dpi=180); plt.close(fig)
    for variant in metrics.variant.unique():
        matrices = []
        for folder in output.glob(f'S*/{variant}'):
            path = folder / 'test_predictions.npz'
            if not path.exists(): continue
            with np.load(path) as a:
                mask = a['pure_window_mask']
                matrices.append(confusion_matrix(a['true'][mask], a['pred'][mask],
                                                 labels=range(cfg.classes), normalize='true'))
        if not matrices: continue
        mean = np.mean(matrices, axis=0)
        np.save(output / f'{variant}_mean_confusion.npy', mean)
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(mean, cmap='Blues', vmin=0, vmax=1)
        ax.set(xticks=range(cfg.classes), yticks=range(cfg.classes), xlabel='Predizione', ylabel='Vera classe',
               title=f'{variant}: confusion matrix media, finestre pure')
        fig.colorbar(im, ax=ax); fig.tight_layout()
        fig.savefig(output / f'{variant}_confusion.png', dpi=180); plt.close(fig)
