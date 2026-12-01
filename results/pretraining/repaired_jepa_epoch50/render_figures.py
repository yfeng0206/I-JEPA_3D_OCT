"""Regenerate the packaged plots with Python, NumPy and Matplotlib."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
DATA, FIGURES = ROOT / 'data', ROOT / 'figures'
COLORS = dict(shared='#64748b', random='#0072B2', centroid='#009E73', cover='#D55E00')
LABELS = dict(shared='Shared 1–25', random='RANDOM', centroid='CENTROID', cover='COVER')
METHODS = ('random', 'centroid', 'cover')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
    'axes.titlesize': 13, 'axes.labelcolor': '#243447', 'text.color': '#243447',
    'axes.edgecolor': '#ccd5df', 'grid.color': '#e2e8f0', 'grid.linewidth': .7,
    'svg.fonttype': 'none'})


def table(path):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except (ValueError, TypeError):
                pass
    return rows


def setup(title, subtitle, ncols, nrows=1, height=4.8):
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.1 * ncols, height * nrows), squeeze=False)
    fig.subplots_adjust(top=.79 if nrows == 1 else .84, bottom=.28 if nrows == 1 else .20,
                        left=.075, right=.96, wspace=.30, hspace=.50)
    fig.suptitle(title, x=.075, y=.97, ha='left', fontsize=19, fontweight='bold')
    fig.text(.075, .885 if nrows == 1 else .915, subtitle, fontsize=10, color='#526477')
    return fig, axes.ravel()


def save(fig, stem, footnote):
    fig.text(.075, .035, footnote, fontsize=9, color='#526477')
    for extension in ('png', 'svg'):
        fig.savefig(FIGURES / f'{stem}.{extension}', dpi=180)
    plt.close(fig)


def decorate(ax, ylabel, xmin=1):
    ax.set(xlim=(xmin, 50), xlabel='Pretraining epoch', ylabel=ylabel)
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.axvline(25, color='#9aa7b6', lw=1, ls='--')


def legend(fig):
    handles = [Line2D([0], [0], color=COLORS[key], lw=2, label=LABELS[key])
               for key in ('shared', *METHODS)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .085), ncol=4, frameon=False)


def curves(ax, rows, key, band=False):
    shared = [r for r in rows if r['method'] == 'shared']
    for method in ('shared', *METHODS):
        subset = [r for r in rows if r['method'] == method]
        if method != 'shared':
            subset = shared[-1:] + subset
        value = key + '_median' if band else key
        subset = [r for r in subset if isinstance(r.get(value), (int, float))]
        x = [r['epoch'] for r in subset]
        ax.plot(x, [r[value] for r in subset], color=COLORS[method], lw=1.8,
                marker='o', ms=2.5)
        if band:
            ax.fill_between(x, [r[key + '_q25'] for r in subset],
                            [r[key + '_q75'] for r in subset], color=COLORS[method], alpha=.12)


def loss_figures(epochs):
    for xmin, name, title in ((1, '01_pretraining_losses', 'Repaired JEPA training and Validation loss'),
                              (25, '02_branch_losses', 'Repaired JEPA branch losses, epochs 25–50')):
        fig, axes = setup(title, 'Shared RANDOM ancestor through epoch 25; three accepted continuations.', 2)
        visible = [row for row in epochs if row['epoch'] >= xmin]
        for ax, key, label in zip(axes, ('train_loss', 'validation_loss'), ('Training', 'Validation')):
            curves(ax, visible, key)
            decorate(ax, 'Smooth L1 loss', xmin)
            ax.set_title(label, loc='left')
        legend(fig)
        save(fig, name, 'Epoch means from trainer logs. Crops, masks and EMA targets evolve; curves are unsmoothed.')
    fig, axes = setup('Training loss in evaluation mode',
                      'Recorded train_eval_loss from shared epochs 1–25. Branch logs omit this diagnostic.', 1)
    fig.set_size_inches(10.2, 5.2)
    shared = [row for row in epochs if row['method'] == 'shared']
    axes[0].plot([row['epoch'] for row in shared], [row['train_eval_loss'] for row in shared],
                 color=COLORS['shared'], marker='o', ms=3, lw=1.8)
    decorate(axes[0], 'Smooth L1 loss')
    axes[0].set_xlim(1, 25)
    save(fig, '10_training_eval_loss', 'This sampled evaluation-mode diagnostic is separate from the full training-epoch average.')


def health_figures(health):
    fig, axes = setup('Teacher diversity during repaired training',
                      'Median and interquartile range of sampled Training microbatches.', 3)
    panels = [('teacher_image_effective_rank', 'Between-image effective rank', 'Effective rank, maximum 31'),
              ('teacher_relative_variance', 'Between-image relative variance', 'Relative variance'),
              ('teacher_rms', 'Teacher feature magnitude', 'Feature RMS')]
    for ax, (key, title, ylabel) in zip(axes, panels):
        curves(ax, health, key, band=True)
        decorate(ax, ylabel)
        ax.set_title(title, loc='left')
    legend(fig)
    save(fig, '03_teacher_diversity', '32 images per health sample. Bands show sample variability within each epoch, not confidence intervals.')
    fig, axes = setup('Delivered masks during repaired training',
                      'Completed intervals pass finite values, full rectangles, zero target duplicates and zero context leaks.', 3)
    panels = [('context_tokens', 'Visible context', 'Valid tokens per image'),
              ('target_tokens_per_block', 'Target rectangle size', 'Tokens per target block'),
              ('context_pad_slots', 'Context batching', 'Padding slots per batch')]
    for ax, (key, title, ylabel) in zip(axes, panels):
        curves(ax, health, key, band=True)
        decorate(ax, ylabel)
        ax.set_title(title, loc='left')
    legend(fig)
    save(fig, '05_delivered_masks', 'Padding slots are tracked separately from valid context. Four target blocks are predicted per image.')


def agreement(epochs):
    fig, axes = setup('Patch similarity and prediction agreement',
                      'Teacher patch similarity measures within-image redundancy; cosine and L2 compare prediction with target.', 3)
    for ax, key, title, ylabel in zip(axes,
            ('teacher_patch_cosine', 'prediction_target_cosine', 'prediction_target_l2'),
            ('Teacher patch similarity', 'Prediction–target cosine', 'Prediction–target distance'),
            ('Pairwise patch cosine', 'Cosine similarity', 'L2 distance')):
        curves(ax, epochs, key)
        decorate(ax, ylabel)
        ax.set_title(title, loc='left')
    legend(fig)
    save(fig, '04_patch_and_prediction_diagnostics', 'The original rep_diversity field is patch cosine. Higher values mean more similar patches.')


def schedules(epochs):
    fig, axes = setup('Repaired optimization schedule through epoch 50',
                      'Epoch-end values from the original accepted microbatch records.', 3)
    for ax, key, title in zip(axes, ('lr_last', 'wd_last', 'ema_last'),
                             ('Learning rate', 'Weight decay', 'EMA momentum')):
        curves(ax, epochs, key)
        decorate(ax, title)
        ax.set_title(title, loc='left')
    legend(fig)
    save(fig, '06_optimization_schedule', 'Displayed records end at epoch 50. The original optimization schedule was configured over a 100-epoch horizon.')


def endpoint_figures(summary):
    order = ('shared', *METHODS)
    summary = [next(row for row in summary if row['method'] == method) for method in order]
    labels = ['Shared 25', 'RANDOM 50', 'CENTROID 50', 'COVER 50']
    fig, axes = setup('Frozen Validation ROC-AUC',
                      'Same frozen EMA encoder extraction, FP32 mean pooling, seed-42 linear head and 50 head epochs.', 1)
    ax = axes[0]
    fig.set_size_inches(9.7, 5.2)
    for index, row in enumerate(summary):
        value = row['validation_auc_percent']
        ax.scatter(index, value, s=80, color=COLORS[row['method']], zorder=3)
        ax.annotate(f'{value:.4f}%', (index, value), xytext=(0, 11), textcoords='offset points',
                    ha='center', fontsize=11)
    ax.set(xticks=range(4), xticklabels=labels, ylabel='Validation ROC-AUC (%)',
           ylim=(84.9, 87.0), xlim=(-.5, 3.5))
    ax.grid(axis='y')
    save(fig, '07_validation_auc', 'Point estimates on 1,000 Validation cases. The plotted vertical range is truncated. Heads are selected on Validation.')
    fig, axes = setup('Fixed-bank Validation diagnostics',
                      'Same bank of 64 images and masks, evaluated at the shared epoch 25 and each branch epoch 50.', 4)
    panels = [('fixed_bank_loss', 'Prediction loss', 'Smooth L1'),
              ('teacher_effective_rank', 'Teacher diversity', 'Effective rank, maximum 63'),
              ('permutation_loss_delta', 'Input sensitivity', 'Permuted-input loss increase'),
              ('gain_over_position_template', 'Image-content contribution', 'Position-template loss minus normal')]
    for ax, (key, title, ylabel) in zip(axes, panels):
        ax.bar(range(4), [r[key] for r in summary], color=[COLORS[r['method']] for r in summary], width=.65)
        ax.set(xticks=range(4), xticklabels=['Shared25', 'RANDOM50', 'CENTROID50', 'COVER50'], ylabel=ylabel)
        ax.tick_params(axis='x', rotation=30)
        ax.set_title(title, loc='left')
        ax.grid(axis='y')
        ax.set_axisbelow(True)
    save(fig, '08_fixed_bank_diagnostics', 'These checkpoints define their own EMA target features. Diversity and loss measure different properties.')


def probe_figures():
    fig, axes = setup('Linear probe fitting histories',
                      'The x-axis counts supervised head fitting epochs, with each encoder frozen.', 2, 2, height=3.8)
    fig.set_size_inches(15.2, 8.6)
    fig.subplots_adjust(right=.93, wspace=.52)
    for ax, (method, encoder_epoch) in zip(axes, [('shared', 25), ('random', 50), ('centroid', 50), ('cover', 50)]):
        rows = table(DATA / 'probes' / f'{method}_encoder{encoder_epoch}_head_history.csv')
        x = [r['epoch'] for r in rows]
        ax.plot(x, [r['train_loss'] for r in rows], label='Training loss', color='#0072B2')
        ax.plot(x, [r['val_loss'] for r in rows], label='Validation loss', color='#D55E00')
        right = ax.twinx()
        right.plot(x, [r['val_auc'] for r in rows], label='Validation AUC', color='#009E73', ls='--')
        right.set_ylabel('Validation ROC-AUC', color='#009E73')
        right.set_ylim(.45, .90)
        ax.set(title=f'{method.upper()} encoder epoch {encoder_epoch}', xlabel='Probe head epoch', ylabel='Cross-entropy loss')
        ax.grid(axis='y')
    fig.legend(handles=[Line2D([0], [0], color='#0072B2', label='Training loss'),
                        Line2D([0], [0], color='#D55E00', label='Validation loss'),
                        Line2D([0], [0], color='#009E73', ls='--', label='Validation AUC')],
               loc='lower center', bbox_to_anchor=(.5, .075), ncol=3, frameon=False)
    save(fig, '09_linear_probe_histories', 'Probe cross-entropy and pretraining Smooth L1 are different losses. Every head uses seed 42.')


def main():
    epochs = table(DATA / 'pretraining_epochs.csv')
    health = table(DATA / 'training_health_epochs.csv')
    summary = json.loads((DATA / 'checkpoint_summary.json').read_text())
    assert all(1 <= row['epoch'] <= 50 for row in epochs + health + summary)
    FIGURES.mkdir(exist_ok=True)
    loss_figures(epochs)
    health_figures(health)
    agreement(epochs)
    schedules(epochs)
    endpoint_figures(summary)
    probe_figures()


if __name__ == '__main__':
    main()
