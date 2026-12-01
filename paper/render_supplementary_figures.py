"""Render supplementary figures/tables from packaged evidence; no training."""
from pathlib import Path
import csv
import hashlib
import json
import shutil

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper/latex/supplementary'


def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 7.5,
                         'axes.spines.top': False, 'axes.spines.right': False})
    model_path = ROOT / 'How2Sign Training/asl_project/models/letters_robust.joblib'
    model = joblib.load(model_path).named_steps['mlpclassifier']
    history = {'epochs': list(range(1, len(model.loss_curve_) + 1)),
               'loss': [float(v) for v in model.loss_curve_],
               'validation_scores': [float(v) for v in model.validation_scores_]}
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.8), layout='constrained')
    axes[0].plot(history['epochs'], history['loss'], color='#246DC1', linewidth=1)
    axes[0].set(title='(a) Training cross-entropy', xlabel='Epoch', ylabel='Training loss')
    axes[1].plot(history['epochs'], 100*np.array(history['validation_scores']), color='#C08012', linewidth=1)
    axes[1].axhline(100*max(history['validation_scores']), color='0.4', linewidth=.6, linestyle='--')
    axes[1].set(title='(b) Early-stopping split', xlabel='Epoch', ylabel='Row accuracy (%)', ylim=(25, 103))
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    save(fig, 'letter_curves')
    plot = ROOT / 'How2Sign Training/asl_project/reports/words_training.png'
    shutil.copyfile(plot, OUT / 'how2sign_training.png')
    study = ROOT / 'results/decoder_study'
    main_rows = rows(study / 'summary.csv')
    calibration = rows(study / 'calibration_summary.csv')
    conditions = ('pauses', 'continuous')
    chosen = {}
    fig, ax = plt.subplots(figsize=(3.35, 2.2), layout='constrained')
    x = np.arange(2)
    for offset, calibrated, color, label in (
            (-.19, False, '#246DC1', 'Base target 0.9045'),
            (.19, True, '#15836C', 'Temperature-scaled target 0.99')):
        selected = []
        for condition in conditions:
            candidate = next(r for r in calibration if r['scenario'] == condition)
            original = next(r for r in main_rows if r['scenario'] == condition and r['method'] == 'release'
                            and float(r['noise_sigma']) == float(candidate['noise_sigma']))
            chosen[condition] = {'base': original, 'temperature': candidate}
            selected.append(candidate if calibrated else original)
        means = np.array([100*float(r['wer_mean']) for r in selected])
        errors = np.array([100*float(r['wer_std']) for r in selected])
        bars = ax.bar(x + offset, means, width=.34, yerr=errors, capsize=2, color=color, label=label)
        ax.bar_label(bars, labels=[f'{m:.1f}' for m in means], padding=4, fontsize=7)
    ax.set(xticks=x, xticklabels=['Hands-down gaps\n63.8% window accuracy', 'Visible transitions\n62.3% window accuracy'],
           ylabel='Full-release WER (%)', ylim=(0, 75))
    ax.legend(fontsize=6.5, loc='upper right', framealpha=.9)
    ax.grid(axis='y', alpha=.15)
    save(fig, 'confidence_ablation')
    threshold_rows = rows(study / 'thresholds_summary.csv')
    segment = [r for r in threshold_rows if r['sweep'] == 'segment']
    fig, ax = plt.subplots(figsize=(3.35, 2.0), layout='constrained')
    xs = [float(r['threshold']) for r in segment]
    for key, label, color in (
            ('substitutions_per100_mean', 'Substitution', '#246DC1'),
            ('deletions_per100_mean', 'Deletion', '#C08012'),
            ('insertions_per100_mean', 'Insertion', '#8E6BA8'),
            ('wer_mean', 'WER', '#333333')):
        scale = 100 if key == 'wer_mean' else 1
        ax.plot(xs, [scale*float(r[key]) for r in segment], marker='o', markersize=2.5,
                linewidth=1, color=color, label=label)
    ax.axvline(.45, color='0.5', linestyle=':', linewidth=.8)
    ax.set(xlabel='Segment threshold', ylabel='Errors per 100 reference words', ylim=(0, 85))
    ax.legend(fontsize=6.5, ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=.15)
    save(fig, 'segment_errors')
    commit = [r for r in threshold_rows if r['sweep'] == 'commit']
    table = ['\\begin{tabular}{@{}lrrrrr@{}}', '\\toprule',
             r'Threshold & S & D & I & WER & SD\\', '\\midrule']
    for r in commit:
        threshold = float(r['threshold'])
        name = f'{threshold:.2f}'
        if threshold == .85:
            name = '\\textbf{' + name + '}'
        values = [float(r[key]) for key in ('substitutions_per100_mean', 'deletions_per100_mean', 'insertions_per100_mean')]
        values += [100*float(r['wer_mean']), 100*float(r['wer_std'])]
        table.append(name + ' & ' + ' & '.join(f'{v:.1f}' for v in values) + r'\\')
    table += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'commit_table.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')
    per_word = rows(ROOT / 'results/word_test/per_class.csv')
    table = ['\\begin{tabular}{@{}lrr@{}}', '\\toprule', r'Word & Correct / trials & Exact (\%)\\', '\\midrule']
    for r in per_word:
        table.append(f"{r['word']} & {r['correct']} / {r['total']} & {float(r['exact_output_percent']):.1f}" + r'\\')
    table += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'word_table.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')
    audit = {'purpose': 'Figure rendering from existing archived or newly measured evidence; no training/evaluation run',
             'letter_history_source_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
             'letter_history': history,
             'how2sign_plot_sha256': hashlib.sha256(plot.read_bytes()).hexdigest(),
             'confidence_rows': chosen,
             'decoder_summary_sha256': hashlib.sha256((study / 'summary.csv').read_bytes()).hexdigest(),
             'threshold_summary_sha256': hashlib.sha256((study / 'thresholds_summary.csv').read_bytes()).hexdigest()}
    (OUT / 'figure_data.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print('Rendered supplementary figures and tables from packaged evidence.')


if __name__ == '__main__':
    main()
