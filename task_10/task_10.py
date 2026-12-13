from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.io import wavfile
from scipy.signal import resample_poly, stft
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data_dir = Path(__file__).resolve().parent / 'data'
sample_rate = 8000
duration = 1
window_size = 256
hop_length = 128
n_fft = 256
random_state = 42


def load_audio(path):
    rate, audio = wavfile.read(path)
    audio = audio.astype(float)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if rate != sample_rate:
        audio = resample_poly(audio, sample_rate, rate)
    audio /= max(np.abs(audio).max(), 1e-12)

    length = sample_rate * duration
    step = length // 2
    for start in range(0, max(0, len(audio) - length) + step, step):
        part = audio[start:start + length]
        yield start, np.pad(part, (0, length - len(part)))


def prepare_data():
    rows = []
    examples = {}
    for path in sorted((data_dir / 'recordings').glob('*.wav')):
        digit, speaker, _ = path.stem.split('_')
        for start, audio in load_audio(path):
            frequencies, times, spectrum = stft(
                audio, fs=sample_rate, window='hann', nperseg=window_size,
                noverlap=window_size - hop_length, nfft=n_fft,
                boundary=None, padded=False, scaling='psd',
            )
            power = np.abs(spectrum) ** 2
            # Учитываем отрицательные частоты в одностороннем спектре.
            power[1:-1] *= 2
            psd = 10 * np.log10(power.mean(axis=1) + 1e-12)
            rows.append([path.name, speaker, start, int(digit), *psd])

            if speaker == 'lucas' and digit not in examples:
                examples[digit] = (10 * np.log10(power + 1e-12), psd)

    columns = ['filename', 'speaker', 'start', 'label']
    columns += [f'psd_{i}' for i in range(len(frequencies))]
    table = pd.DataFrame(rows, columns=columns)
    table.to_csv(data_dir / 'psd_features.csv', index=False, encoding='utf-8-sig')
    plot_examples(examples, frequencies, times)
    return table


def plot_examples(examples, frequencies, times):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained')
    for i, (digit, (power, psd)) in enumerate(examples.items()):
        ax = axes[0, i]
        image = ax.pcolormesh(times, frequencies, power, shading='auto',
                              cmap='magma', vmin=-100, vmax=-20)
        ax.set(title=f'Спектрограмма цифры {digit}', xlabel='Время, с', ylabel='Частота, Гц')

        ax = axes[1, i]
        ax.plot(frequencies, psd, linewidth=1.2)
        ax.set(title=f'Периодограмма цифры {digit}', xlabel='Частота, Гц',
               ylabel='Спектральная плотность, дБ/Гц', xlim=(0, sample_rate / 2),
               ylim=(-100, -20))
        ax.grid(alpha=0.3)

    fig.colorbar(image, ax=axes[0], label='дБ/Гц')
    fig.savefig(data_dir / 'spectrograms_and_periodograms.png', dpi=150)
    plt.close(fig)


def train_models(X_train, X_test, y_train, y_test):
    models = {
        'SVM (RBF)': Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', SVC(kernel='rbf')),
        ]),
        'Логистическая регрессия': Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(max_iter=2000)),
        ]),
        'Случайный лес': RandomForestClassifier(n_estimators=200, random_state=random_state),
    }

    results = []
    metrics = []
    classes = np.unique(y_train)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        results.append({
            'Модель': name,
            'Accuracy': accuracy_score(y_test, predicted),
            'F1 (macro)': f1_score(y_test, predicted, average='macro'),
        })
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predicted, labels=classes, zero_division=0,
        )
        for i, digit in enumerate(classes):
            metrics.append({'Модель': name, 'Цифра': digit, 'Precision': precision[i],
                            'Recall': recall[i], 'F1': f1[i]})

        cm = confusion_matrix(y_test, predicted, labels=classes)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set(title=name, xlabel='Предсказанный класс', ylabel='Истинный класс')

    fig.tight_layout()
    fig.savefig(data_dir / 'confusion_matrix.png', dpi=150)
    plt.close(fig)
    comparison = pd.DataFrame(results).sort_values(by=['F1 (macro)', 'Accuracy'], ascending=False)
    return comparison, pd.DataFrame(metrics)


def main():
    table = prepare_data()
    X = table.filter(like='psd_').to_numpy()
    y = table['label'].to_numpy()
    groups = table['speaker'].to_numpy()
    split = GroupShuffleSplit(n_splits=1, test_size=2, random_state=random_state)
    train_idx, test_idx = next(split.split(X, y, groups))
    train_speakers = np.unique(groups[train_idx])
    test_speakers = np.unique(groups[test_idx])
    assert not set(train_speakers) & set(test_speakers)

    comparison, metrics = train_models(X[train_idx], X[test_idx], y[train_idx], y[test_idx])
    best = comparison.iloc[0]
    second = comparison.iloc[1]
    counts = table.groupby('label')['filename'].nunique()
    text = 'Free Spoken Digit Dataset (FSDD), Jose R. Zapata, Kaggle\n'
    text += 'https://www.kaggle.com/datasets/joserzapata/free-spoken-digit-dataset-fsdd\n'
    text += 'CC BY-SA 4.0  https://creativecommons.org/licenses/by-sa/4.0/\n\n'
    text += 'Количество записей по цифрам: ' + ', '.join(f'{k} — {v}' for k, v in counts.items())
    text += f'\nФрагментов в обучающей выборке: {len(train_idx)} ({", ".join(train_speakers)})\n'
    text += f'Фрагментов в тестовой выборке: {len(test_idx)} ({", ".join(test_speakers)})\n\n'
    text += comparison.round(4).to_string(index=False) + '\n\n'
    text += metrics.round(4).to_string(index=False) + '\n\n'
    text += (f'На тестовой выборке лучший результат у модели «{best["Модель"]}».\n'
             f'Её F1 (macro) равен {best["F1 (macro)"]:.4f} против '
             f'{second["F1 (macro)"]:.4f} у модели «{second["Модель"]}».\n'
             'Эта метрика учитывает каждую цифру с одинаковым весом.\n')
    (data_dir / 'results.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
