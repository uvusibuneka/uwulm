# Kept artifacts (project: nn-from-scratch, package `nn_from_scratch`)

Per-lab reports: `lab1.md`, `lab2.md`, `lab3.md`, `lab5.md` (metrics, configs, plots).

## Lab 1 (Mushroom MLP)

`plots/lab1/`: `loss_curve.png`, `roc_curve.png`, `training_log.csv`,
`mushroom_model.npz`, `metrics.json` (acc 0.966, F1 0.965).

Run: `uv run lab_1 hydra.run.dir=plots/lab1/hydra`

## Lab 2 (MNIST CNN)

`outputs/lab2_mnist/`: `loss_curve.png`, `confusion_matrix.png`, `roc_curve.png`,
`tsne_3d.html`, `tsne_2d.png`, `metrics.json` (acc 0.9556, F1 macro 0.9551, AUC 0.9984),
`mnist_cnn_model.npz`, `training_log.csv`.

Run: `uv run lab_2 --output-dir outputs/lab2_mnist`

## Lab 3 (Steel recurrent CV)

- `outputs/lab3_honest_rnn_gru_lstm_12fold` — 12-fold CV, rnn/gru/lstm, best `ensemble_weighted` R2 0.9923

Run: `uv run lab_3_cv --data data/raw/Steel_industry_data.csv --output-dir outputs/<name>`

## Lab 5 (Toxic transformer)

- `outputs/lab5_4l_word_nb` — 4-layer JK + 24 features, F1 0.8081, AUC 0.9247
- `outputs/lab5_4l_char_nb` — char-ngram variant, F1 0.8060

Run: `uv run lab_5 --data data/raw/russian_comments_from_2ch_pikabu.csv --output-dir outputs/<name>`
