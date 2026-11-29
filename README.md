# Handwritten Digit Reader

A local handwritten-number reader built around one compact CNN. The HTML interface is served by a small Python backend, which runs the model and returns digit guesses and a marked-up preview.

## Run locally

```bash
conda env create -f environment.yml
conda activate digit-recognition
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python server.py
```

Open `http://127.0.0.1:8000`. Upload a clear photo with one number line. The reader normalizes uneven paper lighting, removes long horizontal pen marks, tries to preserve a leading `+`, and splits touching digits when it sees a clear gap. It can still struggle with overlapping digits, curved writing, or multiple lines.

The upload is processed by the Python model on this computer and is not saved. The server listens on this computer only. A static HTML host such as GitHub Pages cannot run the PyTorch model; public hosting needs a separately deployed backend and appropriate upload protections.

## Train the CNN

The first run downloads MNIST. To refresh the public checkpoint:

```bash
python -m digit_recognition.tune_cnn --target-accuracy 0.995 --widths 4 6 8 12 16 --max-epochs 15 --patience 3 --batch-size 128
```

The compact width-8 model has 26,698 parameters. On the official 10,000-image MNIST test split, the public checkpoint scored **98.63%** (9,863 correct). Reproduce it with:

```bash
python -m digit_recognition.evaluate_cnn --checkpoint results/tuning/reproducible/best_cnn.pt
```

MNIST is a benchmark of small, centered digits. Its score does not measure performance on phone photos or new handwriting.

## Private handwriting checkpoint

If `data/private_digit_model.pt` exists, the local server uses it. Otherwise, it uses the public checkpoint at `results/tuning/reproducible/best_cnn.pt`. The private model is excluded from GitHub because it was trained on personal handwriting. It was fine-tuned on 11 crops from the supplied yellow-paper photo and read that same photo correctly. On the MNIST test split it scored **83.48%** (8,348 correct), showing that this calibration overfit and weakened performance on general digits. The raw photo and labels are not stored by the calibration script. Keep this checkpoint private and do not present its photo-specific result as general accuracy.

## Project files

- `web/index.html`: responsive upload page and result display.
- `server.py`: local-only static server and inference API.
- `src/digit_recognition/ocr.py`: image cleanup, segmentation, and CNN inference.
- `src/digit_recognition/models/torch_models.py`: the single CNN architecture.
- `src/digit_recognition/tune_cnn.py`: CNN training and width selection.
- `src/digit_recognition/evaluate_cnn.py`: evaluation on the MNIST test split.
- `src/digit_recognition/calibrate_private.py`: private handwriting calibration.
- `tests/`: CNN, data, plus-sign, paper-normalization, and segmentation checks.

Run tests with `python -m pytest`. Do not upload `data/private_digit_model.pt`.
