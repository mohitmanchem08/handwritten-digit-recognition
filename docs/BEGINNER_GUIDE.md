# Beginner guide

## How it works

The HTML page lets you choose a photo. It sends the image to a small Python program on this Mac. Python cleans the paper background, finds possible digit shapes, resizes them, and asks the CNN to guess each digit. It sends the reading and a preview back to the page.

The page and model run on the same computer. Uploaded photos are handled in memory and are not saved. The server only listens on this computer. GitHub Pages can host HTML, but it cannot run the PyTorch model; public use needs a separate backend.

## Start the reader

Open Terminal in the project folder and run:

```bash
conda activate digit-recognition
python server.py
```

Open `http://127.0.0.1:8000`. Use one clear number line per photo. Yellow paper and uneven lighting are normalized, long horizontal pen marks are filtered out, and the reader tries to preserve a leading plus and split digits when there is a clear gap. Strongly connected digits may still be mistaken for one shape.

## The model

This project uses one compact CNN. The width-8 version has 26,698 learned numbers. On 10,000 separate MNIST test digits, the public model got 9,863 right (98.63%). You can repeat this check with `python -m digit_recognition.evaluate_cnn --checkpoint results/tuning/reproducible/best_cnn.pt`. These test pictures are tidy and centered, so the score does not promise the same result on phone photos.

The server uses `data/private_digit_model.pt` if it exists. That file is a local personal copy; otherwise the server uses the public checkpoint in `results/tuning/reproducible/`. The private model was fine-tuned using 11 crops taken from the exact yellow-paper photo you supplied. It now reads that photo correctly from beginning to end, including the plus sign. It scored 83.48% on the MNIST test set afterward, which means this small adjustment hurt its ability to recognize ordinary digits. It memorized the writing sample too strongly; it is not a general accuracy improvement. Do not upload the private checkpoint.

## Files

- `web/index.html`: the browser interface.
- `server.py`: serves the page and runs inference.
- `src/digit_recognition/ocr.py`: image cleanup, segmentation, and prediction.
- `src/digit_recognition/models/torch_models.py`: the CNN.
- `src/digit_recognition/tune_cnn.py`: training on MNIST.
- `src/digit_recognition/evaluate_cnn.py`: testing a saved CNN on MNIST.
- `src/digit_recognition/calibrate_private.py`: private calibration; answer prompts are hidden.
- `tests/`: checks for model, data, and image processing.

Remove the Conda environment with `conda env remove -n digit-recognition`. Python caches such as `__pycache__/` are safe to delete.
