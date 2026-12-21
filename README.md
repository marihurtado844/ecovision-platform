# EcoVision Platform

EcoVision is a computer vision project for classifying waste images
(cardboard, glass, metal, paper, plastic, general waste). It includes a
training script for fine-tuning a ResNet18 model, a REST API that stores
every prediction in SQLite, automated tests and a Docker image.

## Project status

| Part | Status |
| --- | --- |
| Inference with pretrained ResNet18 (ImageNet classes) | Done |
| Fine-tuning script for a waste dataset | Done, not yet trained on real data |
| REST API (FastAPI) with prediction history (SQLite) | Done |
| Automated tests (pytest) and CI (GitHub Actions) | Done |
| Docker image | Done |
| Model comparison, Streamlit dashboard, ONNX export | Planned |

Without a fine-tuned checkpoint the model predicts the 1000 ImageNet classes
(for example "water bottle"), not waste categories. Waste categories need a
checkpoint created with `scripts/train.py`. No accuracy figures are reported
here until the model has been trained and evaluated on a real dataset.

## Project structure

```
app/
  api.py        FastAPI application (/health, /predict, /predictions)
  config.py     Settings from environment variables
  database.py   SQLite prediction history
  model.py      Model loading and inference
scripts/
  check_environment.py   Print Python, PyTorch and device information
  predict.py             Classify one image from the command line
  train.py               Fine-tune ResNet18 on a folder dataset
tests/                   pytest tests (use a fake model, no downloads)
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m scripts.check_environment
```

The device is selected automatically: Apple Silicon (MPS), NVIDIA (CUDA) or CPU.

## Classify an image

```bash
python -m scripts.predict path/to/image.jpg
python -m scripts.predict path/to/image.jpg --checkpoint models/waste_resnet18.pt --top-k 5
```

## Train on a waste dataset

Put the images in one folder per class, split into `train/` and `val/`:

```
data/waste/train/cardboard/  data/waste/val/cardboard/
data/waste/train/glass/      data/waste/val/glass/
...
```

Then run:

```bash
python -m scripts.train --data-dir data/waste --epochs 10 --output models/waste_resnet18.pt
```

The script prints the training loss and validation accuracy per epoch, keeps
the checkpoint with the best validation accuracy and writes the history to
`models/waste_resnet18.history.json`. Use `--freeze-backbone` to train only the
last layer, which is faster on a laptop.

## Run the API

```bash
export ECOVISION_CHECKPOINT=models/waste_resnet18.pt   # optional
uvicorn app.api:app --reload
```

Interactive docs: http://localhost:8000/docs

```bash
curl -F "file=@path/to/image.jpg" http://localhost:8000/predict
curl http://localhost:8000/predictions
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `ECOVISION_CHECKPOINT` | none (ImageNet model) | Fine-tuned checkpoint to load |
| `ECOVISION_DB_PATH` | `data/predictions.db` | SQLite file for the history |
| `ECOVISION_TOP_K` | `3` | Classes returned per prediction |

## Docker

```bash
docker build -t ecovision .
docker run -p 8000:8000 ecovision
# with a trained model:
docker run -p 8000:8000 -v "$PWD/models:/app/models" \
  -e ECOVISION_CHECKPOINT=/app/models/waste_resnet18.pt ecovision
```

## Tests

```bash
pytest -q
```

The tests use a small fake model, so they run in seconds and download nothing.

## Technology stack

Python 3.12, PyTorch, Torchvision, FastAPI, SQLite, pytest, Docker, GitHub Actions.
