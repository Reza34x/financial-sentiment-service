# Financial Sentiment Service

[![CI](https://github.com/Reza34x/financial-sentiment-service/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Reza34x/financial-sentiment-service/actions/workflows/ci.yml)

A fine-tuned DistilBERT that labels financial news sentences as **negative**, **neutral** or **positive**, served with FastAPI, packaged in Docker, and tested and published by GitHub Actions.

**Stack:** PyTorch, Hugging Face Transformers, FastAPI, Docker, GitHub Actions, GHCR, TensorBoard, Git LFS, uv

## Quick start

```bash
docker run --rm -p 8000:8000 ghcr.io/reza34x/financial-sentiment-service:latest
```

```bash
curl -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text": "Profits rose sharply this quarter."}'
```

The response holds the predicted `label` and a `scores` value for each of the three classes. Interactive API docs are at http://localhost:8000/docs.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Classify a sentence (blank input returns 422) |
| `GET /health` | Liveness check |
| `GET /drift` | Compare recent predictions with the training label mix |

## Results

| Split | Macro F1 |
|---|---|
| Validation | 0.946 |
| Test | 0.908 |

Trained on the 2,264 Financial PhraseBank sentences where all annotators agreed (80/10/10 stratified split, seed 42). This is the clearest subset of the data, and the test set has only 227 sentences, so expect lower accuracy on real news.

## How it works

- **Training:** 3 epochs of fine-tuning, keeping the checkpoint with the best validation macro F1.
- **Serving:** the model loads once at startup, and the service refuses to start if it is missing.
- **Drift check:** Population Stability Index over the last 1,000 predicted labels. It needs at least 50 requests and flags drift above 0.2.
- **CI/CD:** pull requests run the API and drift tests. Pushes to `master` also build the image and publish it to GHCR.

## Limitations

- English financial sentences only. Other input still gets a label, which may be meaningless.
- The drift check watches predicted labels only, and its history resets on restart.

## Development

You need [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/).

```bash
git clone https://github.com/Reza34x/financial-sentiment-service.git
cd financial-sentiment-service
git lfs pull
uv sync   # installs the CUDA 12.6 build of PyTorch
uv run uvicorn sentiment.api:app --reload
uv run pytest tests/test_api.py tests/test_drift.py
```

To retrain, download [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) and extract it to `data/FinancialPhraseBank-v1.0/`. Then run:

```bash
uv run python -m sentiment.train
uv run tensorboard --logdir runs
```

## License and attribution

- **Code:** MIT, see [LICENSE](LICENSE).
- **Dataset:** Financial PhraseBank by Malo et al., under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). It is not included in the current version of this repository.
- **Model weights:** fine-tuned from `distilbert-base-uncased` on that dataset, and shared under CC BY-NC-SA 3.0 for non-commercial use.

Malo, P., Sinha, A., Takala, P., Korhonen, P. and Wallenius, J. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4).