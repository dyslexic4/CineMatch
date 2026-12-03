# CineMatch 🎬

A movie recommendation system built from scratch on the MovieLens 1M dataset, with a Netflix-style web interface.

It blends four collaborative-filtering models, is evaluated with a proper time-based split, and is served through a FastAPI backend and a React frontend.

## Features

- **Hybrid recommender:** a weighted blend of rating-based SVD, binary (liked / not liked) SVD, ALS, and BPR
- **Honest evaluation:** each user's history is split by time into train, validation, and test sets. All tuning (model settings and blend weights) uses validation only, and the test set is scored once at the end
- **Ranking metrics:** Precision@10, Recall@10, NDCG@10, and catalog coverage, compared against a popularity baseline
- **Web app:** rows of recommendations ("Top picks for you", "Because you liked X"), a movie detail popup with "More like this", and a **Build your taste** mode that recommends from a few picked movies with no account needed
- **Optional posters** from the TMDB API (cards fall back to gradients without a key)

## How it works

1. **Data:** MovieLens 1M (about 1M ratings from 6,040 users on about 3,700 movies)
2. **Models:** matrix factorization on rating values, matrix factorization on liked-or-not signals (rating of 4 or higher), implicit-feedback ALS, and BPR ranking
3. **Blending:** each model's scores are normalized per user, then combined with weights chosen on the validation set
4. **Serving:** the trained results are saved with joblib. The API loads them and computes "similar movies" from the learned movie vectors

## Project structure

```
recsys.py            training, tuning, evaluation, saves the model files
engine.py            recommendation logic used by the server
api.py               FastAPI routes + serves the frontend
frontend/            React UI (no build step): index.html, app.js, style.css
app.py               optional Streamlit demo
requirements.txt     everything for local use
requirements-deploy.txt, Dockerfile   lightweight setup for hosting
```

## Run it locally

You need the MovieLens 1M files (`ratings.dat`, `movies.dat`, `users.dat`) in an `archive/` folder. They are not included in this repo.

```bash
conda create -n recsys python=3.11 -y
conda activate recsys
conda install -c conda-forge implicit numpy pandas scipy joblib fastapi uvicorn -y

python recsys.py --data archive/ --fast     # quick run; drop --fast for full tuning
python -m uvicorn api:app --reload          # open http://127.0.0.1:8000
```

`recsys.py` prints a test results table, writes `results.csv`, and creates `artifacts.joblib` and `model.joblib`.

### Posters (optional)

Get a free API key (v3) from [TMDB](https://www.themoviedb.org/) and start the server with:

```bash
export TMDB_API_KEY=your_key_here
python -m uvicorn api:app --reload
```

## Results

Final test-set numbers (k = 10) are written to `results.csv` by `recsys.py`.

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity baseline | | | | |
| Rating SVD | | | | |
| Binary SVD | | | | |
| ALS | | | | |
| BPR | | | | |
| **Blend** | | | | |

*(Fill in from `results.csv` after a full run.)*

## Limitations and ideas

- Genre-only content features added nothing on top of the collaborative models, so richer item features (plot text, cast) could help
- New users with no history can only use the "Build your taste" mode
- Models are retrained offline. There is no live updating from new ratings
- Possible next steps: a two-tower neural model, sequence models that use watch order, and diversity re-ranking

## Credits

- Ratings data: [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) by GroupLens Research. Check its README for usage terms; the dataset is not redistributed here.
- Posters and movie images: this product uses the TMDB API but is not endorsed or certified by TMDB.

This is a personal, non-commercial learning project.

## License

The code in this repository is released under the [MIT License](LICENSE). This covers the code only: the MovieLens data and TMDB images keep their own terms (see Credits above).
