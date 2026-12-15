# Running and deploying

The project has two front ends for the same model:

| | Flask version | Browser version |
|---|---|---|
| Files | `app.py`, `templates/`, `static/`, `model.h5` | `public/` |
| Where the model runs | On the server (TensorFlow + OpenCV) | In the visitor's browser (TensorFlow.js) |
| Needs a Python server | Yes | No, any static host |
| Video upload | Sent to `POST /predict` | Never leaves the device |

Both pages use the same markup, styles and scripts. The `<body data-engine="…">`
attribute picks the engine: `server` in `templates/index.html`, `browser` in
`public/index.html`.

## Keeping `public/` in sync

`templates/` and `static/` are the source of truth for the page. After editing
them, rebuild the copies in `public/`:

```bash
python tools/sync_public.py           # writes public/index.html, style.css, script.js, site.js, favicon.svg
python tools/sync_public.py --check   # exits with status 1 if public/ is out of date
```

`public/inference.js` and `public/model/` exist only in `public/`.

## Run the Flask version locally

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python app.py
```

Open <http://localhost:5000>. Set `FLASK_ENV=production` to serve with Waitress
instead of the Flask development server.

`requirements.txt` pins `keras==3.10.0` and `tensorflow<2.21`, because Keras
3.11 and later cannot load `model.h5` (saved with Keras 3.9.2) and TensorFlow
2.21 and later require Keras 3.12 or later.

## Test the browser version locally

The browser version is plain static files. Serve `public/` over HTTP (opening
`index.html` from disk does not work, because the model is fetched with
`fetch()`):

```bash
cd public
python -m http.server 8000
```

Open <http://localhost:8000>. The first analysis downloads about 12 MB: the
model (10.6 MB, from `public/model/`) and the TensorFlow.js runtime (about
1.5 MB, from jsDelivr), so it needs an internet connection. Browsers cache
both afterwards.

## Deploy the browser version to Vercel

Vercel cannot run the Flask version: TensorFlow alone is far larger than
Vercel's function size limit, and request bodies are capped well below the
100 MB upload limit. The browser version needs no server, so it deploys as a
static site.

1. Push the repository to GitHub.
2. In Vercel, choose **Add New → Project** and import the repository.
3. Use these settings (they are also in `vercel.json`, which takes precedence):
   - **Framework Preset:** Other
   - **Build Command:** none (override it and leave it empty)
   - **Install Command:** none (override it and leave it empty)
   - **Output Directory:** `public`
4. Deploy.

`.vercelignore` keeps `app.py`, `requirements.txt`, `model.h5`, the notebooks,
`templates/` and `static/` out of the upload. Without it, Vercel can detect a
Flask app from `app.py` and `requirements.txt` and try to build a Python
function, which fails on size.

### Caching of the model

`vercel.json` serves everything under `/model/` with
`Cache-Control: public, max-age=31536000, immutable`, so returning visitors do
not download the model again. Browsers will keep using a cached copy for up to
a year, so if you ever replace the model, put the new files in a new folder
(for example `public/model-v2/`) and update `MODEL_URL` in
`public/inference.js`, instead of overwriting files in `public/model/`.

## Updating the model files

`public/model/` was converted from `model.h5` without quantisation, with the
TensorFlow.js converter 4.22.0. The page loads the TensorFlow.js runtime 4.22.0
from jsDelivr; keep the runtime version in `tools/sync_public.py` and
`public/inference.js` matched to the converter version.

`model.h5` was saved with Keras 3, whose model config TensorFlow.js cannot read
directly. To convert it again:

1. Rebuild the architecture from `build_cnn_lstm_model()` in `Code.ipynb` with
   `tf_keras` (Keras 2), using `MobileNetV2(weights=None, …)`.
2. `model.load_weights("model.h5")`, check that its predictions match the
   Keras 3 model on the same input, and save it as a Keras 2 `.h5` file.
3. Convert that file with
   `tensorflowjs_converter --input_format keras <file>.h5 public/model/`.
