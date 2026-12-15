# Crowd Behavior Analysis

A CNN-LSTM model that labels aerial drone footage of a crowd as normal, panic, aggressive or idle, running either in the browser with TensorFlow.js or on a Flask server.

## Screenshots

![Hero section](docs/screenshots/hero.jpg)

![The four behaviour classes](docs/screenshots/behaviours.png)

![The pipeline, step by step](docs/screenshots/how-it-works.png)

![A finished analysis in the browser version](docs/screenshots/result.png)

The last screenshot is a real result from the browser version on a 6.7-second test clip.

## Features

- Drag-and-drop or file-picker upload for MP4, AVI, MOV, MKV and WEBM files up to 100 MB. The type and size are checked before anything is analysed, and problems are shown on the page.
- Sliding-window classification: the clip is cut into overlapping 16-frame windows and every window gets one of the four classes.
- One label per clip by majority vote, with the vote count for every class, the number of frames sampled, the number of windows analysed and the average confidence of the winning class.
- Two ways to run the same model:
  - **Browser version** (`public/`): a static site. The model runs in the visitor's browser with TensorFlow.js, the video never leaves the device, and the loading steps show real progress (frames read, windows classified).
  - **Flask version** (`app.py`): the video is posted to a `POST /predict` JSON endpoint, processed with OpenCV and TensorFlow, and deleted from the server afterwards. `GET /api/status` reports the service status and classes.
- Flask settings (model path, window stride, sampling rate, response size, port) can be changed with environment variables.

## How it works

1. **Sample frames.** About 8 frames per second are taken from the video.
   - Flask: OpenCV reads the video and keeps every `round(native_fps / 8)`-th frame.
   - Browser: a hidden `<video>` element is seeked to every 1/8 of a second and each frame is drawn to a canvas.
2. **Prepare each frame.** Resized to 112 × 112 pixels with bilinear interpolation (`cv2.INTER_LINEAR`), kept in OpenCV's BGR channel order and scaled to the 0–1 range. There is no mean/std normalisation. The browser version swaps the canvas's RGB to BGR and reproduces OpenCV's fixed-point bilinear resize in JavaScript.
3. **Build windows.** Frames are grouped into windows of 16, starting a new window every 8 frames, so neighbouring windows overlap by half. A clip needs at least 16 sampled frames (about 2 seconds).
4. **Classify each window.** The model is `TimeDistributed(MobileNetV2)` (frozen, ImageNet weights, 112 × 112 input) → `TimeDistributed(GlobalAveragePooling2D)` → `LSTM(64)` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Dense(4, softmax)`. Input shape is `(1, 16, 112, 112, 3)`. The class with the highest score wins the window.
5. **Vote.** The class picked by the most windows becomes the label for the clip. On a tie, the class that appeared first wins.

The browser version keeps only the last 16 frames in memory as 8-bit values and runs a window every 8 new frames, so memory use stays flat on long videos.

## Browser version vs Flask version

| | Browser version | Flask version |
|---|---|---|
| Files | `public/` | `app.py`, `templates/`, `static/`, `model.h5` |
| Runs on | The visitor's device (TensorFlow.js 4.22.0, WebGL with WASM and CPU fallbacks) | Your server (TensorFlow, OpenCV) |
| Needs a Python server | No, any static host | Yes |
| Video upload | Never leaves the device | Sent to `/predict`, deleted after analysis |
| Supported files | Whatever the browser can play | Whatever OpenCV/FFmpeg can read |
| First run | Downloads about 12 MB once (model and runtime), then cached | Model loaded once at startup |

The two versions use the same page, styles and front-end script; `<body data-engine="…">` decides whether the analysis runs in the browser or on the server.

Things to know about the browser version:

- **Videos must be in a format the browser can play.** H.264 MP4 and WebM work. MPEG-4 Part 2 (mp4v) MP4 files, AVI files and many MKV files do not; the page then shows "This browser can't read this file. Try MP4 (H.264) or WebM."
- **Results can differ slightly from the Flask version.** A browser cannot read a video's native frame rate, so it samples by time at exactly 8 fps, while the server keeps every `round(fps / 8)`-th frame (7.5 fps for a 30 fps video). Frame counts and window boundaries can therefore differ a little. The browser's video decoder also produces pixel values about 1 level different from FFmpeg's. Windows where the top two classes score almost the same can flip, which can change the label of a clip whose vote is nearly tied.
- **It has been tested in Chromium only.** It has not been tested in Firefox or Safari, on a physical GPU, or as a deployed Vercel site.
- **Speed depends on the device.** Long clips take longer; the page shows progress window by window.

## Run locally

### Flask version

Tested with Python 3.12.

```bash
git clone https://github.com/Shaheer-khann/Crowd-Behavior-System.git
cd Crowd-Behavior-System

python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
python app.py
```

Open <http://localhost:5000>. The trained model, `model.h5` (about 13 MB), is included in the repository.

`requirements.txt` pins `keras==3.10.0` and `tensorflow<2.21`: `model.h5` was saved with Keras 3.9.2, Keras 3.11 and later (checked up to 3.16) cannot load it, and TensorFlow 2.21 and newer require Keras 3.12 or newer.

To serve with Waitress instead of the Flask development server:

```bash
FLASK_ENV=production python app.py          # macOS / Linux
$env:FLASK_ENV = "production"; python app.py   # Windows PowerShell
```

Environment variables:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `model.h5` | Path to the Keras model file |
| `STRIDE` | `8` | Sampled frames between the starts of two windows |
| `TARGET_FPS` | `8` | Frame rate to sample at |
| `MAX_WINDOW_DETAILS` | `50` | Maximum per-window entries in the JSON response |
| `FLASK_ENV` | `development` | `production` serves with Waitress |
| `PORT` | `5000` | Port in production mode |

### Browser version

Serve the `public/` folder over HTTP. Opening `index.html` straight from disk does not work, because the model is loaded with `fetch()`.

```bash
cd public
python -m http.server 8000
```

Open <http://localhost:8000>. The TensorFlow.js runtime is loaded from jsDelivr, so the first analysis needs an internet connection.

`templates/` and `static/` are the source for the page. After changing them, rebuild `public/` with `python tools/sync_public.py` (`--check` reports whether it is out of date).

## API (Flask version)

`GET /api/status` returns the service status, model path and class list.

`POST /predict` takes `multipart/form-data` with a `video` field. A real response for a 30 fps, 200-frame test clip, with `window_details` shortened to its first entry:

```json
{
  "success": true,
  "total_frames_extracted": 50,
  "total_windows_analysed": 5,
  "dominant_prediction": "normal",
  "dominant_count": 5,
  "prediction_summary": { "normal": 5, "panic": 0, "aggressive": 0, "idle": 0 },
  "window_details": [
    {
      "window_start_frame": 0,
      "window_end_frame": 15,
      "predicted_class": "normal",
      "confidence": 0.9936,
      "probabilities": { "normal": 0.9936, "panic": 0.0016, "aggressive": 0.0011, "idle": 0.0037 }
    }
  ],
  "window_details_truncated": false
}
```

Errors come back as `{"success": false, "error": "..."}`: status 400 for a missing file or an unsupported file type, 422 when the video has fewer than 16 sampled frames, and 500 if processing fails. The browser version returns the same JSON shape from `inference.js`.

## Deploying to Vercel

Only the browser version can be deployed to Vercel: the Flask version needs TensorFlow, which is far larger than Vercel's function size limit, and Vercel's request size limit is much smaller than 100 MB. `vercel.json` and `.vercelignore` set the project up as a static site served from `public/` with no build step. Step-by-step instructions are in [docs/DEPLOY.md](docs/DEPLOY.md).

## Project structure

```
Crowd-Behavior-System/
├── app.py                     Flask app: routes, frame extraction, inference
├── model.h5                   Trained Keras model (Keras 3.9.2 format)
├── requirements.txt           Python dependencies for the Flask version
├── templates/index.html       Page (source for both versions)
├── static/                    style.css, script.js, site.js, favicon (source for both versions)
├── public/                    Browser version, a static site
│   ├── index.html             Generated from templates/index.html
│   ├── inference.js           In-browser pipeline (TensorFlow.js)
│   ├── model/                 model.h5 converted for TensorFlow.js (float32)
│   └── style.css, script.js, site.js, favicon.svg   Copied from static/
├── tools/sync_public.py       Rebuilds public/ from templates/ and static/
├── docs/
│   ├── DEPLOY.md              Running locally and deploying to Vercel
│   └── screenshots/
├── Code.ipynb                 Data loading, model definition, training and evaluation
├── Scripts of renaming and frame making.ipynb   Dataset helpers: rename frames, extract frames from a video
├── vercel.json, .vercelignore Static deployment settings
└── LICENSE
```

The training data (`crowd_behavior_data/`, one folder of frames per class) is not in the repository. The notebooks expect the data under `data/` (`data/crowd_behavior_data/`, `data/test2/`); change `VIDEO_FOLDER` and the other paths if yours is elsewhere.

## Limitations

- The model was trained on one aerial drone dataset. Results on footage from very different camera angles or heights may be less reliable.
- Every window is forced into one of the four classes, even when the footage shows something else.
- A clip needs at least 16 sampled frames, about 2 seconds of video; shorter clips are rejected.
- `window_details` is capped at 50 entries, so the average confidence shown on the page covers at most the first 50 windows. The vote counts cover every window.
- The majority vote gives one label per clip and can hide a short burst of a different behaviour in a long clip.
- The confidence shown is the model's softmax score, not a calibrated probability.
- The browser version only reads formats the browser can play (see above) and can differ slightly from the Flask version.

## License

MIT. See [LICENSE](LICENSE).
