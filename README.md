## Face recognition research demo

The Python API loads the private `models/svm_model.pkl` and
`models/label_encoder.pkl` files on the server. It uses InsightFace `buffalo_l`
for detection and 512-feature embedding extraction. Uploaded images and
embeddings are processed in memory; the API does not write them to disk or log
request bodies.

### Run locally

From this directory, create a Python 3.12 environment, install `uv`, then run
`uv sync` to install the dependencies from `pyproject.toml`. The uv
configuration excludes InsightFace's desktop `opencv-python` dependency so
only the headless OpenCV distribution is installed. Start the app with:

```powershell
uv run python -m api.index
```

After `uv sync`, verify the Vercel-style scikit-image vendor import with:

```powershell
uv run python -m unittest discover -s tests
```

Open `http://127.0.0.1:5000/`. Camera access works on localhost; deployed camera
access requires a secure HTTPS origin.

Set `INSIGHTFACE_ROOT` if the `buffalo_l` package is cached outside the default
`~/.insightface` directory. Set `MODEL_DIR` only if the private classifier
files are stored outside `models/`.

### Endpoints

- `GET /api/health` returns a lightweight service health response. It does not
  load models.
- `POST /api/recognize` accepts JSON with an explicit consent flag and an image
  data URL:

```json
{
  "consent": true,
  "image": "data:image/jpeg;base64,..."
}
```

JPEG, PNG, and WebP images up to 3 MiB are accepted, with dimension limits. The
base64 JSON request remains below Vercel's standard 4.5 MB Function body limit.
A single detected face returns a participant ID and embedding dimension. If the
predicted label has been explicitly approved for name display, the response
also includes its approved participant name; otherwise the participant ID
remains the display fallback. No face or multiple faces returns a distinct
status without an SVM prediction. The API does not return confidence scores.
A participant ID is a pseudonymous class identifier, not a verified identity.
Compatibility with the original training preprocessing has not been
established.
The saved SVC is a closed-set classifier and has no validated rejection rule,
so it will produce a class prediction for a single detected face even when
that label is wrong. No `Unknown` threshold has been invented.

The `consent` field is a required caller declaration. The interface asks the
person in front of the camera for consent before enabling the camera, and sends
one frame only after they press Capture. The API cannot independently verify
identity or consent.

The trained pickle files and local `test_images/` are excluded by `.gitignore`.
Do not commit them to a public repository.

### Vercel Hobby preparation

This project is configured for Vercel's Python 3.12 runtime. Vercel serves the
frontend from `public/` and invokes the Flask app in `api/index.py`; the browser
continues to call the same-origin `/api/recognize` endpoint. Private model files
are stored only in `.vercel-runtime/` inside the Python Function bundle, never
in `public/`. The deployment source excludes local model copies, test images,
and the local `work/` directory.

The Vercel build script downloads the official `buffalo_l` archive, verifies
its published SHA-256 digest, and extracts its ONNX files before packaging. It
does not download models during a recognition request. The existing SVM and
label encoder are fetched from private, read-only HTTPS artifact URLs during
the build and checked against SHA-256 values. Configure these four Vercel
environment variables for the Preview environment; never put their values in
this repository:

- `FACE_SVM_MODEL_URL`
- `FACE_SVM_MODEL_SHA256`
- `FACE_LABEL_ENCODER_URL`
- `FACE_LABEL_ENCODER_SHA256`

Use short-lived signed URLs that can read only the named artifact. The build
fails closed if either URL or digest is missing or invalid. The URL and digest
variables are removed from the running Function environment at startup. The
build outputs assets under `.vercel-runtime/models` and
`.vercel-runtime/insightface`. Set `MODEL_DIR=.vercel-runtime/models` and
`INSIGHTFACE_ROOT=.vercel-runtime/insightface` in Vercel's Preview environment
settings; they are paths, not model contents or credentials. A private build
marker also makes the Function fail closed if Vercel's system environment
variables are not enabled.

To display a participant name, set the private Vercel runtime environment
variable `APPROVED_PARTICIPANT_DISPLAY_NAMES` to a JSON object mapping an exact
label from `label_encoder.pkl` to the participant-approved display name. Add
only labels for participants who explicitly approved name display. Keep this
variable out of source control; an unset, invalid, or unmatched entry falls
back to the participant ID without exposing other labels.

The included model bundle is larger than Vercel's standard Python function
bundle limit, so the project requires Vercel's Large Functions beta. New
projects are eligible by default; an existing project may need
`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`. That beta supports Python on Hobby with
Fluid Compute, whose Hobby limit is 2 GB memory and 300 seconds per request.
The configured 3 MiB image limit fits the standard 4.5 MB request limit after
base64 encoding. The 20 MiB request-body beta requires 4 GB memory and is not
available on Hobby, but this project does not need it.

The function initializes one cached InsightFace session per warm process and
checks the bundled files before initialization, so it will not download the
face model on a live request. Vercel can start separate instances, each with
its own cold start and model memory use. This code and configuration have not
yet been built or run on Vercel; verify bundle size, cold-start time, and peak
memory in a Preview deployment before considering production use.

InsightFace's published model zoo states that its models are for
non-commercial research purposes only. Keep this project within that use
restriction. The application is intended only for voluntary, consented
participants and must not be used for surveillance, attendance enforcement,
or disciplinary decisions.
