(() => {
  "use strict";

  const MAX_IMAGE_BYTES = 3 * 1024 * 1024;
  const JPEG_DATA_URL_PREFIX = "data:image/jpeg;base64,";
  const MAX_IMAGE_DATA_URL_LENGTH =
    JPEG_DATA_URL_PREFIX.length + 4 * Math.ceil(MAX_IMAGE_BYTES / 3);

  const screenElements = {
    overview: document.getElementById("overview-screen"),
    recognition: document.getElementById("recognition-screen"),
  };
  const sidebar = document.getElementById("site-sidebar");
  const menuButton = document.getElementById("mobile-menu-button");
  const consentCheck = document.getElementById("consent-check");
  const startButton = document.getElementById("start-camera");
  const stopButton = document.getElementById("stop-camera");
  const captureButton = document.getElementById("capture-face");
  const endSessionButton = document.getElementById("end-session");
  const video = document.getElementById("webcam-preview");
  const cameraFrame = document.getElementById("camera-frame");
  const cameraState = document.querySelector(".camera-state");
  const cameraStateLabel = document.getElementById("camera-state-label");
  const sessionBadge = document.querySelector(".session-badge");
  const sessionLabel = document.getElementById("session-label");
  const resultCard = document.getElementById("result-card");
  const resultLabel = document.getElementById("result-label");
  const resultTitle = document.getElementById("result-title");
  const resultMessage = document.getElementById("result-message");
  const predictionOutput = document.getElementById("prediction-output");
  const participantDisplay = document.getElementById("participant-display");
  const resultLoading = document.getElementById("result-loading");
  const breadcrumbCurrent = document.getElementById("breadcrumb-current");

  let activeScreen = "overview";
  let cameraStream = null;
  let cameraStarting = false;
  let cameraRequestVersion = 0;
  let requestController = null;
  let requestInProgress = false;

  function setResult(state, label, title, message, id = "", name = "") {
    resultCard.dataset.state = state;
    resultLabel.textContent = label;
    resultTitle.textContent = title;
    resultMessage.textContent = message;
    participantDisplay.textContent = name
      ? `Participant Name: ${name}`
      : id
        ? `Participant ID ${id}`
        : "Participant ID —";
    predictionOutput.hidden = !id;
    resultLoading.hidden = state !== "loading";
  }

  function updateControls() {
    const consented = consentCheck.checked;
    startButton.disabled = !consented || Boolean(cameraStream) || cameraStarting;
    stopButton.disabled = !cameraStream;
    captureButton.disabled = !cameraStream || requestInProgress || cameraStarting;
  }

  function setCameraState(state) {
    const isRunning = state === "running";
    cameraState.classList.toggle("is-running", isRunning);
    sessionBadge.classList.toggle("is-running", isRunning);
    cameraStateLabel.textContent = state === "starting" ? "Starting camera…" : isRunning ? "Camera on" : "Camera off";
    sessionLabel.textContent = isRunning ? "Camera session active" : "Session not started";
    cameraFrame.classList.toggle("has-video", isRunning);
  }

  function stopCamera({ abortRequest = false, quiet = false } = {}) {
    cameraRequestVersion += 1;
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    video.pause();
    video.srcObject = null;
    cameraStarting = false;
    setCameraState("off");

    if (abortRequest && requestController) {
      requestController.abort();
      requestController = null;
    }

    updateControls();
    if (!quiet && activeScreen === "recognition" && !requestInProgress) {
      setResult("idle", "READY", "Camera stopped", "Your camera is off. You can start it again after consent.");
    }
  }

  function closeMobileMenu() {
    sidebar.classList.remove("is-open");
    menuButton.setAttribute("aria-expanded", "false");
    menuButton.setAttribute("aria-label", "Open navigation");
  }

  function showScreen(screenName) {
    if (!screenElements[screenName]) return;

    if (activeScreen === "recognition" && screenName !== "recognition") {
      stopCamera({ abortRequest: true, quiet: true });
    }

    activeScreen = screenName;
    Object.entries(screenElements).forEach(([name, element]) => {
      const active = name === screenName;
      element.hidden = !active;
      element.setAttribute("aria-hidden", String(!active));
    });
    document.querySelectorAll("[data-screen-target]").forEach((button) => {
      if (button.classList.contains("nav-item")) {
        const active = button.dataset.screenTarget === screenName;
        button.classList.toggle("is-active", active);
        if (active) button.setAttribute("aria-current", "page");
        else button.removeAttribute("aria-current");
      }
    });
    breadcrumbCurrent.textContent = screenName === "recognition" ? "Recognition workspace" : "Overview";
    closeMobileMenu();
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (screenName === "recognition") updateControls();
  }

  async function startCamera() {
    if (!consentCheck.checked) {
      setResult("error", "CONSENT REQUIRED", "Consent is required", "Read the notice and select the consent box before starting the camera.");
      updateControls();
      return;
    }
    if (activeScreen !== "recognition" || cameraStream || cameraStarting) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setResult("error", "CAMERA UNAVAILABLE", "Secure camera access is needed", "Open this project on localhost or a secure HTTPS page, then try again.");
      return;
    }

    cameraStarting = true;
    const requestVersion = ++cameraRequestVersion;
    setCameraState("starting");
    updateControls();
    setResult("loading", "CAMERA", "Connecting to camera", "Your browser will ask for camera permission. No image is being sent.");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      });

      if (
        requestVersion !== cameraRequestVersion ||
        activeScreen !== "recognition" ||
        !consentCheck.checked ||
        document.hidden
      ) {
        stream.getTracks().forEach((track) => track.stop());
        cameraStarting = false;
        setCameraState("off");
        updateControls();
        return;
      }

      cameraStream = stream;
      video.srcObject = stream;
      await video.play();
      cameraStarting = false;
      setCameraState("running");
      updateControls();
      setResult("idle", "CAMERA READY", "Camera preview is on", "Nothing will be captured or sent until you press Capture Face.");
    } catch (error) {
      if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
      cameraStarting = false;
      video.srcObject = null;
      setCameraState("off");
      updateControls();

      let message = "The camera could not be started. Check browser permissions and try again.";
      if (error?.name === "NotAllowedError" || error?.name === "PermissionDeniedError") {
        message = "Camera permission was not granted. No image was sent.";
      } else if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") {
        message = "No camera was found on this device.";
      } else if (error?.name === "NotReadableError" || error?.name === "TrackStartError") {
        message = "The camera may already be in use by another app.";
      }
      setResult("error", "CAMERA ERROR", "Could not start camera", message);
    }
  }

  function showApiResult(data) {
    if (data?.status === "no_face") {
      setResult("no-face", "NO FACE", "No face detected", "Adjust the camera framing and choose Capture Face to try again.");
      return;
    }
    if (data?.status === "multiple_faces") {
      setResult("multiple", "MULTIPLE FACES", "Multiple faces detected", "For privacy, the model prediction was skipped. Make sure only the consenting participant is in frame.");
      return;
    }
    if (data?.status === "prediction") {
      const id = data?.prediction?.participant_id;
      if (typeof id !== "string" || !/^P-\d{3}$/.test(id)) {
        throw new Error("The API returned an invalid participant ID.");
      }
      const name =
        typeof data?.prediction?.participant_name === "string"
          ? data.prediction.participant_name.trim()
          : "";
      setResult(
        "prediction",
        "FACE DETECTED",
        "Face detected",
        "Model prediction only — this is not a verified identity.",
        id,
        name
      );
      return;
    }
    throw new Error("The API returned an unexpected response.");
  }

  async function captureFace() {
    if (!consentCheck.checked || !cameraStream || requestInProgress) return;
    if (!video.videoWidth || !video.videoHeight) {
      setResult("error", "CAPTURE ERROR", "Camera is not ready", "Wait for the video preview, then press Capture Face.");
      return;
    }

    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const context = canvas.getContext("2d", { alpha: false });
    if (!context) {
      setResult("error", "CAPTURE ERROR", "Capture could not start", "This browser could not prepare an image for the API.");
      return;
    }

    let imageDataUrl = "";
    requestInProgress = true;
    requestController = new AbortController();
    updateControls();
    setResult("loading", "PROCESSING", "Processing your capture", "The image is being sent to the recognition API for this request only.");

    try {
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      imageDataUrl = canvas.toDataURL("image/jpeg", 0.84);
      if (imageDataUrl.length > MAX_IMAGE_DATA_URL_LENGTH) {
        setResult(
          "error",
          "IMAGE TOO LARGE",
          "Capture is too large",
          "This capture exceeds the 3 MiB limit. Retake it with a simpler background or lower image detail."
        );
        return;
      }
      const response = await fetch("/api/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
        signal: requestController.signal,
        body: JSON.stringify({ consent: true, image: imageDataUrl }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        const serverMessage = data?.error?.message;
        throw new Error(typeof serverMessage === "string" ? serverMessage : `The API returned an error (${response.status}).`);
      }
      if (activeScreen === "recognition") showApiResult(data);
    } catch (error) {
      if (error?.name === "AbortError") {
        if (activeScreen === "recognition") {
          setResult("idle", "CANCELLED", "Request cancelled", "The recognition request was cancelled when the session ended.");
        }
      } else if (activeScreen === "recognition") {
        setResult("error", "PROCESSING ERROR", "Could not process capture", error?.message || "Check your connection and try again.");
      }
    } finally {
      imageDataUrl = "";
      canvas.width = 0;
      canvas.height = 0;
      requestController = null;
      requestInProgress = false;
      updateControls();
    }
  }

  document.querySelectorAll("[data-screen-target]").forEach((button) => {
    button.addEventListener("click", () => showScreen(button.dataset.screenTarget));
  });

  menuButton.addEventListener("click", () => {
    const isOpen = sidebar.classList.toggle("is-open");
    menuButton.setAttribute("aria-expanded", String(isOpen));
    menuButton.setAttribute("aria-label", isOpen ? "Close navigation" : "Open navigation");
  });
  document.addEventListener("click", (event) => {
    if (sidebar.classList.contains("is-open") && !sidebar.contains(event.target) && !menuButton.contains(event.target)) {
      closeMobileMenu();
    }
  });

  consentCheck.addEventListener("change", () => {
    if (!consentCheck.checked) {
      stopCamera({ abortRequest: true, quiet: true });
      setResult("idle", "CONSENT REQUIRED", "Camera stopped", "Consent was withdrawn. Select the box again before starting another session.");
    } else {
      setResult("idle", "READY", "Ready when you are", "Start the camera when you choose. No image is captured automatically.");
    }
    updateControls();
  });

  startButton.addEventListener("click", startCamera);
  stopButton.addEventListener("click", () => stopCamera());
  captureButton.addEventListener("click", captureFace);
  endSessionButton.addEventListener("click", () => {
    stopCamera({ abortRequest: true, quiet: true });
    showScreen("overview");
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopCamera({ abortRequest: true, quiet: true });
  });
  window.addEventListener("pagehide", () => stopCamera({ abortRequest: true, quiet: true }));
  window.addEventListener("beforeunload", () => stopCamera({ abortRequest: true, quiet: true }));

  updateControls();
})();
