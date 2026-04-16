const statusNode = document.querySelector("#status");
const diagnosticNode = document.querySelector("#diagnostic");
const videoInput = document.querySelector("#videoInput");
const processButton = document.querySelector("#processButton");
const togglePlaybackButton = document.querySelector("#togglePlaybackButton");
const backgroundColorInput = document.querySelector("#backgroundColor");
const edgeBlurInput = document.querySelector("#edgeBlur");
const thresholdInput = document.querySelector("#threshold");
const previewModeInput = document.querySelector("#previewMode");
const sourcePreview = document.querySelector("#sourcePreview");
const outputCanvas = document.querySelector("#outputCanvas");
const resultVideo = document.querySelector("#resultVideo");
const downloadLink = document.querySelector("#downloadLink");

const ctx = outputCanvas.getContext("2d", { willReadFrequently: true });

const state = {
  detector: null,
  sourceUrl: "",
  animationFrame: 0,
  isPreviewing: false,
  isProcessing: false,
  lastObjectUrl: "",
};

backgroundColorInput.value = "#000000";
backgroundColorInput.disabled = true;
backgroundColorInput.title = "当前版本固定输出纯黑背景";
previewModeInput.value = "mask";
thresholdInput.value = "0.2";

function setStatus(message) {
  statusNode.textContent = message;
}

function setDiagnostic(message) {
  diagnosticNode.textContent = `识别诊断：${message}`;
}

function resetDownload() {
  if (state.lastObjectUrl) {
    URL.revokeObjectURL(state.lastObjectUrl);
    state.lastObjectUrl = "";
  }

  resultVideo.removeAttribute("src");
  resultVideo.load();
  downloadLink.removeAttribute("href");
  downloadLink.removeAttribute("download");
  downloadLink.classList.add("disabled");
  downloadLink.setAttribute("aria-disabled", "true");
}

function fitCanvasToVideo(video) {
  const width = video.videoWidth || 1280;
  const height = video.videoHeight || 720;
  outputCanvas.width = width;
  outputCanvas.height = height;
}

async function loadDetector() {
  let backend = "webgl";
  setStatus("正在初始化 TensorFlow.js 后端...");

  try {
    await tf.setBackend("webgl");
    await tf.ready();
  } catch (error) {
    console.warn("WebGL backend unavailable, falling back to CPU.", error);
    backend = "cpu";
    await tf.setBackend("cpu");
    await tf.ready();
  }

  setStatus("正在加载 BlazePose GHUM Heavy（MediaPipe runtime）...");
  state.detector = await poseDetection.createDetector(
    poseDetection.SupportedModels.BlazePose,
    {
      runtime: "mediapipe",
      solutionPath: "https://cdn.jsdelivr.net/npm/@mediapipe/pose",
      enableSmoothing: true,
      enableSegmentation: true,
      smoothSegmentation: true,
      modelType: "heavy",
    }
  );

  setStatus("模型已就绪，可以导入视频。默认先看掩码预览。");
  setDiagnostic("模型已加载，等待视频输入");
}

async function createPoseMask(pose) {
  if (!pose?.segmentation?.mask) {
    return null;
  }

  const rawMask = await pose.segmentation.mask.toImageData();
  const mask = new ImageData(rawMask.width, rawMask.height);
  const threshold = Number(thresholdInput.value) * 255;
  const blurAmount = Math.max(0, Number(edgeBlurInput.value));
  const source = rawMask.data;
  const target = mask.data;

  for (let i = 0; i < source.length; i += 4) {
    const probability = source[i + 3];
    const foreground = probability >= threshold ? 255 : 0;
    target[i] = foreground;
    target[i + 1] = foreground;
    target[i + 2] = foreground;
    target[i + 3] = 255;
  }

  if (blurAmount === 0) {
    return mask;
  }

  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = mask.width;
  tempCanvas.height = mask.height;
  const tempCtx = tempCanvas.getContext("2d");
  tempCtx.putImageData(mask, 0, 0);

  const blurredCanvas = document.createElement("canvas");
  blurredCanvas.width = mask.width;
  blurredCanvas.height = mask.height;
  const blurredCtx = blurredCanvas.getContext("2d");
  blurredCtx.filter = `blur(${blurAmount}px)`;
  blurredCtx.drawImage(tempCanvas, 0, 0);
  return blurredCtx.getImageData(0, 0, blurredCanvas.width, blurredCanvas.height);
}

function getMaskStats(mask) {
  const data = mask.data;
  let foregroundPixels = 0;
  let maxValue = 0;

  for (let i = 0; i < data.length; i += 4) {
    const value = data[i];
    if (value > 127) {
      foregroundPixels += 1;
    }
    if (value > maxValue) {
      maxValue = value;
    }
  }

  return {
    coverage: foregroundPixels / (mask.width * mask.height),
    maxValue,
  };
}

function drawMaskPreview(mask) {
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = mask.width;
  maskCanvas.height = mask.height;
  const maskCtx = maskCanvas.getContext("2d");
  maskCtx.putImageData(mask, 0, 0);
  ctx.drawImage(maskCanvas, 0, 0, outputCanvas.width, outputCanvas.height);
}

function compositePersonOnBlack(mask) {
  const imageData = ctx.getImageData(0, 0, outputCanvas.width, outputCanvas.height);
  const pixels = imageData.data;
  const maskData = mask.data;

  for (let i = 0; i < pixels.length; i += 4) {
    const alpha = maskData[i] / 255;
    pixels[i] = Math.round(pixels[i] * alpha);
    pixels[i + 1] = Math.round(pixels[i + 1] * alpha);
    pixels[i + 2] = Math.round(pixels[i + 2] * alpha);
    pixels[i + 3] = 255;
  }

  ctx.putImageData(imageData, 0, 0);
}

async function renderSegmentationFrame() {
  if (!state.detector || sourcePreview.readyState < 2) {
    return;
  }

  const poses = await state.detector.estimatePoses(
    sourcePreview,
    { flipHorizontal: false },
  );

  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, outputCanvas.width, outputCanvas.height);
  ctx.drawImage(sourcePreview, 0, 0, outputCanvas.width, outputCanvas.height);

  const pose = poses[0];
  if (!pose?.segmentation?.mask) {
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, outputCanvas.width, outputCanvas.height);
    setDiagnostic("当前帧没有返回 BlazePose 分割结果");
    if (!sourcePreview.paused) {
      setStatus("当前帧未检测到人体，请尝试让人物更大、更亮，或从视频中段开始测试。");
    }
    return;
  }

  const mask = await createPoseMask(pose);
  if (!mask) {
    setDiagnostic("分割掩码生成失败");
    return;
  }

  const { coverage, maxValue } = getMaskStats(mask);
  const coveragePercent = (coverage * 100).toFixed(2);
  const maxProbability = (maxValue / 255).toFixed(3);

  if (coverage < 0.002) {
    setDiagnostic(`人体掩码覆盖率仅 ${coveragePercent}%，最大概率 ${maxProbability}`);
  } else {
    setDiagnostic(`人体掩码覆盖率 ${coveragePercent}%，最大概率 ${maxProbability}`);
  }

  if (previewModeInput.value === "mask") {
    drawMaskPreview(mask);
    if (!sourcePreview.paused) {
      setStatus("掩码预览中：白色为人体，黑色为背景。");
    }
    return;
  }

  compositePersonOnBlack(mask);
  if (!sourcePreview.paused) {
    setStatus("黑底扣像预览中：仅保留人体区域。");
  }
}

async function previewLoop() {
  if (!state.isPreviewing || state.isProcessing) {
    return;
  }

  await renderSegmentationFrame();
  state.animationFrame = requestAnimationFrame(() => {
    void previewLoop();
  });
}

function stopPreviewLoop() {
  state.isPreviewing = false;
  if (state.animationFrame) {
    cancelAnimationFrame(state.animationFrame);
    state.animationFrame = 0;
  }
}

async function startPreviewLoop() {
  if (state.isPreviewing || state.isProcessing) {
    return;
  }

  state.isPreviewing = true;
  await previewLoop();
}

function setButtonsForVideoReady() {
  processButton.disabled = false;
  togglePlaybackButton.disabled = false;
  togglePlaybackButton.textContent = sourcePreview.paused ? "播放原视频" : "暂停原视频";
}

async function processVideo() {
  if (!state.detector || state.isProcessing || !sourcePreview.src) {
    return;
  }

  state.isProcessing = true;
  stopPreviewLoop();
  processButton.disabled = true;
  togglePlaybackButton.disabled = true;
  resetDownload();

  sourcePreview.pause();
  sourcePreview.currentTime = 0;
  fitCanvasToVideo(sourcePreview);

  const fps = 30;
  const stream = outputCanvas.captureStream(fps);
  const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
    ? "video/webm;codecs=vp9"
    : "video/webm";
  const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 6_000_000 });
  const chunks = [];

  recorder.addEventListener("dataavailable", (event) => {
    if (event.data.size > 0) {
      chunks.push(event.data);
    }
  });

  const finished = new Promise((resolve) => {
    recorder.addEventListener("stop", resolve, { once: true });
  });

  setStatus("开始逐帧处理并录制纯黑背景的人体扣像视频...");
  recorder.start();
  await sourcePreview.play();

  while (!sourcePreview.paused && !sourcePreview.ended) {
    await renderSegmentationFrame();
    await new Promise((resolve) => requestAnimationFrame(resolve));
  }

  recorder.stop();
  await finished;

  const blob = new Blob(chunks, { type: mimeType });
  const objectUrl = URL.createObjectURL(blob);
  state.lastObjectUrl = objectUrl;
  resultVideo.src = objectUrl;
  resultVideo.load();
  downloadLink.href = objectUrl;
  downloadLink.download = `segmented-black-bg-${Date.now()}.webm`;
  downloadLink.classList.remove("disabled");
  downloadLink.setAttribute("aria-disabled", "false");

  setStatus("处理完成，可以播放或下载纯黑背景的人体扣像视频。");
  sourcePreview.currentTime = 0;
  state.isProcessing = false;
  setButtonsForVideoReady();
  await renderSegmentationFrame();
}

videoInput.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) {
    return;
  }

  stopPreviewLoop();
  resetDownload();

  if (state.sourceUrl) {
    URL.revokeObjectURL(state.sourceUrl);
  }

  state.sourceUrl = URL.createObjectURL(file);
  sourcePreview.src = state.sourceUrl;
  sourcePreview.load();

  await new Promise((resolve) => {
    sourcePreview.onloadedmetadata = resolve;
  });

  fitCanvasToVideo(sourcePreview);
  ctx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
  setButtonsForVideoReady();
  setStatus(`已载入视频：${file.name}`);
  setDiagnostic("已载入视频，等待首帧分割结果");
  await renderSegmentationFrame();
});

togglePlaybackButton.addEventListener("click", async () => {
  if (!sourcePreview.src || state.isProcessing) {
    return;
  }

  if (sourcePreview.paused) {
    await sourcePreview.play();
    await startPreviewLoop();
  } else {
    sourcePreview.pause();
  }

  togglePlaybackButton.textContent = sourcePreview.paused ? "播放原视频" : "暂停原视频";
});

processButton.addEventListener("click", () => {
  void processVideo();
});

sourcePreview.addEventListener("play", () => {
  togglePlaybackButton.textContent = "暂停原视频";
  void startPreviewLoop();
});

sourcePreview.addEventListener("pause", () => {
  togglePlaybackButton.textContent = "播放原视频";
  if (!state.isProcessing) {
    stopPreviewLoop();
  }
});

sourcePreview.addEventListener("ended", () => {
  togglePlaybackButton.textContent = "播放原视频";
  if (!state.isProcessing) {
    stopPreviewLoop();
  }
});

for (const input of [edgeBlurInput, thresholdInput, previewModeInput]) {
  input.addEventListener("input", () => {
    if (sourcePreview.src) {
      void renderSegmentationFrame();
    }
  });
}

void loadDetector().catch((error) => {
  console.error(error);
  setStatus("模型加载失败，请检查网络后刷新页面重试。");
  setDiagnostic("模型初始化失败");
});
