/**
 * Road Damage Detection and Relative Severity Analysis
 * Frontend Client Application
 */

// Global State
let currentPhotoFile = null;
let currentVideoFile = null;
let lastPhotoResults = null;
let lastVideoResults = null;

// Live Camera State
let liveSessionId = null;
let liveStream = null;
let liveProcessInterval = null;
let isProcessingLiveFrame = false;
let lastCompletedLiveSession = null;
let isSimulatedLive = false;

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initUploaders();
  initSampleButtons();
  initActionButtons();
  initLiveCameraControls();
  initViewSwitcher();
  initComparisonSlider();
  initTableFilters();
  checkApiHealth();
});

// ==============================================================================
// TOAST NOTIFICATIONS
// ==============================================================================
function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;

  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  const icon = type === "success" ? "✅" : type === "warning" ? "⚠️" : type === "error" ? "❌" : "ℹ️";
  toast.innerHTML = `<span>${icon}</span> <span>${message}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 0.4s";
    setTimeout(() => toast.remove(), 400);
  }, 3500);
}

// ==============================================================================
// TAB NAVIGATION
// ==============================================================================
function initTabs() {
  const tabButtons = document.querySelectorAll(".nav-tab-btn");
  const tabContents = document.querySelectorAll(".tab-content");

  tabButtons.forEach((btn) => {
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", btn.classList.contains("active") ? "true" : "false");
    btn.addEventListener("click", () => {
      tabButtons.forEach((b) => b.classList.remove("active"));
      tabContents.forEach((c) => c.classList.remove("active"));

      btn.classList.add("active");
      tabButtons.forEach((b) => b.setAttribute("aria-selected", b === btn ? "true" : "false"));
      const targetId = btn.getAttribute("data-tab");
      const targetContent = document.getElementById(targetId);
      if (targetContent) {
        targetContent.classList.add("active");
        targetContent.setAttribute("role", "tabpanel");
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });
}

// ==============================================================================
// INTERACTIVE VIEW SWITCHER & BEFORE/AFTER SPLIT SLIDER
// ==============================================================================
function initViewSwitcher() {
  const btnSide = document.getElementById("btn-view-sidebyside");
  const btnSlider = document.getElementById("btn-view-slider");
  const viewSide = document.getElementById("photo-view-sidebyside");
  const viewSlider = document.getElementById("photo-view-slider");

  if (!btnSide || !btnSlider) return;

  btnSide.addEventListener("click", () => {
    btnSide.classList.add("active");
    btnSlider.classList.remove("active");
    viewSide.style.display = "grid";
    viewSlider.style.display = "none";
  });

  btnSlider.addEventListener("click", () => {
    btnSlider.classList.add("active");
    btnSide.classList.remove("active");
    viewSide.style.display = "none";
    viewSlider.style.display = "block";
    updateSliderImages();
  });
}

function updateSliderImages() {
  if (!lastPhotoResults) return;
  const imgOrig = document.getElementById("slider-img-original");
  const imgAnnot = document.getElementById("slider-img-annotated");

  if (imgOrig && lastPhotoResults.images.original) {
    imgOrig.src = lastPhotoResults.images.original;
  }
  if (imgAnnot && lastPhotoResults.images.annotated) {
    imgAnnot.src = lastPhotoResults.images.annotated;
  }
}

function initComparisonSlider() {
  const wrapper = document.getElementById("comparison-slider-wrapper");
  const overlay = document.getElementById("slider-overlay");
  const handle = document.getElementById("slider-handle");

  if (!wrapper || !overlay || !handle) return;

  let isDragging = false;

  const moveSlider = (clientX) => {
    const rect = wrapper.getBoundingClientRect();
    let posX = clientX - rect.left;
    posX = Math.max(0, Math.min(posX, rect.width));
    const pct = (posX / rect.width) * 100;

    overlay.style.width = `${pct}%`;
    handle.style.left = `${pct}%`;
  };

  const startDrag = (e) => {
    isDragging = true;
    moveSlider(e.clientX || (e.touches && e.touches[0].clientX));
  };

  const stopDrag = () => {
    isDragging = false;
  };

  const onDrag = (e) => {
    if (!isDragging) return;
    moveSlider(e.clientX || (e.touches && e.touches[0].clientX));
  };

  handle.addEventListener("mousedown", startDrag);
  wrapper.addEventListener("mousedown", startDrag);
  window.addEventListener("mouseup", stopDrag);
  window.addEventListener("mousemove", onDrag);

  handle.addEventListener("touchstart", startDrag);
  wrapper.addEventListener("touchstart", startDrag);
  window.addEventListener("touchend", stopDrag);
  window.addEventListener("touchmove", onDrag);
}

// ==============================================================================
// TABLE FILTERING CHIPS
// ==============================================================================
function initTableFilters() {
  const chips = document.querySelectorAll(".filter-chips button[data-filter]");
  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      chips.forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      const filterType = chip.getAttribute("data-filter");
      filterCandidateTable(filterType);
    });
  });
}

function filterCandidateTable(filterType) {
  if (!lastPhotoResults) return;
  const tbody = document.getElementById("photo-candidates-tbody");
  tbody.innerHTML = "";

  let filtered = lastPhotoResults.candidate_regions;
  if (filterType === "pothole") {
    filtered = filtered.filter((r) => r.damage_type === "candidate_pothole");
  } else if (filterType === "crack") {
    filtered = filtered.filter((r) => r.damage_type === "candidate_crack");
  } else if (filterType === "high") {
    filtered = filtered.filter((r) => r.severity_level === "High");
  }

  if (filtered.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--text-muted);">No candidate damage matches filter '${filterType}'.</td></tr>`;
    return;
  }

  filtered.forEach((r) => {
    const tr = document.createElement("tr");
    const typeClass = r.damage_type === "candidate_pothole" ? "pothole" : "crack";
    const sevClass = r.severity_level;

    let scaledText = "-";
    if (r.approx_real_area_cm2) {
      scaledText = `~${r.approx_real_area_cm2} cm²`;
      if (r.approx_real_length_cm) scaledText += ` / ~${r.approx_real_length_cm} cm`;
    }

    tr.innerHTML = `
      <td><strong>#${r.id}</strong></td>
      <td><span class="badge-type ${typeClass}">${r.display_name}</span></td>
      <td>${r.area_px} px</td>
      <td>${r.solidity}</td>
      <td>${r.circularity}</td>
      <td>${r.intensity_contrast > 0 ? "+" : ""}${r.intensity_contrast}</td>
      <td><strong>${r.severity_score}</strong> <span class="badge-sev ${sevClass}">${r.severity_level}</span></td>
      <td>${r.confidence}</td>
      <td>${scaledText}</td>
    `;
    tbody.appendChild(tr);
  });
}

// ==============================================================================
// HEALTH CHECK
// ==============================================================================
async function checkApiHealth() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      const data = await res.json();
      console.log("Backend API connected:", data);
    }
  } catch (err) {
    console.warn("Could not reach backend API:", err);
  }
}

// ==============================================================================
// FILE UPLOADER & DRAG-AND-DROP
// ==============================================================================
function initUploaders() {
  // Photo Dropzone
  const photoDrop = document.getElementById("photo-dropzone");
  const photoInput = document.getElementById("photo-file-input");

  if (photoDrop && photoInput) {
    photoDrop.addEventListener("click", () => photoInput.click());
    photoInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handlePhotoSelected(e.target.files[0]);
      }
    });

    setupDragAndDrop(photoDrop, (file) => handlePhotoSelected(file));
  }

  // Video Dropzone
  const videoDrop = document.getElementById("video-dropzone");
  const videoInput = document.getElementById("video-file-input");

  if (videoDrop && videoInput) {
    videoDrop.addEventListener("click", () => videoInput.click());
    videoInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleVideoSelected(e.target.files[0]);
      }
    });

    setupDragAndDrop(videoDrop, (file) => handleVideoSelected(file));
  }
}

function setupDragAndDrop(element, onFileDropped) {
  element.addEventListener("dragover", (e) => {
    e.preventDefault();
    element.classList.add("dragover");
  });

  element.addEventListener("dragleave", () => {
    element.classList.remove("dragover");
  });

  element.addEventListener("drop", (e) => {
    e.preventDefault();
    element.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFileDropped(e.dataTransfer.files[0]);
    }
  });
}

function handlePhotoSelected(file) {
  currentPhotoFile = file;
  document.getElementById("photo-file-name").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  document.getElementById("btn-analyze-photo").disabled = false;

  // Show local preview
  const reader = new FileReader();
  reader.onload = (e) => {
    const origImg = document.getElementById("photo-orig-preview");
    if (origImg) origImg.src = e.target.result;
    document.getElementById("photo-results-section").style.display = "none";
  };
  reader.readAsDataURL(file);
}

function handleVideoSelected(file) {
  currentVideoFile = file;
  document.getElementById("video-file-name").textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
  document.getElementById("btn-analyze-video").disabled = false;
  document.getElementById("video-results-section").style.display = "none";
}

// ==============================================================================
// BUILT-IN SAMPLE LOADERS
// ==============================================================================
function initSampleButtons() {
  document.querySelectorAll(".btn-sample").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sampleType = btn.getAttribute("data-sample");
      try {
        btn.disabled = true;
        btn.textContent = "Loading...";

        const res = await fetch(`/api/samples/${sampleType}`);
        if (!res.ok) throw new Error("Sample file request failed");

        const blob = await res.blob();
        if (sampleType === "video") {
          const file = new File([blob], "sample_road_clip.mp4", { type: "video/mp4" });
          handleVideoSelected(file);
          // Switch to video tab
          document.querySelector('[data-tab="tab-video"]').click();
          showToast("Loaded built-in test video clip", "success");
        } else {
          const ext = sampleType === "combined" ? "png" : "jpg";
          const file = new File([blob], `sample_${sampleType}.${ext}`, { type: `image/${ext}` });
          handlePhotoSelected(file);
          // Switch to photo tab
          document.querySelector('[data-tab="tab-photo"]').click();
          showToast(`Loaded built-in test ${sampleType} image`, "success");
        }
      } catch (err) {
        alert("Could not load sample asset: " + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = btn.getAttribute("data-original-label") || btn.textContent;
      }
    });
  });
}

// ==============================================================================
// ANALYSIS ACTIONS
// ==============================================================================
function initActionButtons() {
  // Analyze Photo Button
  const btnPhoto = document.getElementById("btn-analyze-photo");
  if (btnPhoto) {
    btnPhoto.addEventListener("click", runPhotoAnalysis);
  }

  // Analyze Video Button
  const btnVideo = document.getElementById("btn-analyze-video");
  if (btnVideo) {
    btnVideo.addEventListener("click", runVideoAnalysis);
  }

  // Scale calibration toggle
  const chkScale = document.getElementById("chk-enable-scale");
  const scaleInput = document.getElementById("input-scale-val");
  if (chkScale && scaleInput) {
    chkScale.addEventListener("change", () => {
      scaleInput.disabled = !chkScale.checked;
    });
  }
}

async function runPhotoAnalysis() {
  if (!currentPhotoFile) return;

  const btn = document.getElementById("btn-analyze-photo");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span> Processing DIP Pipeline...`;

  const targetWidth = document.getElementById("select-target-width").value;
  const sensitivity = document.getElementById("select-sensitivity").value;
  const enableScale = document.getElementById("chk-enable-scale").checked;
  const scaleVal = enableScale ? document.getElementById("input-scale-val").value : null;

  const formData = new FormData();
  formData.append("file", currentPhotoFile);
  formData.append("target_width", targetWidth);
  formData.append("sensitivity", sensitivity);
  if (scaleVal) formData.append("cm_per_pixel", scaleVal);

  try {
    const res = await fetch("/api/analyze-photo", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const errData = await res.json();
      throw new Error(errData.detail || "Image analysis failed.");
    }

    const data = await res.json();
    lastPhotoResults = data;
    renderPhotoResults(data);
    showToast(`Analysis complete: ${data.counts.total} candidates detected`, "success");
  } catch (err) {
    alert("Analysis Error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "🚀 Analyze Road Photograph";
  }
}

function renderPhotoResults(data) {
  const section = document.getElementById("photo-results-section");
  section.style.display = "block";

  // Update slider images
  updateSliderImages();

  // Metrics
  document.getElementById("p-metric-total").textContent = data.counts.total;
  document.getElementById("p-metric-potholes").textContent = data.counts.potholes;
  document.getElementById("p-metric-cracks").textContent = data.counts.cracks;
  document.getElementById("p-metric-rsdi").textContent = data.road_surface_damage_index.toFixed(1);
  document.getElementById("p-metric-status").textContent = data.rsdi_status;

  // Images
  document.getElementById("photo-orig-preview").src = data.images.original;
  document.getElementById("photo-annotated-preview").src = data.images.annotated;

  // Candidate Table
  const tbody = document.getElementById("photo-candidates-tbody");
  tbody.innerHTML = "";

  if (data.candidate_regions.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--text-muted);">No candidate damage regions identified under current sensitivity.</td></tr>`;
  } else {
    data.candidate_regions.forEach((r) => {
      const tr = document.createElement("tr");
      const typeClass = r.damage_type === "candidate_pothole" ? "pothole" : "crack";
      const sevClass = r.severity_level;

      let scaledText = "-";
      if (r.approx_real_area_cm2) {
        scaledText = `~${r.approx_real_area_cm2} cm²`;
        if (r.approx_real_length_cm) scaledText += ` / ~${r.approx_real_length_cm} cm`;
      }

      tr.innerHTML = `
        <td><strong>#${r.id}</strong></td>
        <td><span class="badge-type ${typeClass}">${r.display_name}</span></td>
        <td>${r.area_px} px</td>
        <td>${r.solidity}</td>
        <td>${r.circularity}</td>
        <td>${r.intensity_contrast > 0 ? "+" : ""}${r.intensity_contrast}</td>
        <td><strong>${r.severity_score}</strong> <span class="badge-sev ${sevClass}">${r.severity_level}</span></td>
        <td>${r.confidence}</td>
        <td>${scaledText}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // Intermediate Stages
  const stagesGrid = document.getElementById("photo-stages-grid");
  stagesGrid.innerHTML = `
    <div class="stage-item"><img src="${data.images.stages.gray}" alt="Grayscale"><div class="stage-title">1. Grayscale & Blur</div></div>
    <div class="stage-item"><img src="${data.images.stages.clahe}" alt="CLAHE"><div class="stage-title">2. CLAHE Contrast</div></div>
    <div class="stage-item"><img src="${data.images.stages.canny}" alt="Canny"><div class="stage-title">3. Canny Edge Map</div></div>
    <div class="stage-item"><img src="${data.images.stages.thresh}" alt="Threshold"><div class="stage-title">4. Adaptive Threshold</div></div>
    <div class="stage-item"><img src="${data.images.stages.morph}" alt="Morphology"><div class="stage-title">5. Morphological Close</div></div>
  `;

  // Setup Download buttons
  setupDownloadButtons(data, false);
}

async function runVideoAnalysis() {
  if (!currentVideoFile) return;

  const btn = document.getElementById("btn-analyze-video");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span> Processing Video & Tracking Defects...`;

  const targetWidth = document.getElementById("select-target-width").value;
  const frameSkip = document.getElementById("select-frame-skip").value;
  const sensitivity = document.getElementById("select-sensitivity").value;
  const enableScale = document.getElementById("chk-enable-scale").checked;
  const scaleVal = enableScale ? document.getElementById("input-scale-val").value : null;

  const formData = new FormData();
  formData.append("file", currentVideoFile);
  formData.append("target_width", targetWidth);
  formData.append("frame_skip", frameSkip);
  formData.append("sensitivity", sensitivity);
  if (scaleVal) formData.append("cm_per_pixel", scaleVal);

  try {
    const res = await fetch("/api/analyze-video", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const errData = await res.json();
      throw new Error(errData.detail || "Video analysis failed.");
    }

    const data = await res.json();
    lastVideoResults = data;
    renderVideoResults(data);
  } catch (err) {
    alert("Video Analysis Error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "🚀 Analyze Video Stream";
  }
}

function renderVideoResults(data) {
  const section = document.getElementById("video-results-section");
  section.style.display = "block";

  // Metrics
  document.getElementById("v-metric-frames").textContent = `${data.frames_analyzed} / ${data.total_video_frames}`;
  document.getElementById("v-metric-raw").textContent = data.total_raw_detections;
  document.getElementById("v-metric-unique").textContent = data.unique_tracked_count;
  document.getElementById("v-metric-rsdi").textContent = data.road_surface_damage_index.toFixed(1);
  document.getElementById("v-metric-status").textContent = data.rsdi_status;

  // Video Player
  const videoElem = document.getElementById("video-output-player");
  const downloadLink = document.getElementById("btn-download-video-file");
  downloadLink.href = data.video_download_url;

  videoElem.src = data.video_download_url;
  videoElem.load();

  // Unique Tracks Table
  const tbody = document.getElementById("video-tracks-tbody");
  tbody.innerHTML = "";

  if (data.unique_tracks.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: var(--text-muted);">No unique candidate defects tracked.</td></tr>`;
  } else {
    data.unique_tracks.forEach((t) => {
      const tr = document.createElement("tr");
      const typeClass = t.damage_type === "candidate_pothole" ? "pothole" : "crack";
      const sevClass = t.severity_level;

      tr.innerHTML = `
        <td><strong>T${t.track_id}</strong></td>
        <td><span class="badge-type ${typeClass}">${t.display_name}</span></td>
        <td>Frames ${t.first_frame}–${t.last_frame} (${t.total_observations}x seen)</td>
        <td><strong>${t.median_severity}</strong></td>
        <td>${t.max_severity}</td>
        <td><span class="badge-sev ${sevClass}">${t.severity_level}</span></td>
        <td>${t.confidence}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // Draw Frame-by-Frame Canvas Timeline
  drawTimelineChart(data.frame_records);

  // Setup Download buttons
  setupDownloadButtons(data, true);
}

function drawTimelineChart(frameRecords) {
  const canvas = document.getElementById("timeline-canvas");
  if (!canvas || !frameRecords || frameRecords.length === 0) return;

  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  // Clear background
  ctx.fillStyle = "#131b2e";
  ctx.fillRect(0, 0, w, h);

  const padding = 40;
  const graphW = w - padding * 2;
  const graphH = h - padding * 2;

  // Find max detection count
  let maxDetections = 1;
  frameRecords.forEach((r) => {
    if (r.total_candidates > maxDetections) maxDetections = r.total_candidates;
  });
  maxDetections = Math.max(4, maxDetections);

  // Draw grid lines
  ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#9ca3af";
  ctx.font = "10px sans-serif";

  for (let i = 0; i <= 4; i++) {
    const yVal = Math.round((maxDetections / 4) * i);
    const y = h - padding - (i / 4) * graphH;
    ctx.beginPath();
    ctx.moveTo(padding, y);
    ctx.lineTo(w - padding, y);
    ctx.stroke();
    ctx.fillText(yVal.toString(), 15, y + 3);
  }

  // Plot Potholes line (Orange) and Cracks line (Cyan)
  const drawLine = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();

    frameRecords.forEach((r, idx) => {
      const x = padding + (idx / Math.max(1, frameRecords.length - 1)) * graphW;
      const count = key === "potholes" ? r.pothole_candidates : r.crack_candidates;
      const y = h - padding - (count / maxDetections) * graphH;

      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Draw dots
    ctx.fillStyle = color;
    frameRecords.forEach((r, idx) => {
      const x = padding + (idx / Math.max(1, frameRecords.length - 1)) * graphW;
      const count = key === "potholes" ? r.pothole_candidates : r.crack_candidates;
      const y = h - padding - (count / maxDetections) * graphH;
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, Math.PI * 2);
      ctx.fill();
    });
  };

  drawLine("potholes", "#f97316");
  drawLine("cracks", "#06b6d4");

  // X-axis label
  ctx.fillStyle = "#9ca3af";
  ctx.fillText("Analyzed Frame Progression ->", w / 2 - 60, h - 10);
}

// ==============================================================================
// REAL-TIME LIVE CAMERA INSPECTION MODULE
// ==============================================================================
function initLiveCameraControls() {
  const btnStart = document.getElementById("btn-start-live");
  const btnSimulate = document.getElementById("btn-simulate-live");
  const btnStop = document.getElementById("btn-stop-live");
  const btnSnapshot = document.getElementById("btn-snapshot-live");

  if (btnStart) btnStart.addEventListener("click", startLiveCamera);
  if (btnSimulate) btnSimulate.addEventListener("click", startSimulatedLiveFeed);
  if (btnStop) btnStop.addEventListener("click", stopLiveCamera);
  if (btnSnapshot) btnSnapshot.addEventListener("click", captureLiveSnapshot);
}

async function startSimulatedLiveFeed() {
  const btnStart = document.getElementById("btn-start-live");
  const btnSimulate = document.getElementById("btn-simulate-live");
  const btnStop = document.getElementById("btn-stop-live");
  const btnSnapshot = document.getElementById("btn-snapshot-live");
  const statusPill = document.getElementById("live-status-pill");
  const fpsPill = document.getElementById("live-fps-pill");
  const placeholder = document.getElementById("live-placeholder");
  const displayImg = document.getElementById("live-annotated-display");
  const reportCard = document.getElementById("live-report-card");

  try {
    btnSimulate.disabled = true;
    btnSimulate.textContent = "Connecting...";

    const sessRes = await fetch("/api/live/start-session", { method: "POST" });
    if (!sessRes.ok) throw new Error("Could not initialize live session.");
    const sessData = await sessRes.json();
    liveSessionId = sessData.session_id;

    const videoSource = document.getElementById("live-video-source");
    videoSource.src = "/api/samples/video";
    videoSource.loop = true;
    videoSource.muted = true;
    await videoSource.play();

    isSimulatedLive = true;
    btnStart.style.display = "none";
    btnSimulate.style.display = "none";
    btnStop.disabled = false;
    btnSnapshot.disabled = false;
    placeholder.style.display = "none";
    displayImg.style.display = "block";
    reportCard.style.display = "none";

    statusPill.textContent = "● Simulated Road Feed Active";
    statusPill.style.background = "rgba(59, 130, 246, 0.15)";
    statusPill.style.color = "#60a5fa";
    statusPill.style.borderColor = "rgba(59, 130, 246, 0.3)";
    fpsPill.style.display = "inline-block";

    showToast("Simulated road inspection video stream active", "success");

    isProcessingLiveFrame = false;
    liveProcessInterval = setInterval(transmitLiveFrame, 150);
  } catch (err) {
    alert("Simulation error: " + err.message);
    btnSimulate.disabled = false;
    btnSimulate.textContent = "🔄 Simulate Live Feed (Demo Clip)";
  }
}

async function startLiveCamera() {
  const btnStart = document.getElementById("btn-start-live");
  const btnStop = document.getElementById("btn-stop-live");
  const btnSnapshot = document.getElementById("btn-snapshot-live");
  const statusPill = document.getElementById("live-status-pill");
  const fpsPill = document.getElementById("live-fps-pill");
  const placeholder = document.getElementById("live-placeholder");
  const displayImg = document.getElementById("live-annotated-display");
  const reportCard = document.getElementById("live-report-card");

  try {
    btnStart.disabled = true;
    btnStart.textContent = "Connecting...";

    // 1. Initialize session on backend
    const sessRes = await fetch("/api/live/start-session", { method: "POST" });
    if (!sessRes.ok) throw new Error("Could not initialize live session on backend.");
    const sessData = await sessRes.json();
    liveSessionId = sessData.session_id;

    // 2. Request user media stream (webcam / road inspection camera)
    const constraints = {
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        facingMode: "environment", // Prefers rear camera on tablets/phones
      },
      audio: false,
    };

    liveStream = await navigator.mediaDevices.getUserMedia(constraints);
    const videoSource = document.getElementById("live-video-source");
    videoSource.srcObject = liveStream;
    await videoSource.play();

    // Update UI states
    btnStart.style.display = "none";
    btnStop.disabled = false;
    btnSnapshot.disabled = false;
    placeholder.style.display = "none";
    displayImg.style.display = "block";
    reportCard.style.display = "none";

    statusPill.textContent = "● Live Camera Active";
    statusPill.style.background = "rgba(16, 185, 129, 0.15)";
    statusPill.style.color = "#34d399";
    statusPill.style.borderColor = "rgba(16, 185, 129, 0.3)";
    fpsPill.style.display = "inline-block";

    // Start frame transmission loop (150ms interval ~6.6 FPS)
    isProcessingLiveFrame = false;
    liveProcessInterval = setInterval(transmitLiveFrame, 140);

  } catch (err) {
    alert("Camera Access Error: " + err.message + "\nPlease verify camera permissions in your browser.");
    btnStart.disabled = false;
    btnStart.textContent = "▶️ Start Live Camera";
  }
}

async function transmitLiveFrame() {
  if (isProcessingLiveFrame || !liveStream || !liveSessionId) return;

  const videoSource = document.getElementById("live-video-source");
  const canvas = document.getElementById("live-capture-canvas");
  if (!videoSource || videoSource.videoWidth === 0) return;

  isProcessingLiveFrame = true;

  try {
    canvas.width = videoSource.videoWidth;
    canvas.height = videoSource.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(videoSource, 0, 0, canvas.width, canvas.height);

    // Convert to JPEG Blob
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.75));
    if (!blob) return;

    const targetWidth = document.getElementById("select-target-width").value;
    const sensitivity = document.getElementById("select-sensitivity").value;
    const enableScale = document.getElementById("chk-enable-scale").checked;
    const scaleVal = enableScale ? document.getElementById("input-scale-val").value : null;

    const formData = new FormData();
    formData.append("session_id", liveSessionId);
    formData.append("file", blob, "live_frame.jpg");
    formData.append("target_width", targetWidth);
    formData.append("sensitivity", sensitivity);
    if (scaleVal) formData.append("cm_per_pixel", scaleVal);

    const res = await fetch("/api/live/process-frame", {
      method: "POST",
      body: formData,
    });

    if (res.ok) {
      const data = await res.json();
      updateLiveUi(data);
    }
  } catch (err) {
    console.warn("Live frame transmission glitch:", err);
  } finally {
    isProcessingLiveFrame = false;
  }
}

function updateLiveUi(data) {
  // Update live video canvas display
  const displayImg = document.getElementById("live-annotated-display");
  if (displayImg && data.annotated_frame) {
    displayImg.src = data.annotated_frame;
  }

  // Update telemetry metrics
  document.getElementById("live-metric-frames").textContent = data.frame_idx;
  document.getElementById("live-metric-potholes").textContent = data.live_metrics.potholes;
  document.getElementById("live-metric-cracks").textContent = data.live_metrics.cracks;
  document.getElementById("live-metric-rsdi").textContent = data.live_metrics.frame_rsdi.toFixed(1);
  document.getElementById("live-metric-status").textContent = data.live_metrics.rsdi_status.split(" ")[0];

  const fpsPill = document.getElementById("live-fps-pill");
  if (fpsPill) fpsPill.textContent = `FPS: ${data.fps}`;

  // Update active candidates table
  const tbody = document.getElementById("live-active-cands-tbody");
  if (tbody) {
    if (!data.active_candidates || data.active_candidates.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">No candidate damage in current camera view.</td></tr>`;
    } else {
      tbody.innerHTML = "";
      data.active_candidates.forEach((c) => {
        const tr = document.createElement("tr");
        const typeClass = c.type === "Pothole" ? "pothole" : "crack";
        tr.innerHTML = `
          <td><strong>${c.track_id}</strong></td>
          <td><span class="badge-type ${typeClass}">${c.type}</span></td>
          <td>${c.severity_score.toFixed(1)}</td>
          <td><span class="badge-sev ${c.severity_level}">${c.severity_level}</span></td>
          <td>${c.confidence}</td>
        `;
        tbody.appendChild(tr);
      });
    }
  }
}

async function stopLiveCamera() {
  const btnStart = document.getElementById("btn-start-live");
  const btnStop = document.getElementById("btn-stop-live");
  const btnSnapshot = document.getElementById("btn-snapshot-live");
  const statusPill = document.getElementById("live-status-pill");
  const fpsPill = document.getElementById("live-fps-pill");
  const placeholder = document.getElementById("live-placeholder");
  const displayImg = document.getElementById("live-annotated-display");

  // 1. Stop video track and interval
  if (liveProcessInterval) {
    clearInterval(liveProcessInterval);
    liveProcessInterval = null;
  }

  if (liveStream) {
    liveStream.getTracks().forEach((t) => t.stop());
    liveStream = null;
  }

  if (isSimulatedLive) {
    const videoSource = document.getElementById("live-video-source");
    if (videoSource) {
      videoSource.pause();
      videoSource.src = "";
    }
    isSimulatedLive = false;
  }

  btnStop.disabled = true;
  btnSnapshot.disabled = true;

  // 2. Finalize session on backend and retrieve complete inspection reports
  if (liveSessionId) {
    try {
      btnStop.textContent = "Finalizing Reports...";
      const formData = new FormData();
      formData.append("session_id", liveSessionId);

      const res = await fetch("/api/live/end-session", {
        method: "POST",
        body: formData,
      });

      if (res.ok) {
        const sessionReport = await res.json();
        lastCompletedLiveSession = sessionReport;
        renderLiveSessionReport(sessionReport);
        showToast("Live inspection session finished. Reports ready!", "success");
      }
    } catch (err) {
      alert("Error finalizing session: " + err.message);
    }
  }

  // Restore button states
  btnStart.style.display = "inline-flex";
  btnStart.disabled = false;
  btnStart.textContent = "▶️ Start Live Camera";

  const btnSimulate = document.getElementById("btn-simulate-live");
  if (btnSimulate) {
    btnSimulate.style.display = "inline-flex";
    btnSimulate.disabled = false;
    btnSimulate.textContent = "🔄 Simulate Live Feed (Demo Clip)";
  }
  btnStop.textContent = "⏹️ Stop & Generate Report";

  statusPill.textContent = "● Camera Inactive";
  statusPill.style.background = "rgba(239, 68, 68, 0.15)";
  statusPill.style.color = "#f87171";
  statusPill.style.borderColor = "rgba(239, 68, 68, 0.3)";
  fpsPill.style.display = "none";
}

function renderLiveSessionReport(sessionReport) {
  const reportCard = document.getElementById("live-report-card");
  reportCard.style.display = "block";

  const titleElem = document.getElementById("live-session-summary-title");
  const descElem = document.getElementById("live-session-summary-desc");

  titleElem.textContent = `Live Session Completed: ${sessionReport.frames_inspected} frames inspected in ${sessionReport.duration_sec}s`;
  descElem.textContent = `Found ${sessionReport.unique_tracked_defects} unique tracked defects (${sessionReport.unique_potholes} potholes, ${sessionReport.unique_cracks} cracks). Final RSDI: ${sessionReport.road_surface_damage_index.toFixed(1)} (${sessionReport.rsdi_status}).`;

  // Setup report download buttons for this session
  const sid = sessionReport.session_id;
  document.getElementById("btn-live-download-txt").onclick = () => {
    downloadLiveReport(sid, "txt");
  };
  document.getElementById("btn-live-download-csv").onclick = () => {
    downloadLiveReport(sid, "csv");
  };
  document.getElementById("btn-live-download-json").onclick = () => {
    downloadLiveReport(sid, "json");
  };
}

function captureLiveSnapshot() {
  const displayImg = document.getElementById("live-annotated-display");
  if (!displayImg || !displayImg.src) return;

  const a = document.createElement("a");
  a.href = displayImg.src;
  a.download = `road_inspection_snapshot_${Date.now()}.jpg`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// ==============================================================================
// TECHNICAL REPORT DOWNLOADS
// ==============================================================================
function setupDownloadButtons(resultsData, isVideo) {
  const prefix = isVideo ? "v" : "p";
  const btnTxt = document.getElementById(`${prefix}-btn-download-txt`);
  const btnCsv = document.getElementById(`${prefix}-btn-download-csv`);
  const btnJson = document.getElementById(`${prefix}-btn-download-json`);

  if (btnTxt) {
    btnTxt.onclick = () => downloadReport(resultsData, "txt", isVideo);
  }
  if (btnCsv) {
    btnCsv.onclick = () => downloadReport(resultsData, "csv", isVideo);
  }
  if (btnJson) {
    btnJson.onclick = () => downloadReport(resultsData, "json", isVideo);
  }
}

async function downloadReport(data, format, isVideo) {
  try {
    const res = await fetch("/api/download-report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        results_data: data,
        report_format: format,
        is_video: isVideo,
      }),
    });

    if (!res.ok) {
      let message = "Report generation failed";
      try {
        const errData = await res.json();
        message = errData.detail || message;
      } catch (_) {}
      throw new Error(message);
    }

    downloadResponseBlob(res, `road_damage_inspection_report.${format}`);
    showToast(`Downloaded technical ${format.toUpperCase()} report`, "success");
  } catch (err) {
    alert("Report Download Error: " + err.message);
  }
}

async function downloadLiveReport(sessionId, format) {
  try {
    const res = await fetch(`/api/live/download-report/${encodeURIComponent(sessionId)}/${encodeURIComponent(format)}`);
    if (!res.ok) {
      let message = "Live report generation failed";
      try {
        const errData = await res.json();
        message = errData.detail || message;
      } catch (_) {}
      throw new Error(message);
    }

    downloadResponseBlob(res, `live_inspection_report_${sessionId.slice(0, 8)}.${format}`);
    showToast(`Downloaded live ${format.toUpperCase()} report`, "success");
  } catch (err) {
    alert("Report Download Error: " + err.message);
  }
}

async function downloadResponseBlob(response, filename) {
  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    a.remove();
    window.URL.revokeObjectURL(url);
  }, 1000);
}
