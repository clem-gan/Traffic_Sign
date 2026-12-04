(() => {
  "use strict";

  const state = {
    models: [],
    catalog: [],
    samples: [],
    selectedModelId: null,
    selectedImgsz: 1024,
    imageBase64: null,
    sampleName: null,
    imageFileName: "",
    loadedImage: null,
    lastResponse: null,
    showLabels: true,
    showBoxes: true,
    activeDetectionId: null,
    isDetecting: false,
  };

  const els = {
    deviceText: document.getElementById("deviceText"),
    classCountText: document.getElementById("classCountText"),
    modelSelect: document.getElementById("modelSelect"),
    modelMetricText: document.getElementById("modelMetricText"),
    imgszButtons: Array.from(document.querySelectorAll(".seg-btn[data-imgsz]")),
    confSlider: document.getElementById("confSlider"),
    confValue: document.getElementById("confValue"),
    iouSlider: document.getElementById("iouSlider"),
    iouValue: document.getElementById("iouValue"),
    padCloseupCheck: document.getElementById("padCloseupCheck"),
    detectBtn: document.getElementById("detectBtn"),
    samplesBar: document.getElementById("samplesBar"),
    samplesList: document.getElementById("samplesList"),
    fileInput: document.getElementById("fileInput"),
    chooseFileBtn: document.getElementById("chooseFileBtn"),
    dropzone: document.getElementById("dropzone"),
    canvasStage: document.getElementById("canvasStage"),
    imageMetaText: document.getElementById("imageMetaText"),
    reuploadBtn: document.getElementById("reuploadBtn"),
    toggleLabelsBtn: document.getElementById("toggleLabelsBtn"),
    toggleBoxesBtn: document.getElementById("toggleBoxesBtn"),
    downloadPngBtn: document.getElementById("downloadPngBtn"),
    resultCanvas: document.getElementById("resultCanvas"),
    loadingOverlay: document.getElementById("loadingOverlay"),
    errorBanner: document.getElementById("errorBanner"),
    kpiTotal: document.getElementById("kpiTotal"),
    kpiTiming: document.getElementById("kpiTiming"),
    kpiIndicating: document.getElementById("kpiIndicating"),
    kpiWarning: document.getElementById("kpiWarning"),
    kpiProhibitory: document.getElementById("kpiProhibitory"),
    kpiSmall: document.getElementById("kpiSmall"),
    resultsSubText: document.getElementById("resultsSubText"),
    resultsEmpty: document.getElementById("resultsEmpty"),
    resultsList: document.getElementById("resultsList"),
    openCatalogBtn: document.getElementById("openCatalogBtn"),
    catalogModal: document.getElementById("catalogModal"),
    closeCatalogBtn: document.getElementById("closeCatalogBtn"),
    catalogModalBody: document.getElementById("catalogModalBody"),
  };

  function showError(msg) {
    if (!msg) {
      els.errorBanner.hidden = true;
      els.errorBanner.textContent = "";
      return;
    }
    els.errorBanner.textContent = msg;
    els.errorBanner.hidden = false;
  }

  function setLoading(loading) {
    state.isDetecting = loading;
    els.loadingOverlay.hidden = !loading;
    els.detectBtn.disabled = loading || (!state.imageBase64 && !state.sampleName);
  }

  function setImgsz(size) {
    state.selectedImgsz = Number(size);
    els.imgszButtons.forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.imgsz) === state.selectedImgsz);
    });
  }

  function updateModelMetric() {
    const model = state.models.find((m) => m.model_id === state.selectedModelId);
    els.modelMetricText.textContent = model ? model.metrics : "";
  }

  function clearSampleHighlight() {
    document.querySelectorAll(".sample-chip").forEach((chip) => {
      chip.classList.remove("active");
    });
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("图片加载失败"));
      img.src = src;
    });
  }

  function drawCanvas() {
    const canvas = els.resultCanvas;
    const ctx = canvas.getContext("2d");
    const img = state.loadedImage;
    if (!img || !ctx) return;

    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    const detections = state.lastResponse?.detections || [];
    if (!state.showBoxes || detections.length === 0) return;

    const baseScale = Math.max(1, Math.min(w, h) / 720);
    const lineWidth = Math.max(2, Math.round(2.4 * baseScale));
    const fontSize = Math.max(13, Math.round(14 * baseScale));
    ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif`;
    ctx.textBaseline = "top";

    const drawOrder = [...detections].sort((a, b) => {
      if (a.id === state.activeDetectionId) return 1;
      if (b.id === state.activeDetectionId) return -1;
      return b.id - a.id;
    });

    for (const det of drawOrder) {
      const [x1, y1, x2, y2] = det.bbox;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const isActive = det.id === state.activeDetectionId;
      const color = det.color || "#2563EB";

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = isActive ? lineWidth * 1.8 : lineWidth;
      if (isActive) {
        ctx.fillStyle = `${color}26`;
        ctx.fillRect(x1, y1, bw, bh);
      }
      ctx.strokeRect(x1, y1, bw, bh);

      if (state.showLabels || isActive) {
        const label = `#${det.id} ${det.code} ${det.cn_name} ${(det.confidence * 100).toFixed(0)}%`;
        const textMetrics = ctx.measureText(label);
        const padX = Math.round(6 * baseScale);
        const padY = Math.round(3 * baseScale);
        const tagW = Math.ceil(textMetrics.width + padX * 2);
        const tagH = Math.ceil(fontSize + padY * 2);

        let tagX = x1;
        if (tagX + tagW > w) tagX = Math.max(0, w - tagW);
        let tagY = y1 - tagH - 2;
        if (tagY < 0) {
          tagY = Math.min(h - tagH, y2 + 2);
        }

        ctx.fillStyle = color;
        ctx.fillRect(tagX, tagY, tagW, tagH);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, tagX + padX, tagY + padY);
      }
      ctx.restore();
    }
  }

  function renderResults(data) {
    state.lastResponse = data;
    state.activeDetectionId = null;

    const { summary, timing, detections, image_size: imgSize, model, params } = data;
    const inferMs = timing.inference_ms > 0 ? timing.inference_ms : timing.total_ms;
    const inferFps = inferMs > 0 ? (1000 / inferMs).toFixed(1) : String(timing.fps);
    els.kpiTotal.textContent = String(summary.total);
    els.kpiTiming.textContent = `${inferMs.toFixed(1)} ms (${inferFps} FPS)`;
    els.kpiTiming.title = `预处理 ${timing.preprocess_ms.toFixed(1)} ms · 模型推理 ${timing.inference_ms.toFixed(1)} ms · 后处理 ${timing.postprocess_ms.toFixed(1)} ms · 端到端 ${timing.total_ms.toFixed(1)} ms`;
    els.kpiIndicating.textContent = String(summary.indicating);
    els.kpiWarning.textContent = String(summary.warning);
    els.kpiProhibitory.textContent = String(summary.prohibitory);
    els.kpiSmall.textContent = String(summary.small_count);

    els.imageMetaText.textContent = `${state.imageFileName} · ${imgSize.width}×${imgSize.height} · ${model.model_id} @ ${params.imgsz}`;
    els.downloadPngBtn.disabled = false;

    if (detections.length === 0) {
      els.resultsSubText.textContent = "未检出交通标志";
      els.resultsList.hidden = true;
      els.resultsEmpty.hidden = false;
      els.resultsEmpty.innerHTML = `
        <p><strong>当前阈值下未检出支持的交通标志（TT100K-45）。</strong></p>
        <ul>
          <li>如果图片是单个紧裁切的标志特写，请勾选“特写留白（单个近景标志）”后重检。</li>
          <li>可适当调低置信度 <code>Conf</code>（如 0.15）或切换为 <code>1024</code> 分辨率。</li>
        </ul>
      `;
      drawCanvas();
      return;
    }

    els.resultsSubText.textContent = `共检出 ${detections.length} 个目标（按置信度排序）`;
    els.resultsEmpty.hidden = true;
    els.resultsList.hidden = false;
    els.resultsList.innerHTML = "";

    detections.forEach((det) => {
      const card = document.createElement("div");
      card.className = "det-card";
      card.dataset.detId = String(det.id);

      const confPct = (det.confidence * 100).toFixed(1);
      const smallTag = det.is_small ? `<span class="small-pill">小目标</span>` : "";

      card.innerHTML = `
        <img class="det-thumb" src="${det.crop_base64}" alt="${det.cn_name}" />
        <div class="det-body">
          <div class="det-title-row">
            <span class="det-index" style="background:${det.color}">#${det.id}</span>
            <span class="det-name">${det.cn_name}</span>
            <span class="det-code">${det.code}</span>
            <span class="cat-badge cat-${det.category}">${det.category_cn}</span>
          </div>
          <div class="det-meta-row">
            <span>置信度 <strong>${confPct}%</strong></span>
            <div class="conf-bar-wrap">
              <div class="conf-bar-fill" style="width:${confPct}%;background:${det.color}"></div>
            </div>
            <span>${Math.round(det.width)}×${Math.round(det.height)} px</span>
            ${smallTag}
          </div>
          <p class="det-advice">${det.advice}</p>
        </div>
      `;

      card.addEventListener("mouseenter", () => setActiveDetection(det.id, false));
      card.addEventListener("mouseleave", () => setActiveDetection(null, false));
      card.addEventListener("click", () => setActiveDetection(det.id, true));
      els.resultsList.appendChild(card);
    });

    drawCanvas();
  }

  function setActiveDetection(detId, scrollIntoView) {
    state.activeDetectionId = detId;
    document.querySelectorAll(".det-card").forEach((card) => {
      const match = detId !== null && Number(card.dataset.detId) === detId;
      card.classList.toggle("active", match);
      if (match && scrollIntoView) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
    drawCanvas();
  }

  async function runDetection() {
    if (!state.imageBase64 && !state.sampleName) return;
    showError("");
    setLoading(true);
    try {
      const payload = {
        image_base64: state.imageBase64,
        sample_name: state.sampleName,
        model_id: state.selectedModelId,
        conf: Number(els.confSlider.value),
        iou: Number(els.iouSlider.value),
        imgsz: state.selectedImgsz,
        pad_closeup: els.padCloseupCheck.checked,
      };
      const resp = await fetch("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await resp.json();
      if (!resp.ok) {
        throw new Error(body.detail || `检测失败 (HTTP ${resp.status})`);
      }
      renderResults(body);
    } catch (err) {
      showError(err instanceof Error ? err.message : "检测请求失败，请检查后端服务状态。");
    } finally {
      setLoading(false);
    }
  }

  async function handleLocalFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("请选择有效的图片文件（JPG / PNG / WebP / BMP）。");
      return;
    }
    showError("");
    clearSampleHighlight();
    state.sampleName = null;
    state.imageFileName = file.name || "剪贴板图片.png";

    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = (ev) => resolve(String(ev.target.result));
      reader.onerror = () => reject(new Error("图片读取失败"));
      reader.readAsDataURL(file);
    });
    try {
      state.imageBase64 = dataUrl;
      state.loadedImage = await loadImageElement(dataUrl);
      state.lastResponse = null;
      els.dropzone.hidden = true;
      els.canvasStage.hidden = false;
      els.detectBtn.disabled = false;
      drawCanvas();
      await runDetection();
    } catch (err) {
      showError(err instanceof Error ? err.message : "图片解析失败");
    }
  }

  async function handleSampleSelect(filename, chipEl) {
    showError("");
    clearSampleHighlight();
    chipEl.classList.add("active");
    state.imageBase64 = null;
    state.sampleName = filename;
    state.imageFileName = filename;

    try {
      state.loadedImage = await loadImageElement(`/api/samples/${encodeURIComponent(filename)}`);
      state.lastResponse = null;
      els.dropzone.hidden = true;
      els.canvasStage.hidden = false;
      els.detectBtn.disabled = false;
      drawCanvas();
      await runDetection();
    } catch (err) {
      showError(err instanceof Error ? err.message : "示例图片加载失败");
    }
  }

  function renderCatalogModal(catalog) {
    const groups = [
      { key: "indicating", title: "指示标志（8 类）" },
      { key: "warning", title: "警告标志（6 类）" },
      { key: "prohibitory", title: "禁令标志（31 类）" },
    ];
    els.catalogModalBody.innerHTML = "";
    groups.forEach((group) => {
      const items = catalog.filter((c) => c.category === group.key);
      const section = document.createElement("section");
      section.innerHTML = `
        <h4 class="catalog-group-title">
          <span class="cat-badge cat-${group.key}">${group.title}</span>
        </h4>
        <div class="catalog-grid">
          ${items
            .map(
              (item) => `
            <div class="catalog-item">
              <div class="catalog-item-top">
                <strong>${item.cn_name}</strong>
                <span class="det-code">${item.code}</span>
              </div>
              <div class="catalog-item-advice">${item.advice}</div>
            </div>
          `
            )
            .join("")}
        </div>
      `;
      els.catalogModalBody.appendChild(section);
    });
  }

  function findDetectionAtCanvasPoint(clientX, clientY) {
    const detections = state.lastResponse?.detections || [];
    if (!state.showBoxes || detections.length === 0) return null;

    const rect = els.resultCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = ((clientX - rect.left) * els.resultCanvas.width) / rect.width;
    const y = ((clientY - rect.top) * els.resultCanvas.height) / rect.height;

    let best = null;
    let bestArea = Infinity;
    for (const det of detections) {
      const [x1, y1, x2, y2] = det.bbox;
      if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
        const area = (x2 - x1) * (y2 - y1);
        if (area < bestArea) {
          bestArea = area;
          best = det;
        }
      }
    }
    return best;
  }

  function bindEvents() {
    els.modelSelect.addEventListener("change", () => {
      state.selectedModelId = els.modelSelect.value;
      const model = state.models.find((m) => m.model_id === state.selectedModelId);
      if (model) {
        setImgsz(model.default_imgsz);
      }
      updateModelMetric();
    });

    els.imgszButtons.forEach((btn) => {
      btn.addEventListener("click", () => setImgsz(btn.dataset.imgsz));
    });

    els.confSlider.addEventListener("input", () => {
      els.confValue.textContent = Number(els.confSlider.value).toFixed(2);
    });

    els.iouSlider.addEventListener("input", () => {
      els.iouValue.textContent = Number(els.iouSlider.value).toFixed(2);
    });

    els.detectBtn.addEventListener("click", runDetection);

    els.chooseFileBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      els.fileInput.click();
    });
    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.reuploadBtn.addEventListener("click", () => els.fileInput.click());

    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files?.[0];
      if (file) handleLocalFile(file);
      els.fileInput.value = "";
    });

    els.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropzone.classList.add("dragover");
    });
    els.dropzone.addEventListener("dragleave", () => {
      els.dropzone.classList.remove("dragover");
    });
    els.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleLocalFile(file);
    });

    document.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            handleLocalFile(file);
            break;
          }
        }
      }
    });

    els.toggleLabelsBtn.addEventListener("click", () => {
      state.showLabels = !state.showLabels;
      els.toggleLabelsBtn.classList.toggle("active", state.showLabels);
      els.toggleLabelsBtn.textContent = state.showLabels ? "隐藏标签" : "显示标签";
      drawCanvas();
    });

    els.toggleBoxesBtn.addEventListener("click", () => {
      state.showBoxes = !state.showBoxes;
      els.toggleBoxesBtn.classList.toggle("active", !state.showBoxes);
      els.toggleBoxesBtn.textContent = state.showBoxes ? "查看原图" : "显示标注";
      drawCanvas();
    });

    els.downloadPngBtn.addEventListener("click", () => {
      if (!state.loadedImage) return;
      const link = document.createElement("a");
      const stem = (state.imageFileName || "traffic_sign").replace(/\.[^.]+$/, "");
      link.download = `${stem}_detected.png`;
      link.href = els.resultCanvas.toDataURL("image/png");
      link.click();
    });

    els.resultCanvas.addEventListener("mousemove", (e) => {
      const hit = findDetectionAtCanvasPoint(e.clientX, e.clientY);
      const hitId = hit ? hit.id : null;
      if (hitId !== state.activeDetectionId) {
        setActiveDetection(hitId, false);
      }
    });
    els.resultCanvas.addEventListener("mouseleave", () => {
      if (state.activeDetectionId !== null) setActiveDetection(null, false);
    });
    els.resultCanvas.addEventListener("click", (e) => {
      const hit = findDetectionAtCanvasPoint(e.clientX, e.clientY);
      if (hit) setActiveDetection(hit.id, true);
    });

    els.openCatalogBtn.addEventListener("click", () => {
      els.catalogModal.hidden = false;
    });
    els.closeCatalogBtn.addEventListener("click", () => {
      els.catalogModal.hidden = true;
    });
    els.catalogModal.addEventListener("click", (e) => {
      if (e.target === els.catalogModal) els.catalogModal.hidden = true;
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !els.catalogModal.hidden) {
        els.catalogModal.hidden = true;
      }
    });
  }

  async function init() {
    bindEvents();
    try {
      const [infoResp, samplesResp] = await Promise.all([
        fetch("/api/info"),
        fetch("/api/samples"),
      ]);
      if (!infoResp.ok) throw new Error("获取系统信息失败");
      const info = await infoResp.json();

      state.models = info.models || [];
      state.catalog = info.catalog || [];
      state.selectedModelId = info.default_model_id;

      els.deviceText.textContent = info.device || "Unknown";
      els.classCountText.textContent = String(info.class_count || 45);

      els.modelSelect.innerHTML = state.models
        .map((m) => `<option value="${m.model_id}">${m.name}</option>`)
        .join("");
      els.modelSelect.value = state.selectedModelId;
      const defaultModel = state.models.find((m) => m.model_id === state.selectedModelId);
      if (defaultModel) setImgsz(defaultModel.default_imgsz);
      updateModelMetric();
      renderCatalogModal(state.catalog);

      if (samplesResp.ok) {
        const samples = await samplesResp.json();
        state.samples = samples;
        if (samples.length > 0) {
          els.samplesBar.hidden = false;
          els.samplesList.innerHTML = "";
          samples.forEach((sample, idx) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "sample-chip";
            btn.textContent = `示例街景 ${idx + 1} (${sample.label_count} 个标志)`;
            btn.title = `${sample.filename}: ${sample.codes.join(", ")}`;
            btn.addEventListener("click", () => handleSampleSelect(sample.filename, btn));
            els.samplesList.appendChild(btn);
          });
        }
      }

      const urlParams = new URLSearchParams(window.location.search);
      const sampleParam = urlParams.get("sample");
      if (sampleParam && state.samples.length > 0) {
        const chips = Array.from(els.samplesList.querySelectorAll(".sample-chip"));
        const idx = state.samples.findIndex((s) => s.filename === sampleParam);
        if (idx >= 0 && chips[idx]) {
          await handleSampleSelect(sampleParam, chips[idx]);
        }
      }
    } catch (err) {
      showError(err instanceof Error ? err.message : "系统初始化失败");
      els.deviceText.textContent = "初始化失败";
    }
  }

  init();
})();
