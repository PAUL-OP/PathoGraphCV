import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

const CLASSES = ["Epithelial", "Lymphocyte", "Macrophage", "Neutrophil"];
const BACH_CLASSES = ["Normal", "Benign", "InSitu", "Invasive"];
const CLASS_COLORS = {
  Epithelial: "#ef4444",
  Lymphocyte: "#14b8a6",
  Macrophage: "#f59e0b",
  Neutrophil: "#3b82f6",
};
const CLASS_FILLS = {
  Epithelial: "rgba(239, 68, 68, 0.22)",
  Lymphocyte: "rgba(20, 184, 166, 0.24)",
  Macrophage: "rgba(245, 158, 11, 0.26)",
  Neutrophil: "rgba(59, 130, 246, 0.26)",
};
const BACH_COLORS = {
  Normal: "#10b981",
  Benign: "#38bdf8",
  InSitu: "#f59e0b",
  Invasive: "#ef4444",
};

function Toggle({ label, checked, onChange }) {
  return (
    <div className="switch-row" onClick={() => onChange(!checked)}>
      <span>{label}</span>
      <div className={`switch ${checked ? "on" : ""}`} />
    </div>
  );
}

function AccordionCard({ title, meta, defaultOpen = true, className = "", children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={`card ${className}`}>
      <button type="button" className="card-header" onClick={() => setOpen((o) => !o)}>
        <span>{title}</span>
        <span className="card-header-meta">
          {meta}
          <span>{open ? "▾" : "▸"}</span>
        </span>
      </button>
      {open && <div className="card-body">{children}</div>}
    </div>
  );
}

export default function App() {
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState("");
  const [umPerPx, setUmPerPx] = useState("");
  const [stainMatchUpload, setStainMatchUpload] = useState(false);
  const [history, setHistory] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Overlay & filter state
  const [showPolygons, setShowPolygons] = useState(true);
  const [showCentroids, setShowCentroids] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showEdges, setShowEdges] = useState(false);
  const [flagUncertain, setFlagUncertain] = useState(true);
  const [hideBelowConf, setHideBelowConf] = useState(false);
  const [minConf, setMinConf] = useState(0.5);
  const [visibleClasses, setVisibleClasses] = useState({
    Epithelial: true,
    Lymphocyte: true,
    Macrophage: true,
    Neutrophil: true,
  });

  // Selected / hovered nucleus + Grad-CAM
  const [selectedNucleus, setSelectedNucleus] = useState(null);
  const [hoveredInfo, setHoveredInfo] = useState(null);
  const [gradcamData, setGradcamData] = useState(null);

  // Canvas pan/zoom state
  const viewerRef = useRef(null);
  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const heatmapRef = useRef(null);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [heatmapLoaded, setHeatmapLoaded] = useState(false);
  const [view, setView] = useState({ scale: 1, ox: 0, oy: 0 });
  const dragRef = useRef({ active: false, moved: false, sx: 0, sy: 0, ox: 0, oy: 0 });
  const fileInputRef = useRef(null);

  const fitToView = useCallback((w, h) => {
    const el = viewerRef.current || canvasRef.current;
    if (!el || !w || !h) return;
    const cw = el.clientWidth;
    const ch = el.clientHeight;
    if (!cw || !ch) return;
    const s = Math.min(cw / w, ch / h) * 0.92;
    setView({
      scale: s,
      ox: (cw - w * s) / 2,
      oy: (ch - h * s) / 2,
    });
  }, []);

  const refreshHistory = async () => {
    try {
      const r = await fetch("/api/analyses");
      if (r.ok) setHistory((await r.json()).analyses || []);
    } catch {}
  };

  useEffect(() => {
    fetch("/api/samples")
      .then((r) => r.json())
      .then((d) => {
        const list = d.samples || [];
        setSamples(list);
        if (list.length > 0) setSelectedSample(list[0].sample_id);
      })
      .catch(() => {});
    refreshHistory();
  }, []);

  useEffect(() => {
    const onResize = () => {
      if (imgRef.current && imgLoaded) fitToView(imgRef.current.width, imgRef.current.height);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [imgLoaded, fitToView]);

  const inspectNucleus = async (nuc, jobIdOverride = null) => {
    const jid = jobIdOverride || analysis?.job_id;
    setSelectedNucleus(nuc);
    setGradcamData(null);
    if (!jid) return;
    const r = await fetch(`/api/analyses/${jid}/nucleus/${nuc.id}/gradcam`);
    if (r.ok) setGradcamData(await r.json());
  };

  const loadImageForAnalysis = (res) => {
    setAnalysis(res);
    setHoveredInfo(null);
    setImgLoaded(false);
    setHeatmapLoaded(false);
    heatmapRef.current = null;

    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      setImgLoaded(true);
      requestAnimationFrame(() => fitToView(img.width, img.height));
    };
    img.src = res.image_url;

    if (res.tissue_analysis?.heatmap_url) {
      const hm = new Image();
      hm.onload = () => {
        heatmapRef.current = hm;
        setHeatmapLoaded(true);
      };
      hm.src = res.tissue_analysis.heatmap_url;
    }

    if (res.nuclei && res.nuclei.length > 0) {
      inspectNucleus(res.nuclei[0], res.job_id);
    } else {
      setSelectedNucleus(null);
      setGradcamData(null);
    }
  };

  const runAnalysis = async (formData) => {
    setLoading(true);
    setError("");
    try {
      if (umPerPx.trim()) formData.append("um_per_px", umPerPx.trim());
      const r = await fetch("/api/analyze", { method: "POST", body: formData });
      if (!r.ok) throw new Error((await r.text()) || "Analysis failed");
      const res = await r.json();
      loadImageForAnalysis(res);
      refreshHistory();
    } catch (e) {
      setError(e.message || "Error running analysis");
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    if (stainMatchUpload) {
      fd.append("stain_match", "true");
      fd.append("scale_factor", "1.5");
    }
    runAnalysis(fd);
    e.target.value = "";
  };

  const handleRunSample = () => {
    if (!selectedSample) return;
    const fd = new FormData();
    fd.append("sample_id", selectedSample);
    runAnalysis(fd);
  };

  const loadExistingJob = async (jobId) => {
    setLoading(true);
    try {
      const r = await fetch(`/api/analyses/${jobId}`);
      if (r.ok) loadImageForAnalysis(await r.json());
    } finally {
      setLoading(false);
    }
  };

  const filteredNuclei = useMemo(() => {
    if (!analysis) return [];
    return analysis.nuclei.filter((n) => {
      if (!visibleClasses[n.cell_type]) return false;
      if (hideBelowConf && n.confidence < minConf) return false;
      return true;
    });
  }, [analysis, visibleClasses, hideBelowConf, minConf]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img || !imgLoaded || !analysis) return;

    const dpr = window.devicePixelRatio || 1;
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    ctx.save();
    ctx.translate(view.ox, view.oy);
    ctx.scale(view.scale, view.scale);
    ctx.drawImage(img, 0, 0);

    if (showHeatmap && heatmapLoaded && heatmapRef.current) {
      ctx.drawImage(heatmapRef.current, 0, 0, img.width, img.height);
    }

    if (showEdges && analysis.edges) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.38)";
      ctx.lineWidth = 1.1 / view.scale;
      ctx.beginPath();
      for (const [a, b] of analysis.edges) {
        const na = analysis.nuclei[a];
        const nb = analysis.nuclei[b];
        if (!na || !nb) continue;
        if (!visibleClasses[na.cell_type] || !visibleClasses[nb.cell_type]) continue;
        if (hideBelowConf && (na.confidence < minConf || nb.confidence < minConf)) continue;
        ctx.moveTo(na.cx, na.cy);
        ctx.lineTo(nb.cx, nb.cy);
      }
      ctx.stroke();
    }

    for (const n of filteredNuclei) {
      const col = CLASS_COLORS[n.cell_type];
      const fill = CLASS_FILLS[n.cell_type];
      const isUnc = n.confidence < minConf || n.uncertain;
      const isSel = selectedNucleus && selectedNucleus.id === n.id;
      const isHov = hoveredInfo && hoveredInfo.nuc.id === n.id;

      if (showPolygons && n.polygon && n.polygon.length > 2) {
        ctx.beginPath();
        ctx.moveTo(n.polygon[0][0], n.polygon[0][1]);
        for (let i = 1; i < n.polygon.length; i++) ctx.lineTo(n.polygon[i][0], n.polygon[i][1]);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = isSel ? "#ffffff" : col;
        ctx.lineWidth = (isSel ? 2.6 : 1.3) / view.scale;
        ctx.stroke();
      }

      if (showCentroids) {
        ctx.beginPath();
        ctx.arc(n.cx, n.cy, 2.3 / Math.sqrt(view.scale), 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
      }

      if (flagUncertain && isUnc) {
        ctx.beginPath();
        ctx.arc(n.cx, n.cy, 5.5 / Math.sqrt(view.scale), 0, Math.PI * 2);
        ctx.strokeStyle = "#e879f9";
        ctx.lineWidth = 1.4 / view.scale;
        ctx.stroke();
      }

      if (isSel || isHov) {
        ctx.beginPath();
        ctx.arc(n.cx, n.cy, 9 / Math.sqrt(view.scale), 0, Math.PI * 2);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.0 / view.scale;
        ctx.stroke();
      }
    }

    ctx.restore();
  }, [analysis, imgLoaded, heatmapLoaded, showHeatmap, view, filteredNuclei, showPolygons, showCentroids, showEdges, flagUncertain, minConf, hideBelowConf, selectedNucleus, hoveredInfo, visibleClasses]);

  const zoomAt = (factor, mx, my) => {
    setView((v) => {
      const nextScale = Math.min(Math.max(v.scale * factor, 0.25), 16);
      const ratio = nextScale / v.scale;
      return {
        scale: nextScale,
        ox: mx - (mx - v.ox) * ratio,
        oy: my - (my - v.oy) * ratio,
      };
    });
  };

  const onWheel = (e) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - rect.left, e.clientY - rect.top);
  };

  const onMouseDown = (e) => {
    dragRef.current = { active: true, moved: false, sx: e.clientX, sy: e.clientY, ox: view.ox, oy: view.oy };
  };

  const onMouseMove = (e) => {
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.sx;
      const dy = e.clientY - dragRef.current.sy;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragRef.current.moved = true;
      setView((v) => ({ ...v, ox: dragRef.current.ox + dx, oy: dragRef.current.oy + dy }));
      return;
    }
    if (!analysis || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const ix = (px - view.ox) / view.scale;
    const iy = (py - view.oy) / view.scale;
    let best = null;
    let bestD = 14 / Math.max(view.scale, 0.5);
    for (const n of filteredNuclei) {
      const d = Math.hypot(n.cx - ix, n.cy - iy);
      if (d < bestD) { bestD = d; best = n; }
    }
    setHoveredInfo(best ? { nuc: best, x: px + 12, y: py - 10 } : null);
  };

  const onMouseUp = (e) => {
    const wasClick = dragRef.current.active && !dragRef.current.moved;
    dragRef.current.active = false;
    if (!wasClick || !analysis || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const ix = (e.clientX - rect.left - view.ox) / view.scale;
    const iy = (e.clientY - rect.top - view.oy) / view.scale;
    let best = null;
    let bestD = 18 / Math.max(view.scale, 0.5);
    for (const n of filteredNuclei) {
      const d = Math.hypot(n.cx - ix, n.cy - iy);
      if (d < bestD) { bestD = d; best = n; }
    }
    if (best) inspectNucleus(best);
  };

  const sp = analysis?.spatial_metrics;
  const ta = analysis?.tissue_analysis;
  const totalCells = analysis?.summary?.total_cells || 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-logo">PG</div>
          <h1>PathoGraph-CV</h1>
          <span className="pill pill-warn">Research Prototype</span>
        </div>

        <div className="controls">
          <input ref={fileInputRef} type="file" accept=".png,.jpg,.jpeg,.tif,.tiff" hidden onChange={handleUpload} />
          <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: "0.84rem", color: "var(--muted)", cursor: "pointer" }}
                 title="Enable for pale H&E / ~20x uploads (BACH-like images)">
            <input type="checkbox" checked={stainMatchUpload} onChange={(e) => setStainMatchUpload(e.target.checked)} />
            Stain+Scale Match
          </label>
          <button className="btn btn-primary" disabled={loading} onClick={() => fileInputRef.current?.click()}>
            {loading ? "Analyzing..." : "+ Upload Image"}
          </button>
          {samples.length > 0 && (
            <>
              <select className="input" value={selectedSample} onChange={(e) => setSelectedSample(e.target.value)}>
                {samples.map((s) => (
                  <option key={s.sample_id} value={s.sample_id}>
                    {s.label || s.sample_id}
                  </option>
                ))}
              </select>
              <button className="btn" disabled={loading} onClick={handleRunSample}>
                Run Sample
              </button>
            </>
          )}
          <input
            className="input"
            style={{ width: 100 }}
            placeholder="um/px opt."
            value={umPerPx}
            onChange={(e) => setUmPerPx(e.target.value)}
            title="Optional microns-per-pixel for physical density (mm2)"
          />
        </div>
      </header>

      {error && (
        <div style={{ background: "#7f1d1d", color: "#fecaca", padding: "8px 22px", fontSize: "0.9rem" }}>
          {error}
        </div>
      )}

      <div className="page-content">
        {/* TOP PANEL */}
        <section className="panel-grid-top">
          <AccordionCard title="Viewer Layers" defaultOpen={true}>
            <Toggle label="Tumour Heatmap (BACH)" checked={showHeatmap} onChange={setShowHeatmap} />
            <Toggle label="Nucleus Polygons" checked={showPolygons} onChange={setShowPolygons} />
            <Toggle label="Cell Centroids" checked={showCentroids} onChange={setShowCentroids} />
            <Toggle label="Spatial Graph (k=8)" checked={showEdges} onChange={setShowEdges} />
            <Toggle label="Uncertain Rings (Magenta)" checked={flagUncertain} onChange={setFlagUncertain} />
          </AccordionCard>

          <AccordionCard
            title="Confidence Filter"
            meta={<span style={{ color: "var(--accent)" }}>{Math.round(minConf * 100)}%</span>}
            defaultOpen={true}
          >
            <input
              className="slider"
              type="range"
              min="0.25"
              max="0.95"
              step="0.05"
              value={minConf}
              onChange={(e) => setMinConf(parseFloat(e.target.value))}
            />
            <Toggle label="Hide Below Threshold" checked={hideBelowConf} onChange={setHideBelowConf} />
          </AccordionCard>

          <AccordionCard title="Cell Composition" meta={<span>{filteredNuclei.length} / {totalCells}</span>} defaultOpen={true}>
            {sp && totalCells > 0 && (
              <div className="stacked-bar">
                {CLASSES.map((c) => (
                  <div
                    key={c}
                    style={{ width: `${(sp.counts[c] / totalCells) * 100}%`, background: CLASS_COLORS[c] }}
                    title={`${c}: ${sp.counts[c]} (${(sp.fractions[c] * 100).toFixed(1)}%)`}
                  />
                ))}
              </div>
            )}
            {CLASSES.map((c) => {
              const cnt = sp ? sp.counts[c] : 0;
              const pct = sp && totalCells > 0 ? `${(sp.fractions[c] * 100).toFixed(0)}%` : "0%";
              return (
                <div
                  key={c}
                  className={`class-item ${visibleClasses[c] ? "" : "muted"}`}
                  onClick={() => setVisibleClasses((p) => ({ ...p, [c]: !p[c] }))}
                  title="Click to toggle class visibility"
                >
                  <span>
                    <span className="swatch" style={{ background: CLASS_COLORS[c] }} />
                    {c}
                  </span>
                  <span style={{ color: "var(--muted)", fontVariantNumeric: "tabular-nums" }}>
                    <b style={{ color: "var(--text)" }}>{cnt}</b> ({pct})
                  </span>
                </div>
              );
            })}
          </AccordionCard>

          <AccordionCard title="Recent Analyses" meta={<span>{history.length}</span>} defaultOpen={false}>
            <div className="history-list">
              {history.length === 0 && <div style={{ fontSize: "0.86rem", color: "var(--muted)" }}>No runs yet.</div>}
              {history.map((h) => (
                <div
                  key={h.job_id}
                  className={`history-item ${analysis?.job_id === h.job_id ? "active" : ""}`}
                  onClick={() => loadExistingJob(h.job_id)}
                >
                  <div style={{ fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{h.filename}</div>
                  <div style={{ color: "var(--muted)", fontSize: "0.78rem", marginTop: 2 }}>
                    {h.total_cells} cells · {h.uncertain_cells} uncertain
                  </div>
                </div>
              ))}
            </div>
          </AccordionCard>
        </section>

        {/* FULL-WIDTH TISSUE IMAGE VIEWER */}
        <main className="viewer-wrap" ref={viewerRef}>
          <canvas
            ref={canvasRef}
            className="viewer-canvas"
            onWheel={onWheel}
            onMouseDown={onMouseDown}
            onMouseMove={onMouseMove}
            onMouseUp={onMouseUp}
            onMouseLeave={() => {
              dragRef.current.active = false;
              setHoveredInfo(null);
            }}
          />

          {!analysis && (
            <div className="empty-stage">
              <div className="empty-box">
                <div style={{ fontSize: "1.15rem", fontWeight: 700, marginBottom: 8 }}>PathoGraph-CV Spatial Viewer</div>
                <p style={{ fontSize: "0.94rem", color: "var(--muted)", margin: 0, lineHeight: 1.5 }}>
                  Click <b>Run Sample</b> (try a <b>BACH</b> or <b>MoNuSAC</b> image) or <b>+ Upload Image</b> to run nuclear segmentation, calibrated 3-seed cell classification, PanNuke neoplastic scoring, BACH cancer tissue staging, and spatial TME analytics.
                </p>
              </div>
            </div>
          )}

          {analysis && (
            <>
              <div className="viewer-hud-top">
                <b>{analysis.filename}</b>
                <span style={{ color: "var(--muted)" }}>{analysis.width}×{analysis.height} px</span>
                <span style={{ color: "var(--muted)" }}>· {analysis.elapsed_ms} ms</span>
              </div>

              <div className="viewer-hud-bottom">
                <button
                  className="zoom-btn"
                  onClick={() => {
                    const el = viewerRef.current;
                    if (el) zoomAt(1 / 1.25, el.clientWidth / 2, el.clientHeight / 2);
                  }}
                >
                  −
                </button>
                <span style={{ fontSize: "0.86rem", minWidth: 50, textAlign: "center", fontVariantNumeric: "tabular-nums" }}>
                  {Math.round(view.scale * 100)}%
                </span>
                <button
                  className="zoom-btn"
                  onClick={() => {
                    const el = viewerRef.current;
                    if (el) zoomAt(1.25, el.clientWidth / 2, el.clientHeight / 2);
                  }}
                >
                  +
                </button>
                <button className="zoom-btn" onClick={() => fitToView(analysis.width, analysis.height)}>
                  Fit
                </button>
              </div>
            </>
          )}

          {hoveredInfo && (
            <div className="hover-tip" style={{ left: hoveredInfo.x, top: hoveredInfo.y }}>
              <span className="swatch" style={{ background: CLASS_COLORS[hoveredInfo.nuc.cell_type], width: 9, height: 9 }} />
              <b>{hoveredInfo.nuc.cell_type}</b> · {(hoveredInfo.nuc.confidence * 100).toFixed(0)}%
              {hoveredInfo.nuc.neoplastic_prob !== null && (
                <span> · Neo {(hoveredInfo.nuc.neoplastic_prob * 100).toFixed(0)}%</span>
              )}
              {hoveredInfo.nuc.uncertain ? " (Uncertain)" : ""}
            </div>
          )}
        </main>

        {/* BOTTOM PANEL */}
        <section className="panel-grid-bottom">
          {/* TISSUE CANCER STAGING CARD */}
          <AccordionCard
            title="Tissue Cancer Staging (BACH)"
            meta={ta?.status === "ready" && (
              <span className={`pill ${ta.tumour_probability >= 0.5 ? "pill-warn" : "pill-info"}`}>
                {ta.tumour_probability >= 0.5 ? "Cancer Suspected" : "Non-Cancerous"}
              </span>
            )}
            defaultOpen={true}
          >
            {!ta || ta.status !== "ready" ? (
              <div style={{ fontSize: "0.9rem", color: "var(--muted)" }}>
                {ta?.message || "Run an image to compute tissue-level cancer staging and tumour heatmap."}
              </div>
            ) : (
              <>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 10 }}>
                  <span style={{ fontSize: "1.18rem", fontWeight: 700, color: BACH_COLORS[ta.predicted_tissue_class] }}>
                    {ta.predicted_tissue_class}
                  </span>
                  <span style={{ fontSize: "1rem", fontWeight: 700 }}>
                    P(Cancer): {(ta.tumour_probability * 100).toFixed(1)}%
                  </span>
                </div>
                {BACH_CLASSES.map((c) => (
                  <div key={c} className="bar-row">
                    <span>{c}</span>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${ta.probs[c] * 100}%`, background: BACH_COLORS[c] }} />
                    </div>
                    <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
                      {(ta.probs[c] * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
                <div style={{ fontSize: "0.84rem", color: "var(--muted)", marginTop: 8 }}>
                  {ta.message}
                </div>
              </>
            )}
          </AccordionCard>

          <AccordionCard
            title={`Cell Inspector ${selectedNucleus ? `#${selectedNucleus.id}` : ""}`}
            meta={selectedNucleus && (
              <span className={`pill ${selectedNucleus.uncertain ? "pill-warn" : "pill-info"}`}>
                {selectedNucleus.uncertain ? "Uncertain" : "Confident"}
              </span>
            )}
            defaultOpen={true}
          >
            {!selectedNucleus ? (
              <div style={{ fontSize: "0.9rem", color: "var(--muted)" }}>
                Click any detected nucleus in the image above to inspect its Grad-CAM map, calibrated probabilities, PanNuke neoplastic score, and OOD score.
              </div>
            ) : (
              <>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 8 }}>
                  <span style={{ fontSize: "1.12rem", fontWeight: 700, color: CLASS_COLORS[selectedNucleus.cell_type] }}>
                    {selectedNucleus.cell_type} ({(selectedNucleus.confidence * 100).toFixed(1)}%)
                  </span>
                  {selectedNucleus.neoplastic_prob !== null && (
                    <span className={`pill ${selectedNucleus.neoplastic_prob >= 0.5 ? "pill-warn" : "pill-info"}`}>
                      PanNuke: {selectedNucleus.pannuke_type} ({(selectedNucleus.neoplastic_prob * 100).toFixed(0)}% Neo)
                    </span>
                  )}
                </div>
                {CLASSES.map((c) => (
                  <div key={c} className="bar-row">
                    <span>{c}</span>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${selectedNucleus.probs[c] * 100}%`, background: CLASS_COLORS[c] }} />
                    </div>
                    <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>
                      {(selectedNucleus.probs[c] * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
                <div style={{ fontSize: "0.88rem", color: "var(--muted)", marginTop: 10 }}>
                  Entropy <b>{selectedNucleus.entropy}</b> · Disagreement <b>{selectedNucleus.disagreement}</b> ·
                  Mahalanobis <b>{selectedNucleus.mahalanobis}</b>
                </div>
                {gradcamData && (
                  <>
                    <div className="gradcam-pair">
                      <div className="gradcam-card">
                        <img src={`data:image/png;base64,${gradcamData.crop_b64}`} alt="Crop" />
                        <span>128×128 Crop</span>
                      </div>
                      <div className="gradcam-card">
                        <img src={`data:image/png;base64,${gradcamData.gradcam_b64}`} alt="Grad-CAM" />
                        <span>Grad-CAM (Layer 4)</span>
                      </div>
                    </div>
                    <div style={{ fontSize: "0.84rem", color: "var(--muted)", marginTop: 8 }}>
                      {gradcamData.note}
                    </div>
                  </>
                )}
              </>
            )}
          </AccordionCard>

          {sp && (
            <>
              <AccordionCard title="Spatial TME Statistics" defaultOpen={true}>
                <div className="metric-grid">
                  <div className="metric-box">
                    <div className="metric-val">{analysis.summary.total_cells}</div>
                    <div className="metric-lbl">
                      Nuclei ({analysis.summary.uncertain_cells} unc.
                      {analysis.summary.neoplastic_cells !== null ? ` · ${analysis.summary.neoplastic_cells} neo.` : ""})
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-val">
                      {sp.density_per_mm2 !== null ? `${sp.density_per_mm2.toFixed(0)} /mm²` : `${sp.density_per_mp.toFixed(0)} /MP`}
                    </div>
                    <div className="metric-lbl">Cell Density</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-val">{analysis.summary.lym_to_epi_ratio}</div>
                    <div className="metric-lbl">Lymphocyte : Epithelial</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-val">
                      {sp.nn_distances.epi_to_lym_median_px !== null ? `${sp.nn_distances.epi_to_lym_median_px.toFixed(1)} px` : "N/A"}
                    </div>
                    <div className="metric-lbl">Epi → Lym Median Dist</div>
                  </div>
                </div>
              </AccordionCard>

              <AccordionCard title="Export Results" defaultOpen={true}>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <a className="btn" href={`/api/analyses/${analysis.job_id}/geojson`}>GeoJSON (QuPath)</a>
                  <a className="btn" href={`/api/analyses/${analysis.job_id}/report`}>HTML Report</a>
                  <a className="btn" href={`/api/analyses/${analysis.job_id}`} target="_blank" rel="noreferrer">Raw JSON</a>
                </div>
                <div style={{ fontSize: "0.86rem", color: "var(--muted)", marginTop: 10 }}>
                  GeoJSON polygons can be dragged directly into QuPath to inspect cell classes, calibrated probabilities, and PanNuke neoplastic scores.
                </div>
              </AccordionCard>

              <AccordionCard title="Neighborhood Composition (k=8 within 120 px)" className="card-wide" defaultOpen={true}>
                <div style={{ fontSize: "0.9rem", color: "var(--muted)", marginBottom: 12 }}>
                  Row = center cell type · Column = average % of spatial neighbors belonging to each class
                </div>
                <div className="heat-grid">
                  <div className="heat-hdr" style={{ textAlign: "left" }}>Center \ Neighbor</div>
                  {CLASSES.map((c) => <div key={c} className="heat-hdr">{c}</div>)}
                  {CLASSES.map((c, i) => (
                    <React.Fragment key={c}>
                      <div className="heat-row-lbl">
                        <span className="swatch" style={{ background: CLASS_COLORS[c] }} />
                        {c}
                      </div>
                      {sp.neighborhood_matrix[i].map((v, j) => (
                        <div
                          key={j}
                          className="heat-cell"
                          style={{ background: `rgba(56, 189, 248, ${(0.08 + v * 0.70).toFixed(2)})` }}
                        >
                          {(v * 100).toFixed(0)}%
                        </div>
                      ))}
                    </React.Fragment>
                  ))}
                </div>
              </AccordionCard>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
