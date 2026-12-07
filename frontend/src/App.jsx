import React, { useEffect, useMemo, useRef, useState } from "react";

const CLASSES = ["Epithelial", "Lymphocyte", "Macrophage", "Neutrophil"];
const CLASS_COLORS = {
  Epithelial: "#ef4444",
  Lymphocyte: "#14b8a6",
  Macrophage: "#f59e0b",
  Neutrophil: "#3b82f6",
};

export default function App() {
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState("");
  const [umPerPx, setUmPerPx] = useState("");
  const [history, setHistory] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Overlay & filter state
  const [showPolygons, setShowPolygons] = useState(true);
  const [showCentroids, setShowCentroids] = useState(true);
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

  // Selected nucleus + Grad-CAM
  const [selectedNucleus, setSelectedNucleus] = useState(null);
  const [gradcamData, setGradcamData] = useState(null);

  // Canvas pan/zoom state
  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [view, setView] = useState({ scale: 1, ox: 0, oy: 0 });
  const dragRef = useRef({ active: false, moved: false, sx: 0, sy: 0, ox: 0, oy: 0 });

  const fileInputRef = useRef(null);

  const refreshHistory = async () => {
    try {
      const r = await fetch("/api/analyses");
      if (r.ok) {
        const d = await r.json();
        setHistory(d.analyses || []);
      }
    } catch {}
  };

  useEffect(() => {
    fetch("/api/health").then((r) => r.json()).then(setHealth).catch(() => {});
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

  const loadImageForAnalysis = (res) => {
    setAnalysis(res);
    setSelectedNucleus(null);
    setGradcamData(null);
    setImgLoaded(false);
    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      setImgLoaded(true);
      fitToView(img.width, img.height);
    };
    img.src = res.image_url;
  };

  const fitToView = (w, h) => {
    const canvas = canvasRef.current;
    if (!canvas || !w || !h) return;
    const cw = canvas.clientWidth || 700;
    const ch = canvas.clientHeight || 550;
    const s = Math.min(cw / w, ch / h) * 0.94;
    setView({
      scale: s,
      ox: (cw - w * s) / 2,
      oy: (ch - h * s) / 2,
    });
  };

  const runAnalysis = async (formData) => {
    setLoading(true);
    setError("");
    try {
      if (umPerPx.trim()) formData.append("um_per_px", umPerPx.trim());
      const r = await fetch("/api/analyze", { method: "POST", body: formData });
      if (!r.ok) {
        const txt = await r.text();
        throw new Error(txt || "Analysis failed");
      }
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

  const inspectNucleus = async (nuc) => {
    setSelectedNucleus(nuc);
    setGradcamData(null);
    if (!analysis) return;
    const r = await fetch(`/api/analyses/${analysis.job_id}/nucleus/${nuc.id}/gradcam`);
    if (r.ok) setGradcamData(await r.json());
  };

  const filteredNuclei = useMemo(() => {
    if (!analysis) return [];
    return analysis.nuclei.filter((n) => {
      if (!visibleClasses[n.cell_type]) return false;
      if (hideBelowConf && n.confidence < minConf) return false;
      return true;
    });
  }, [analysis, visibleClasses, hideBelowConf, minConf]);

  // Draw canvas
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

    // Spatial graph edges
    if (showEdges && analysis.edges) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 1 / view.scale;
      ctx.beginPath();
      for (const [a, b] of analysis.edges) {
        const na = analysis.nuclei[a];
        const nb = analysis.nuclei[b];
        if (!na || !nb) continue;
        if (!visibleClasses[na.cell_type] || !visibleClasses[nb.cell_type]) continue;
        ctx.moveTo(na.cx, na.cy);
        ctx.lineTo(nb.cx, nb.cy);
      }
      ctx.stroke();
    }

    // Nucleus polygons & centroids
    for (const n of filteredNuclei) {
      const col = CLASS_COLORS[n.cell_type];
      const isUnc = n.confidence < minConf || n.uncertain;

      if (showPolygons && n.polygon && n.polygon.length > 2) {
        ctx.beginPath();
        ctx.moveTo(n.polygon[0][0], n.polygon[0][1]);
        for (let i = 1; i < n.polygon.length; i++) {
          ctx.lineTo(n.polygon[i][0], n.polygon[i][1]);
        }
        ctx.closePath();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4 / view.scale;
        ctx.stroke();
      }

      if (showCentroids) {
        ctx.beginPath();
        ctx.arc(n.cx, n.cy, 2.8 / Math.sqrt(view.scale), 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
      }

      if (flagUncertain && isUnc) {
        ctx.beginPath();
        ctx.arc(n.cx, n.cy, 6 / Math.sqrt(view.scale), 0, Math.PI * 2);
        ctx.strokeStyle = "#e879f9";
        ctx.lineWidth = 1.6 / view.scale;
        ctx.stroke();
      }

      if (selectedNucleus && selectedNucleus.id === n.id) {
        ctx.beginPath();
        ctx.arc(n.cx, n.cy, 9 / Math.sqrt(view.scale), 0, Math.PI * 2);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.2 / view.scale;
        ctx.stroke();
      }
    }

    ctx.restore();
  }, [analysis, imgLoaded, view, filteredNuclei, showPolygons, showCentroids, showEdges, flagUncertain, minConf, selectedNucleus, visibleClasses]);

  const onWheel = (e) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    setView((v) => {
      const nextScale = Math.min(Math.max(v.scale * factor, 0.2), 16);
      const ratio = nextScale / v.scale;
      return {
        scale: nextScale,
        ox: mx - (mx - v.ox) * ratio,
        oy: my - (my - v.oy) * ratio,
      };
    });
  };

  const onMouseDown = (e) => {
    dragRef.current = { active: true, moved: false, sx: e.clientX, sy: e.clientY, ox: view.ox, oy: view.oy };
  };

  const onMouseMove = (e) => {
    if (!dragRef.current.active) return;
    const dx = e.clientX - dragRef.current.sx;
    const dy = e.clientY - dragRef.current.sy;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragRef.current.moved = true;
    setView((v) => ({ ...v, ox: dragRef.current.ox + dx, oy: dragRef.current.oy + dy }));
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
      if (d < bestD) {
        bestD = d;
        best = n;
      }
    }
    if (best) inspectNucleus(best);
  };

  const sp = analysis?.spatial_metrics;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>PathoGraph-CV</h1>
          <span className="badge">Research Prototype — Not For Clinical Diagnosis</span>
          {health && (
            <span className="badge badge-info">
              {health.gpu_name || health.device} · {health.models.cell_ensemble_count}-Seed Ensemble
            </span>
          )}
        </div>
        <div className="controls">
          <input ref={fileInputRef} type="file" accept=".png,.jpg,.jpeg,.tif,.tiff" hidden onChange={handleUpload} />
          <button className="btn btn-primary" disabled={loading} onClick={() => fileInputRef.current?.click()}>
            {loading ? "Analyzing..." : "Upload Tissue Image"}
          </button>
          {samples.length > 0 && (
            <>
              <select className="input" value={selectedSample} onChange={(e) => setSelectedSample(e.target.value)}>
                {samples.map((s) => (
                  <option key={s.sample_id} value={s.sample_id}>
                    [{s.split}] {s.sample_id}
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
            style={{ width: 92 }}
            placeholder="um/px opt."
            value={umPerPx}
            onChange={(e) => setUmPerPx(e.target.value)}
            title="Optional microns-per-pixel for physical density (mm2)"
          />
        </div>
      </header>

      {error && (
        <div style={{ background: "#7f1d1d", color: "#fecaca", padding: "6px 16px", fontSize: "0.82rem" }}>
          {error}
        </div>
      )}

      <div className="workspace">
        {/* LEFT PANEL: Overlays, Filters, Legend, History */}
        <aside className="sidebar-left">
          <div className="card">
            <h3>Overlays</h3>
            <label className="toggle-row">
              <span>Nucleus Polygons</span>
              <input type="checkbox" checked={showPolygons} onChange={(e) => setShowPolygons(e.target.checked)} />
            </label>
            <label className="toggle-row">
              <span>Cell Centroids</span>
              <input type="checkbox" checked={showCentroids} onChange={(e) => setShowCentroids(e.target.checked)} />
            </label>
            <label className="toggle-row">
              <span>Spatial Graph (k=8)</span>
              <input type="checkbox" checked={showEdges} onChange={(e) => setShowEdges(e.target.checked)} />
            </label>
            <label className="toggle-row">
              <span>Highlight Uncertain (Magenta)</span>
              <input type="checkbox" checked={flagUncertain} onChange={(e) => setFlagUncertain(e.target.checked)} />
            </label>
          </div>

          <div className="card">
            <h3>Confidence Filter ({Math.round(minConf * 100)}%)</h3>
            <input
              type="range"
              min="0.25"
              max="0.95"
              step="0.05"
              value={minConf}
              onChange={(e) => setMinConf(parseFloat(e.target.value))}
              style={{ width: "100%" }}
            />
            <label className="toggle-row">
              <span>Hide Below Threshold</span>
              <input type="checkbox" checked={hideBelowConf} onChange={(e) => setHideBelowConf(e.target.checked)} />
            </label>
          </div>

          <div className="card">
            <h3>Cell Classes</h3>
            {CLASSES.map((c) => (
              <label key={c} className="legend-row" style={{ cursor: "pointer" }}>
                <span>
                  <span className="swatch" style={{ background: CLASS_COLORS[c] }} />
                  {c}
                </span>
                <span>
                  {sp ? sp.counts[c] : 0}{" "}
                  <input
                    type="checkbox"
                    checked={visibleClasses[c]}
                    onChange={(e) => setVisibleClasses((p) => ({ ...p, [c]: e.target.checked }))}
                  />
                </span>
              </label>
            ))}
          </div>

          <div className="card">
            <h3>Tissue Cancer (Phase 3 Slot)</h3>
            <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
              {analysis?.tissue_analysis?.message ||
                "Ready for Phase 3 BACH tumour model integration (tumour probability & Grad-CAM heatmap)."}
            </div>
          </div>

          <div className="card">
            <h3>Recent Analyses</h3>
            {history.length === 0 && <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>No runs yet.</div>}
            {history.map((h) => (
              <div key={h.job_id} className="history-item" onClick={() => loadExistingJob(h.job_id)}>
                <div style={{ fontWeight: 600 }}>{h.filename}</div>
                <div style={{ color: "var(--muted)", fontSize: "0.72rem" }}>
                  {h.total_cells} cells · {h.uncertain_cells} uncertain
                </div>
              </div>
            ))}
          </div>
        </aside>

        {/* CENTER VIEWER */}
        <main className="viewer-wrap">
          {!analysis && (
            <div style={{ textAlign: "center", color: "var(--muted)", padding: 24 }}>
              <p style={{ fontSize: "1rem", color: "var(--text)", marginBottom: 8 }}>
                Upload a histopathology tissue image or click <b>Run Sample</b> above.
              </p>
              <p style={{ fontSize: "0.84rem" }}>
                Pipeline: ResNet18-UNet Segmentation → 3-Seed Calibrated Ensemble + Mahalanobis OOD → Spatial TME & Grad-CAM
              </p>
            </div>
          )}
          <canvas
            ref={canvasRef}
            className="viewer-canvas"
            style={{ display: analysis ? "block" : "none" }}
            onWheel={onWheel}
            onMouseDown={onMouseDown}
            onMouseMove={onMouseMove}
            onMouseUp={onMouseUp}
            onMouseLeave={() => (dragRef.current.active = false)}
          />
          {analysis && (
            <div className="viewer-hud">
              <span>{analysis.filename} ({analysis.width}×{analysis.height})</span>
              <span>· {Math.round(view.scale * 100)}%</span>
              <button className="btn" style={{ padding: "2px 7px", fontSize: "0.72rem" }} onClick={() => fitToView(analysis.width, analysis.height)}>
                Reset View
              </button>
              <span style={{ color: "var(--muted)" }}>Click any cell for Grad-CAM</span>
            </div>
          )}
        </main>

        {/* RIGHT PANEL: Cell Inspector + Spatial TME + Export */}
        <aside className="sidebar-right">
          {analysis && (
            <div className="card">
              <h3>Export Results</h3>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <a className="btn" href={`/api/analyses/${analysis.job_id}/geojson`} style={{ textDecoration: "none" }}>
                  GeoJSON (QuPath)
                </a>
                <a className="btn" href={`/api/analyses/${analysis.job_id}/report`} style={{ textDecoration: "none" }}>
                  HTML Report
                </a>
                <a className="btn" href={`/api/analyses/${analysis.job_id}`} target="_blank" rel="noreferrer" style={{ textDecoration: "none" }}>
                  JSON
                </a>
              </div>
            </div>
          )}

          <div className="card">
            <h3>Cell Inspector {selectedNucleus ? `#${selectedNucleus.id}` : ""}</h3>
            {!selectedNucleus ? (
              <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
                Click any detected nucleus in the viewer to inspect its Grad-CAM heatmap, calibrated probabilities, and OOD score.
              </div>
            ) : (
              <>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem", marginBottom: 6 }}>
                  <b style={{ color: CLASS_COLORS[selectedNucleus.cell_type] }}>{selectedNucleus.cell_type}</b>
                  <span>{selectedNucleus.uncertain ? "Flagged Uncertain" : "Confident"}</span>
                </div>
                {CLASSES.map((c) => (
                  <div key={c} className="bar-row">
                    <span>{c}</span>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${selectedNucleus.probs[c] * 100}%`, background: CLASS_COLORS[c] }}
                      />
                    </div>
                    <span>{(selectedNucleus.probs[c] * 100).toFixed(1)}%</span>
                  </div>
                ))}
                <div style={{ fontSize: "0.76rem", color: "var(--muted)", marginTop: 6 }}>
                  Entropy: <b>{selectedNucleus.entropy}</b> · Disagreement: <b>{selectedNucleus.disagreement}</b> ·
                  Mahalanobis: <b>{selectedNucleus.mahalanobis}</b>
                </div>
                {gradcamData && (
                  <>
                    <div className="gradcam-pair">
                      <img src={`data:image/png;base64,${gradcamData.crop_b64}`} alt="Crop" />
                      <img src={`data:image/png;base64,${gradcamData.gradcam_b64}`} alt="Grad-CAM" />
                    </div>
                    <div style={{ fontSize: "0.7rem", color: "var(--muted)", marginTop: 5 }}>
                      {gradcamData.note}
                    </div>
                  </>
                )}
              </>
            )}
          </div>

          {sp && (
            <>
              <div className="card">
                <h3>Spatial TME Statistics</h3>
                <div className="metric-grid">
                  <div className="metric-box">
                    <div className="metric-val">{analysis.summary.total_cells}</div>
                    <div className="metric-lbl">Detected Nuclei ({analysis.summary.uncertain_cells} unc.)</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-val">
                      {sp.density_per_mm2 !== null ? `${sp.density_per_mm2.toFixed(0)} /mm²` : `${sp.density_per_mp.toFixed(0)} /MP`}
                    </div>
                    <div className="metric-lbl">Cell Density</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-val">{analysis.summary.lym_to_epi_ratio}</div>
                    <div className="metric-lbl">Lym : Epi Ratio</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-val">
                      {sp.nn_distances.epi_to_lym_median_px !== null ? `${sp.nn_distances.epi_to_lym_median_px.toFixed(1)} px` : "N/A"}
                    </div>
                    <div className="metric-lbl">Epi → Lym Median Dist</div>
                  </div>
                </div>
              </div>

              <div className="card">
                <h3>Neighborhood Composition (k=8)</h3>
                <table className="heat-table">
                  <thead>
                    <tr>
                      <th>Center \ Nbr</th>
                      {CLASSES.map((c) => (
                        <th key={c}>{c.slice(0, 4)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {CLASSES.map((c, i) => (
                      <tr key={c}>
                        <th>{c.slice(0, 4)}</th>
                        {sp.neighborhood_matrix[i].map((v, j) => (
                          <td key={j} style={{ background: `rgba(56, 189, 248, ${(v * 0.7).toFixed(2)})` }}>
                            {(v * 100).toFixed(0)}%
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
