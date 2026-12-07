import React, { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
const CITE_RE = /(\[[a-z0-9_]+ §[0-9A-Z]+\])/g;
const CITE_PARSE_RE = /^\[([a-z0-9_]+) §([0-9A-Z]+)\]$/;

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const parseLine = (line) => {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === "," && !inQuotes) {
        out.push(cur);
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur);
    return out;
  };
  const headers = parseLine(lines[0]);
  return lines.slice(1).map((line) => {
    const vals = parseLine(line);
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = vals[idx] ?? "";
    });
    return obj;
  });
}

function AblationChart({ rows }) {
  if (!rows.length) return null;
  const width = 940;
  const barH = 22;
  const rowGap = 10;
  const labelW = 310;
  const chartW = 540;
  const height = rows.length * (barH + rowGap) + 34;

  return (
    <div className="chart-wrap">
      <svg width={width} height={height} role="img" aria-label="Ablation Recall@5 and MRR chart">
        <text x={labelW} y={16} fontSize="12" fill="#5a6472">
          Recall@5 (any) — dark blue | MRR — amber
        </text>
        {rows.map((r, idx) => {
          const y = 28 + idx * (barH + rowGap);
          const r5 = parseFloat(r.recall_at_5_any) || 0;
          const mrr = parseFloat(r.mrr) || 0;
          const sec = parseFloat(r.sec_per_query) || 0;
          const label = `${r.experiment}: ${r.variant}`.slice(0, 42);
          return (
            <g key={`${r.experiment}-${r.variant}-${idx}`}>
              <text x={4} y={y + 14} fontSize="11.5" fill="#17202b">
                {label}
              </text>
              <rect x={labelW} y={y} width={r5 * chartW} height={11} rx={2} fill="#1d4e6b" />
              <rect x={labelW} y={y + 12} width={mrr * chartW} height={8} rx={2} fill="#9a5b13" />
              <text x={labelW + Math.max(r5, mrr) * chartW + 8} y={y + 14} fontSize="11" fill="#5a6472">
                {r5.toFixed(3)} / {mrr.toFixed(3)} ({sec.toFixed(2)}s)
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function AskView() {
  const [question, setQuestion] = useState("");
  const [rerank, setRerank] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [modalSec, setModalSec] = useState(null);
  const [secError, setSecError] = useState("");
  const [passagesOpen, setPassagesOpen] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    if (question.trim().length < 3) {
      setError("Please enter a question of at least 3 characters.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const resp = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question.trim(), rerank }),
      });
      if (!resp.ok) {
        const errBody = await resp.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${resp.status}`);
      }
      setResult(await resp.json());
    } catch (err) {
      setError(err.message || "Request failed");
    } finally {
      setLoading(false);
    }
  }

  async function openSection(docId, sectionNo) {
    setSecError("");
    try {
      const resp = await fetch(`${API_BASE}/sections/${encodeURIComponent(docId)}/${encodeURIComponent(sectionNo)}`);
      if (!resp.ok) {
        throw new Error(`Section ${docId} §${sectionNo} not found (HTTP ${resp.status})`);
      }
      setModalSec(await resp.json());
    } catch (err) {
      setSecError(err.message || "Could not load section");
    }
  }

  function renderCitedAnswer(text, citations) {
    const validSet = new Set(
      (citations || []).filter((c) => c.valid).map((c) => `${c.doc_id}::${c.section_no}`)
    );
    return text.split(CITE_RE).map((part, idx) => {
      const m = part.match(CITE_PARSE_RE);
      if (!m) return <React.Fragment key={idx}>{part}</React.Fragment>;
      const [, docId, secNo] = m;
      const isValid = validSet.has(`${docId}::${secNo}`);
      return (
        <button
          key={idx}
          type="button"
          className={`cite-pill ${isValid ? "" : "invalid"}`}
          onClick={() => openSection(docId, secNo)}
          title={`View ${docId} §${secNo}`}
        >
          {part}
        </button>
      );
    });
  }

  return (
    <div>
      <div className="card">
        <form className="ask-form" onSubmit={handleSubmit}>
          <textarea
            className="ask-input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question about Indian statutes (e.g., Within how many days must a CPIO provide information under RTI?)"
            maxLength={500}
          />
          <div className="form-controls">
            <label className="checkbox-label">
              <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
              Enable cross-encoder rerank (slower, off by default)
            </label>
            <button type="submit" className="primary-btn" disabled={loading}>
              {loading ? "Searching statutes..." : "Ask LexRAG"}
            </button>
          </div>
        </form>
      </div>

      {error && <div className="error-box">{error}</div>}
      {secError && <div className="error-box">{secError}</div>}

      {result && (
        <div className="card">
          <div className="answer-header">
            <strong>Cited Statutory Answer</strong>
            <div>
              {result.refused ? (
                <span className="badge badge-refused">Insufficient Evidence</span>
              ) : result.partial ? (
                <span className="badge badge-warn">Partial Coverage</span>
              ) : (
                <span className="badge badge-ok">Cited Answer</span>
              )}
            </div>
          </div>

          <div className="answer-body">{renderCitedAnswer(result.answer, result.citations)}</div>

          <div className="meta-strip">
            <span>Mode: {result.config?.chunk} / {result.config?.retrieval}{result.config?.rerank ? " + rerank" : ""} / k={result.config?.k}</span>
            <span>Total latency: {Math.round(result.latency_ms?.total || 0)} ms</span>
            <span>API latency: {Math.round(result.latency_ms?.api_generate || 0)} ms</span>
            <span>Tokens: {result.tokens?.prompt || 0} in / {result.tokens?.completion || 0} out</span>
          </div>

          <div style={{ marginTop: 14 }}>
            <button
              type="button"
              className="tab-btn"
              onClick={() => setPassagesOpen((o) => !o)}
            >
              {passagesOpen ? "Hide" : "Show"} Retrieved Passages ({result.retrieved?.length || 0})
            </button>
            {passagesOpen &&
              (result.retrieved || []).map((p, idx) => (
                <div className="passage-item" key={`${p.chunk_id}-${idx}`}>
                  <div className="passage-header">
                    <span>
                      [{p.doc_id} {p.section_no ? `§${p.section_no}` : ""}] {p.header}
                    </span>
                    <span>score: {Number(p.score).toFixed(4)}</span>
                  </div>
                  <div className="passage-text">{p.text}</div>
                </div>
              ))}
          </div>
        </div>
      )}

      {modalSec && (
        <div className="modal-backdrop" onClick={() => setModalSec(null)}>
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div className="modal-top">
              <div>
                <h3 style={{ margin: 0 }}>
                  {modalSec.act} — Section {modalSec.section_no}
                </h3>
                <div style={{ color: "#5a6472", fontSize: "0.9rem" }}>
                  {modalSec.chapter || ""} {modalSec.section_title ? `| ${modalSec.section_title}` : ""} (pp. {modalSec.page_start}–{modalSec.page_end})
                </div>
              </div>
              <button type="button" className="tab-btn" onClick={() => setModalSec(null)}>
                Close
              </button>
            </div>
            <div className="passage-text">{modalSec.text}</div>
          </div>
        </div>
      )}
    </div>
  );
}

function ResultsView() {
  const [rows, setRows] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const apiResp = await fetch(`${API_BASE}/ablations`);
        if (apiResp.ok) {
          const json = await apiResp.json();
          if (active && json.length) {
            setRows(json);
            return;
          }
        }
      } catch {
        // fallback to bundled static CSV
      }
      try {
        const csvResp = await fetch("/ablations_summary.csv");
        if (!csvResp.ok) throw new Error("Failed to load ablations_summary.csv");
        const parsed = parseCsv(await csvResp.text());
        if (active) setRows(parsed);
      } catch (err) {
        if (active) setError(err.message || "Could not load ablation results");
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="card">
      <h2 style={{ marginTop: 0 }}>Ablation Results (Dev Split, Retrieval Metrics)</h2>
      {error && <div className="error-box">{error}</div>}
      <AblationChart rows={rows} />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Experiment</th>
              <th>Variant</th>
              <th>r@5 (any)</th>
              <th>r@5 (all)</th>
              <th>MRR</th>
              <th>nDCG@10</th>
              <th>sec/q</th>
              <th>Gained vs Chain Base</th>
              <th>Lost vs Chain Base</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, idx) => (
              <tr key={idx}>
                <td>{r.experiment}</td>
                <td>{r.variant}</td>
                <td>{r.recall_at_5_any}</td>
                <td>{r.recall_at_5_all}</td>
                <td>{r.mrr}</td>
                <td>{r.ndcg_at_10}</td>
                <td>{r.sec_per_query}</td>
                <td>{r.gained_vs_chain_base || "—"}</td>
                <td>{r.lost_vs_chain_base || "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function App() {
  const [view, setView] = useState("ask");

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>LexRAG</h1>
          <span>Cited Retrieval &amp; Q&amp;A over Indian Statutes</span>
        </div>
        <nav className="nav-tabs">
          <button
            type="button"
            className={`tab-btn ${view === "ask" ? "active" : ""}`}
            onClick={() => setView("ask")}
          >
            Ask
          </button>
          <button
            type="button"
            className={`tab-btn ${view === "results" ? "active" : ""}`}
            onClick={() => setView("results")}
          >
            Results
          </button>
        </nav>
      </header>

      <div className="disclaimer">
        <strong>Notice:</strong> LexRAG quotes and cites provisions from official central Indian statutes. It does not provide legal advice or legal conclusions.
      </div>

      {view === "ask" ? <AskView /> : <ResultsView />}
    </div>
  );
}
