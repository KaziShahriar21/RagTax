export default function PredictionResult({ result }) {
  const isAllowed  = result.prediction === "Allowed"
  const confidence = Math.round(result.confidence * 100)
  const winProb    = Math.round(result.win_probability * 100)
  const loseProb   = Math.round(result.lose_probability * 100)

  const confidenceLabel =
    confidence >= 80 ? "High Confidence" :
    confidence >= 65 ? "Moderate Confidence" :
    "Low Confidence"

  const sourceLabel = {
    hybrid          : "Hybrid AI (Classifier + RAG)",
    classifier_only : "Classifier Only",
    rag_dominant    : "RAG Dominant"
  }[result.source] || result.source

  const renderExplanation = (text) => {
    if (!text) return null
    return text.split("\n").map((line, i) => {
      if (
        line.startsWith("WHY") ||
        line.startsWith("RISKS") ||
        line.startsWith("SIMILAR") ||
        line.startsWith("RECOMMENDATION") ||
        line.startsWith("PREDICTED") ||
        line.startsWith("FACTORS")
      ) {
        return (
          <p key={i} style={{
            color         : "#c9a84c",
            fontWeight    : "700",
            fontSize      : "0.78rem",
            textTransform : "uppercase",
            letterSpacing : "0.08em",
            marginTop     : "0.75rem",
            marginBottom  : "0.25rem",
            margin        : "0.75rem 0 0.25rem 0"
          }}>
            {line}
          </p>
        )
      }
      if (line.match(/^\s+\d\./)) {
        return (
          <p key={i} style={{
            fontSize      : "0.875rem",
            color         : "#e8e0d0",
            lineHeight    : "1.6",
            paddingLeft   : "0.75rem",
            borderLeft    : `2px solid ${isAllowed
              ? "#4a9e6b" : "#c0453a"}`,
            marginBottom  : "0.4rem",
            margin        : "0 0 0.4rem 0"
          }}>
            {line.trim()}
          </p>
        )
      }
      if (line.startsWith("WARNING")) {
        return (
          <p key={i} style={{
            fontSize      : "0.78rem",
            color         : "#8a7f6e",
            fontStyle     : "italic",
            marginTop     : "0.75rem",
            borderTop     : "1px solid #2e2a22",
            paddingTop    : "0.75rem",
            margin        : "0.75rem 0 0 0"
          }}>
            {line}
          </p>
        )
      }
      if (!line.trim()) return <br key={i} />
      return (
        <p key={i} style={{
          fontSize  : "0.875rem",
          color     : "#e8e0d0",
          lineHeight: "1.6",
          margin    : "0 0 0.25rem 0"
        }}>
          {line}
        </p>
      )
    })
  }

  return (
    <div className={`result-card ${isAllowed
      ? "result-allowed"
      : "result-dismissed"}`}>

      {/* ── Main verdict ────────────────────────────────────────────── */}
      <div className="verdict">
        <div className={`verdict-icon ${isAllowed
          ? "icon-allowed"
          : "icon-dismissed"}`}>
          {isAllowed ? "✓" : "✗"}
        </div>
        <div className="verdict-text">
          <h2 className="verdict-label">Predicted Outcome</h2>
          <h1 className={`verdict-value ${isAllowed
            ? "text-allowed"
            : "text-dismissed"}`}>
            {result.prediction}
          </h1>
          <p className="verdict-confidence">
            {confidenceLabel} · {confidence}%
          </p>
        </div>
      </div>

      {/* ── Probability bar ─────────────────────────────────────────── */}
      <div className="prob-section">
        <div className="prob-bar-wrap">
          <div
            className="prob-bar-fill prob-allowed"
            style={{ width: `${winProb}%` }}
          />
          <div
            className="prob-bar-fill prob-dismissed"
            style={{ width: `${loseProb}%` }}
          />
        </div>
        <div className="prob-labels">
          <span className="prob-label-allowed">
            Allowed {winProb}%
          </span>
          <span className="prob-label-dismissed">
            Dismissed {loseProb}%
          </span>
        </div>
      </div>

      {/* ── Case Summary ────────────────────────────────────────────── */}
      {result.summary && (
        <div className="summary-section">
          <h3 className="summary-title">
            Case Summary
            {result.summary_stats && (
              <span className="summary-badge">
                {result.summary_stats.model_used} ·{" "}
                {result.summary_stats.original_words} words
                {" → "}
                {result.summary_stats.summary_words} words
                {" ("}
                {result.summary_stats.compression} compressed
                {")"}
              </span>
            )}
          </h3>
          <p className="summary-text">{result.summary}</p>
        </div>
      )}

      {/* ── Why Explanation ─────────────────────────────────────────── */}
      <div className="explanation">
        <h3 className="explanation-title">
          Why this case is predicted as{" "}
          <span style={{
            color: isAllowed ? "#4a9e6b" : "#c0453a"
          }}>
            {result.prediction}
          </span>
        </h3>
        <div className="explanation-text">
          {renderExplanation(result.explanation)}
        </div>
      </div>

      {/* ── Meta ────────────────────────────────────────────────────── */}
      <div className="result-meta">
        <span className="meta-item">
          AI {sourceLabel}
        </span>
        <span className="meta-item">
          Time {result.processing_time_ms}ms
        </span>
      </div>

    </div>
  )
}