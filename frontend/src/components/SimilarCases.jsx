export default function SimilarCases({ cases }) {
  if (!cases || cases.length === 0) return null

  return (
    <div className="similar-section">
      <h3 className="similar-title">Similar Past Cases</h3>
      <div className="similar-grid">
        {cases.map((c, i) => {
          const isAllowed = c.outcome.toLowerCase() === "allowed"
          const simPct    = Math.round(c.similarity * 100)

          return (
            <div key={i} className="similar-card">
              <div className="similar-card-header">
                <span className="similar-id">Case #{c.case_id}</span>
                <span className={`similar-outcome ${isAllowed ? "outcome-allowed" : "outcome-dismissed"}`}>
                  {c.outcome}
                </span>
              </div>

              <div className="similar-meta">
                {c.case_type && c.case_type !== "unknown" && (
                  <span className="similar-tag">{c.case_type}</span>
                )}
                {c.court_level && c.court_level !== "unknown" && (
                  <span className="similar-tag">{c.court_level}</span>
                )}
              </div>

              <p className="similar-text">{c.text?.slice(0, 180)}...</p>

              <div className="similar-sim">
                <div className="sim-bar-wrap">
                  <div className="sim-bar-fill" style={{ width: `${simPct}%` }} />
                </div>
                <span className="sim-pct">{simPct}% match</span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}