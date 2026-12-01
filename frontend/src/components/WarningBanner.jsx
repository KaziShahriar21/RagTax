export default function WarningBanner({ sessionAnalysis }) {
  if (!sessionAnalysis) return null

  const {
    show_warning,
    warning_type,
    warning_message,
    show_attorney_banner,
    attorney_message,
    agentic_insight,
    session_stats
  } = sessionAnalysis

  return (
    <div className="warning-wrap">

      {/* Attorney Banner */}
      {show_attorney_banner && (
        <div className="attorney-banner">
          <div className="attorney-icon">⚖</div>
          <div className="attorney-content">
            <h3 className="attorney-title">
              Professional Legal Advice Recommended
            </h3>
            <p className="attorney-text">{attorney_message}</p>
          </div>
        </div>
      )}

      {/* Warning Message */}
      {show_warning && !show_attorney_banner && (
        <div className={`warning-banner warning-${warning_type}`}>
          <span className="warning-icon">
            {warning_type === "distress" ? "❤" : "⚠"}
          </span>
          <p className="warning-text">{warning_message}</p>
        </div>
      )}

      {/* Session Stats */}
      {session_stats && session_stats.total >= 3 && (
        <div className="session-stats">
          <h3 className="stats-title">Your Session Summary</h3>
          <div className="stats-grid">
            <div className="stat-box">
              <span className="stat-number">
                {session_stats.total}
              </span>
              <span className="stat-label">Total Submissions</span>
            </div>
            <div className="stat-box stat-allowed">
              <span className="stat-number">
                {session_stats.allowed}
              </span>
              <span className="stat-label">Allowed</span>
            </div>
            <div className="stat-box stat-dismissed">
              <span className="stat-number">
                {session_stats.dismissed}
              </span>
              <span className="stat-label">Dismissed</span>
            </div>
            <div className="stat-box">
              <span className="stat-number">
                {Math.round(
                  (session_stats.avg_confidence || 0) * 100
                )}%
              </span>
              <span className="stat-label">Avg Confidence</span>
            </div>
          </div>
        </div>
      )}

      {/* Agentic Insight */}
      {agentic_insight && (
        <div className="agentic-insight">
          <h3 className="insight-title">AI Insight</h3>
          <p className="insight-text">{agentic_insight}</p>
        </div>
      )}

    </div>
  )
}