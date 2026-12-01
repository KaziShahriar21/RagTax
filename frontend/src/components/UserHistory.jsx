import { useState, useEffect } from "react"

export default function UserHistory({ sessionId, onClose }) {
  const [predictions, setPredictions] = useState([])
  const [loading, setLoading]         = useState(true)

  useEffect(() => {
    fetchHistory()
  }, [])

  const fetchHistory = async () => {
    try {
      const res = await fetch("http://localhost:8000/history", {
        headers: { "Authorization": `Bearer ${sessionId}` }
      })
      const data = await res.json()
      setPredictions(data.predictions || [])
    } catch (err) {
      console.error("Failed to fetch history:", err)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="history-overlay">
      <div className="history-panel">
        <div className="history-header">
          <h2 className="history-title">Prediction History</h2>
          <button className="history-close" onClick={onClose}>
            ✕
          </button>
        </div>

        {loading ? (
          <div className="history-loading">
            <span className="spinner" /> Loading history...
          </div>
        ) : predictions.length === 0 ? (
          <div className="history-empty">
            No predictions yet. Submit a case to get started!
          </div>
        ) : (
          <div className="history-list">
            {predictions.map((p, i) => (
              <div key={i} className="history-item">
                <div className="history-item-header">
                  <span className={`similar-outcome
                    ${p.prediction === "Allowed"
                      ? "outcome-allowed"
                      : "outcome-dismissed"}`}>
                    {p.prediction}
                  </span>
                  <span className="history-confidence">
                    {Math.round(p.confidence * 100)}%
                  </span>
                  <span className="history-emotion">
                    {p.emotion}
                  </span>
                  <span className="history-date">
                    {new Date(p.created_at)
                      .toLocaleDateString()}
                  </span>
                </div>
                <p className="history-desc">
                  {p.case_description?.slice(0, 120)}...
                </p>
                {p.summary && (
                  <p className="history-summary">
                    Summary: {p.summary?.slice(0, 100)}...
                  </p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}