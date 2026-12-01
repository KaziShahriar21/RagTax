import { useState, useEffect } from "react"
import LoginForm        from "./components/LoginForm"
import CaseForm         from "./components/CaseForm"
import PredictionResult from "./components/PredictionResult"
import SimilarCases     from "./components/SimilarCases"
import WarningBanner    from "./components/WarningBanner"
import UserHistory      from "./components/UserHistory"

export default function App() {
  const [user, setUser]           = useState(null)
  const [result, setResult]       = useState(null)
  const [loading, setLoading]     = useState(false)
  const [error, setError]         = useState(null)
  const [showHistory, setShowHistory] = useState(false)

  // Check for existing session on load
  useEffect(() => {
    const session_id = localStorage.getItem("session_id")
    const username   = localStorage.getItem("username")
    const user_id    = localStorage.getItem("user_id")
    if (session_id && username) {
      setUser({ session_id, username, user_id })
    }
  }, [])

  const handleLogin = (userData) => {
    setUser(userData)
  }

  const handleLogout = async () => {
    if (user?.session_id) {
      await fetch("http://localhost:8000/auth/logout", {
        method : "POST",
        headers: {
          "Authorization": `Bearer ${user.session_id}`
        }
      })
    }
    localStorage.removeItem("session_id")
    localStorage.removeItem("username")
    localStorage.removeItem("user_id")
    setUser(null)
    setResult(null)
  }

  const getHeaders = () => {
    const headers = { "Content-Type": "application/json" }
    if (user?.session_id) {
      headers["Authorization"] = `Bearer ${user.session_id}`
    }
    return headers
  }

  const handleSubmit = async (caseDescription) => {
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await fetch(
        "http://localhost:8000/predict", {
        method : "POST",
        headers: getHeaders(),
        body   : JSON.stringify({
          case_description: caseDescription
        })
      })

      if (!response.ok) {
        const err = await response.json()
        throw new Error(err.detail || "Prediction failed")
      }

      const data = await response.json()
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const handlePdfSubmit = async (pdfFile) => {
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const formData = new FormData()
      formData.append("file", pdfFile)

      const headers = {}
      if (user?.session_id) {
        headers["Authorization"] = `Bearer ${user.session_id}`
      }

      const response = await fetch(
        "http://localhost:8000/predict-pdf", {
        method : "POST",
        headers: headers,
        body   : formData
      })

      if (!response.ok) {
        const err = await response.json()
        throw new Error(err.detail || "PDF prediction failed")
      }

      const data = await response.json()
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleReset = () => {
    setResult(null)
    setError(null)
  }

  // Show login if not authenticated
  if (!user) {
    return <LoginForm onLogin={handleLogin} />
  }

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <span className="logo-icon">⚖</span>
            <div>
              <h1 className="logo-title">RagTax</h1>
              <p className="logo-sub">
                Bangladesh Tax Law Predictor
              </p>
            </div>
          </div>
          <div className="header-actions">
            <span className="header-user">
              {user.username}
            </span>
            <button
              className="history-btn"
              onClick={() => setShowHistory(true)}
            >
              History
            </button>
            <button
              className="logout-btn"
              onClick={handleLogout}
            >
              Logout
            </button>
          </div>
        </div>
      </header>

      <main className="main">
        {!result ? (
          <div className="form-section">
            <div className="hero">
              <h2 className="hero-title">
                Predict Your Tax Case Outcome
              </h2>
              <p className="hero-desc">
                Describe your legal situation or upload a PDF
                and our AI will analyze it against thousands
                of Bangladesh tax law cases.
              </p>
            </div>
            <CaseForm
              onSubmit    = {handleSubmit}
              onPdfSubmit = {handlePdfSubmit}
              loading     = {loading}
            />
            {error && (
              <div className="error-box">
                <span>Warning: {error}</span>
              </div>
            )}
          </div>
        ) : (
          <div className="result-section">
            {/* Emotion response */}
            {result.emotion && (
              <div className="emotion-banner">
                <span className="emotion-icon">
                  {result.emotion.emotion === "fear"     ? "😟" :
                   result.emotion.emotion === "sadness"  ? "😢" :
                   result.emotion.emotion === "anger"    ? "😠" :
                   result.emotion.emotion === "joy"      ? "😊" :
                   result.emotion.emotion === "surprise" ? "😮" : "😐"}
                </span>
                <div>
                  <span className="emotion-label">
                    Detected emotion: {result.emotion.emotion}
                    ({Math.round(
                      result.emotion.emotion_score * 100
                    )}%)
                  </span>
                  <p className="emotion-response">
                    {result.emotion.emotional_response}
                  </p>
                </div>
              </div>
            )}

            <PredictionResult result={result} />
            <SimilarCases cases={result.similar_cases} />

            {/* Warning banner + session analysis */}
            <WarningBanner
              sessionAnalysis={result.session_analysis}
            />

            <button
              className="reset-btn"
              onClick={handleReset}
            >
              Analyze Another Case
            </button>
          </div>
        )}
      </main>

      {/* History panel */}
      {showHistory && (
        <UserHistory
          sessionId={user.session_id}
          onClose={() => setShowHistory(false)}
        />
      )}

      <footer className="footer">
        <p>
          RagTax AI · Not legal advice ·
          Consult a qualified attorney
        </p>
      </footer>
    </div>
  )
}