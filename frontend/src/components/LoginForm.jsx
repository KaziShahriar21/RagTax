import { useState } from "react"

export default function LoginForm({ onLogin }) {
  const [mode, setMode]         = useState("login")
  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  const [email, setEmail]       = useState("")
  const [error, setError]       = useState(null)
  const [loading, setLoading]   = useState(false)

  const handleSubmit = async () => {
    if (!username || !password) return
    setLoading(true)
    setError(null)

    try {
      const url  = mode === "login"
        ? "http://localhost:8000/auth/login"
        : "http://localhost:8000/auth/register"

      const body = mode === "login"
        ? { username, password }
        : { username, password, email }

      const res  = await fetch(url, {
        method  : "POST",
        headers : { "Content-Type": "application/json" },
        body    : JSON.stringify(body)
      })

      const data = await res.json()

      if (!res.ok) {
        throw new Error(data.detail || "Authentication failed")
      }

      if (mode === "register") {
        setMode("login")
        setError(null)
        alert("Registered successfully! Please login.")
        return
      }

      localStorage.setItem("session_id", data.session_id)
      localStorage.setItem("username",   data.username)
      localStorage.setItem("user_id",    data.user_id)

      onLogin({
        session_id: data.session_id,
        username  : data.username,
        user_id   : data.user_id
      })

    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="login-wrap">
      <div className="login-card">
        <div className="login-logo">
          <span className="logo-icon">⚖</span>
          <h1 className="logo-title">RagTax</h1>
          <p className="logo-sub">Bangladesh Tax Law Predictor</p>
        </div>

        <div className="mode-toggle">
          <button
            className={`mode-btn ${mode === "login" ? "mode-active" : ""}`}
            onClick={() => { setMode("login"); setError(null) }}
          >
            Login
          </button>
          <button
            className={`mode-btn ${mode === "register" ? "mode-active" : ""}`}
            onClick={() => { setMode("register"); setError(null) }}
          >
            Register
          </button>
        </div>

        <div className="login-fields">
          <input
            className="login-input"
            type="text"
            placeholder="Username"
            value={username}
            onChange={e => setUsername(e.target.value)}
          />
          {mode === "register" && (
            <input
              className="login-input"
              type="email"
              placeholder="Email (optional)"
              value={email}
              onChange={e => setEmail(e.target.value)}
            />
          )}
          <input
            className="login-input"
            type="password"
            placeholder="Password"
            value={password}
            onChange={e => setPassword(e.target.value)}
            onKeyDown={e => e.key === "Enter" && handleSubmit()}
          />
        </div>

        {error && (
          <div className="login-error">{error}</div>
        )}

        <button
          className="submit-btn"
          onClick={handleSubmit}
          disabled={loading || !username || !password}
          style={{ width: "100%", marginTop: "1rem" }}
        >
          {loading ? (
            <span className="btn-inner">
              <span className="spinner" />
              {mode === "login" ? "Logging in..." : "Registering..."}
            </span>
          ) : (
            mode === "login" ? "Login →" : "Register →"
          )}
        </button>
      </div>
    </div>
  )
}