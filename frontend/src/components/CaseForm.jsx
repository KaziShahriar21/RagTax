import { useState } from "react"

const EXAMPLE = `The taxpayer is a private limited company registered under the Companies Act. The National Board of Revenue (NBR) issued an assessment order for the income year 2020-2021 under the Income Tax Ordinance 1984, claiming undisclosed income of BDT 50,00,000. The company has filed an appeal to the Taxes Appellate Tribunal arguing that all income was properly declared and the assessment order was made without sufficient evidence. The Deputy Commissioner of Taxes conducted the assessment ex-parte without giving proper notice.`

export default function CaseForm({ onSubmit, onPdfSubmit, loading }) {
  const [text, setText]       = useState("")
  const [pdfFile, setPdfFile] = useState(null)
  const [mode, setMode]       = useState("text")  // "text" or "pdf"

  const charCount = text.length
  const isValid   = mode === "text"
    ? charCount >= 50
    : pdfFile !== null

  const handleSubmit = () => {
    if (!isValid || loading) return
    if (mode === "text") {
      onSubmit(text)
    } else {
      onPdfSubmit(pdfFile)
    }
  }

  const handleExample = () => {
    setMode("text")
    setText(EXAMPLE)
  }

  const handlePdfChange = (e) => {
    const file = e.target.files[0]
    if (file && file.type === "application/pdf") {
      setPdfFile(file)
    }
  }

  const handleRemovePdf = () => {
    setPdfFile(null)
  }

  return (
    <div className="form-card">

      {/* Mode toggle */}
      <div className="mode-toggle">
        <button
          className={`mode-btn ${mode === "text" ? "mode-active" : ""}`}
          onClick={() => setMode("text")}
          type="button"
        >
          Type Description
        </button>
        <button
          className={`mode-btn ${mode === "pdf" ? "mode-active" : ""}`}
          onClick={() => setMode("pdf")}
          type="button"
        >
          Upload PDF
        </button>
      </div>

      {/* Text mode */}
      {mode === "text" && (
        <>
          <div className="form-header">
            <label className="form-label">Case Description</label>
            <button
              className="example-btn"
              onClick={handleExample}
              type="button"
            >
              Load Example
            </button>
          </div>

          <textarea
            className="form-textarea"
            placeholder="Describe your tax case in detail... Include the type of tax, the dispute, which court or authority is involved, and what outcome you are seeking."
            value={text}
            onChange={e => setText(e.target.value)}
            rows={10}
            maxLength={10000}
          />

          <div className="form-footer">
            <span className={`char-count ${!isValid && charCount > 0 ? "char-warn" : ""}`}>
              {charCount}/10,000 {!isValid && charCount > 0 && "· minimum 50 characters"}
            </span>
            <button
              className={`submit-btn ${loading ? "loading" : ""}`}
              onClick={handleSubmit}
              disabled={!isValid || loading}
            >
              {loading ? (
                <span className="btn-inner">
                  <span className="spinner" /> Analyzing...
                </span>
              ) : (
                <span className="btn-inner">Predict Outcome →</span>
              )}
            </button>
          </div>
        </>
      )}

      {/* PDF mode */}
      {mode === "pdf" && (
        <>
          <div className="form-header">
            <label className="form-label">Upload Case PDF</label>
          </div>

          {!pdfFile ? (
            <div className="pdf-dropzone">
              <input
                type="file"
                accept=".pdf"
                onChange={handlePdfChange}
                id="pdf-upload"
                style={{ display: "none" }}
              />
              <label htmlFor="pdf-upload" className="pdf-upload-label">
                <span className="pdf-icon">📄</span>
                <span className="pdf-upload-text">
                  Click to upload a PDF
                </span>
                <span className="pdf-upload-sub">
                  Court judgment or case document
                </span>
              </label>
            </div>
          ) : (
            <div className="pdf-selected">
              <span className="pdf-icon">📄</span>
              <div className="pdf-info">
                <span className="pdf-name">{pdfFile.name}</span>
                <span className="pdf-size">
                  {(pdfFile.size / 1024).toFixed(1)} KB
                </span>
              </div>
              <button
                className="pdf-remove"
                onClick={handleRemovePdf}
                type="button"
              >
                ✕
              </button>
            </div>
          )}

          <div className="form-footer">
            <span className="char-count">
              {pdfFile
                ? "PDF ready for analysis"
                : "Please upload a PDF file"}
            </span>
            <button
              className={`submit-btn ${loading ? "loading" : ""}`}
              onClick={handleSubmit}
              disabled={!isValid || loading}
            >
              {loading ? (
                <span className="btn-inner">
                  <span className="spinner" /> Analyzing PDF...
                </span>
              ) : (
                <span className="btn-inner">Predict Outcome →</span>
              )}
            </button>
          </div>
        </>
      )}

      <div className="form-tips">
        <p className="tips-title">For best results, include:</p>
        <ul className="tips-list">
          <li>Type of tax (Income Tax, VAT, Customs)</li>
          <li>Which authority or court is involved</li>
          <li>The specific dispute or allegation</li>
          <li>Any relevant sections of law mentioned</li>
        </ul>
      </div>
    </div>
  )
}