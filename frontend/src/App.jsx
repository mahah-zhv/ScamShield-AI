
import { useEffect, useState } from 'react'
import './App.css'
import { analyzeInput, fetchHistory } from './services/api'

const modules = [
  { id: 'message', name: 'SMS Intelligence', detail: 'Spam & scam message detection', icon: '✉' },
  { id: 'url', name: 'URL Scanner', detail: 'Phishing link analysis', icon: '◎' },
  { id: 'job', name: 'Job Fraud Detection', detail: 'Fake recruitment analysis', icon: '⌘' },
]

// Convert explanation keys into readable headings
function formatHeading(value) {
  return String(value)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, char => char.toUpperCase())
}

// Safely display explanation values without React object errors
function ExplanationValue({ value }) {
  if (value === null || value === undefined || value === '') {
    return <p>Not available.</p>
  }

  if (Array.isArray(value)) {
    if (value.length === 0) return <p>None identified.</p>

    return (
      <ul className="explanation-list">
        {value.map((item, index) => (
          <li key={index}>
            {typeof item === 'object'
              ? JSON.stringify(item)
              : String(item)}
          </li>
        ))}
      </ul>
    )
  }

  if (typeof value === 'object') {
    return (
      <pre className="explanation-json">
        {JSON.stringify(value, null, 2)}
      </pre>
    )
  }

  return <p>{String(value)}</p>
}

function App() {
  const [analysisType, setAnalysisType] = useState('message')
  const [inputValue, setInputValue] = useState('')
  const [language, setLanguage] = useState('English')
  const [includeExplanation, setIncludeExplanation] = useState(true)

  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [totalRecords, setTotalRecords] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [backendStatus, setBackendStatus] = useState('checking')

  useEffect(() => {
    checkBackend()
    loadHistory()
  }, [])

  async function checkBackend() {
    try {
      const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
const response = await fetch(`${API_BASE_URL}/health`)
      if (!response.ok) throw new Error('Backend unavailable')
      setBackendStatus('connected')
    } catch {
      setBackendStatus('offline')
    }
  }

  async function loadHistory() {
    try {
      const data = await fetchHistory(10, 0)
      setHistory(data.history || [])
      setTotalRecords(data.total_records || 0)
    } catch (err) {
      console.error('History loading failed:', err)
    }
  }

  function selectType(type) {
    setAnalysisType(type)
    setInputValue('')
    setResult(null)
    setError('')
  }

  function getValue(data, keys, fallback = null) {
    for (const key of keys) {
      if (data?.[key] !== undefined && data?.[key] !== null) {
        return data[key]
      }
    }
    return fallback
  }

  async function handleAnalyze(event) {
    event.preventDefault()

    if (!inputValue.trim()) {
      setError('Please enter content to analyse.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    const common = {
      include_explanation: includeExplanation,
      language,
    }

    let payload = {}

    if (analysisType === 'message') {
      payload = { message: inputValue.trim(), ...common }
    } else if (analysisType === 'url') {
      payload = { url: inputValue.trim(), ...common }
    } else {
      payload = { job_description: inputValue.trim(), ...common }
    }

    try {
      const response = await analyzeInput(payload)

      console.log('ScamShield API response:', response)

      const data =
        response?.result ??
        response?.analysis ??
        response?.data ??
        response

      if (!data || typeof data !== 'object') {
        throw new Error('The backend returned an empty analysis result.')
      }

      const normalizedResult = {
        ...data,

        overall_risk_level: getValue(
          data,
          ['overall_risk_level', 'risk_level', 'riskLevel', 'prediction', 'classification'],
          'Unknown'
        ),

        overall_risk_score: getValue(
          data,
          ['overall_risk_score', 'risk_score', 'riskScore', 'score', 'probability'],
          0
        ),

        highest_risk_component: getValue(
          data,
          ['highest_risk_component', 'risk_component', 'detected_component'],
          'Not specified'
        ),

        explanation: getValue(
          data,
          ['explanation', 'ai_explanation', 'reason', 'analysis_explanation'],
          ''
        ),

        disclaimer: getValue(
          data,
          ['disclaimer', 'safety_disclaimer'],
          ''
        ),

        project: getValue(
          data,
          ['project', 'project_name'],
          'ScamShield AI'
        ),
      }

      setResult(normalizedResult)

      await loadHistory()

    } catch (err) {
      console.error('Analysis failed:', err)
      setError(err.message || 'Analysis failed. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  const threatCount = history.filter(
    item => item.result?.overall_risk_level?.toLowerCase() === 'high'
  ).length

  const safeCount = history.filter(
    item => item.result?.overall_risk_level?.toLowerCase() === 'low'
  ).length

  const mediumCount = history.filter(
    item => item.result?.overall_risk_level?.toLowerCase() === 'medium'
  ).length

  const riskLevel = result?.overall_risk_level || 'Unknown'
  const riskScore = Number(result?.overall_risk_score ?? 0)

  const placeholder = {
    message: 'Paste a suspicious SMS, email or message here...',
    url: 'Enter the URL you want to inspect...',
    job: 'Paste the job description or recruitment message here...',
  }[analysisType]

  function formatDate(value) {
    if (!value) return 'Date unavailable'

    const date = new Date(value)

    return Number.isNaN(date.getTime())
      ? 'Date unavailable'
      : date.toLocaleString()
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-symbol">S</div>
          <div>
            <h2>SCAMSHIELD<span> AI</span></h2>
            <small>THREAT INTELLIGENCE</small>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="side-nav">
          <a className="nav-item active" href="#overview">
            <span>◈</span> Overview
          </a>
          <a className="nav-item" href="#scanner">
            <span>⌕</span> Threat Scanner
          </a>
          <a className="nav-item" href="#activity">
            <span>▤</span> Scan History
          </a>
        </nav>

        <div className="sidebar-label module-label">DETECTION MODULES</div>

        <div className="module-nav">
          {modules.map(module => (
            <button
              key={module.id}
              type="button"
              className={`module-link ${analysisType === module.id ? 'selected' : ''}`}
              onClick={() => {
                selectType(module.id)
                document.getElementById('scanner')?.scrollIntoView({
                  behavior: 'smooth',
                })
              }}
            >
              <span className="module-icon">{module.icon}</span>
              <span>{module.name}</span>
              <span className="module-arrow">›</span>
            </button>
          ))}
        </div>

        <div className="sidebar-bottom">
          <div className="shield-mini">⬡</div>
          <p>AI-powered protection</p>
          <small>Securing your digital world.</small>
          <div className="version">SCAMSHIELD AI · v1.0</div>
        </div>
      </aside>

      <main className="main-content" id="overview">
        <header className="topbar">
          <div>
            <div className="breadcrumb">
              SECURITY CENTER <span>/</span> OVERVIEW
            </div>
            <h1>Threat Intelligence Dashboard</h1>
          </div>

          <div className="topbar-right">
            <div className={`connection-pill ${backendStatus}`}>
              <span className="status-dot"></span>
              {backendStatus === 'connected'
                ? 'SYSTEM ONLINE'
                : backendStatus === 'offline'
                  ? 'BACKEND OFFLINE'
                  : 'CONNECTING'}
            </div>
            <div className="top-avatar">AI</div>
          </div>
        </header>

        <section className="hero-panel">
          <div className="hero-grid"></div>

          <div className="hero-content">
            <div className="eyebrow">
              <span className="pulse-dot"></span>
              AI SECURITY OPERATIONS CENTER
            </div>
            <h2>Stay ahead of<br /><span>digital threats.</span></h2>
            <p>
              Intelligent detection. Explainable insights. Safer digital interactions.
            </p>
            <a href="#scanner" className="hero-button">
              LAUNCH THREAT SCANNER <span>↗</span>
            </a>
          </div>

          <div className="hero-orbit" aria-hidden="true">
            <div className="orbit orbit-one"></div>
            <div className="orbit orbit-two"></div>
            <div className="orbit orbit-three"></div>
            <div className="orbit-core"><span>⬡</span><small>AI</small></div>
            <div className="orbit-cross cross-one"></div>
            <div className="orbit-cross cross-two"></div>
          </div>

          <div className="hero-corner">
            THREAT DEFENCE SYSTEM // ACTIVE
          </div>
        </section>

        <section className="metrics-grid">
          <div className="metric-card">
            <div className="metric-top">
              <span>TOTAL ANALYSES</span><span className="metric-icon">⌁</span>
            </div>
            <div className="metric-value">{totalRecords.toLocaleString()}</div>
            <div className="metric-caption">Records stored in database</div>
            <div className="metric-line"><span style={{ width: '68%' }}></span></div>
          </div>

          <div className="metric-card danger-card">
            <div className="metric-top">
              <span>HIGH-RISK RESULTS</span><span className="metric-icon">⚠</span>
            </div>
            <div className="metric-value">{threatCount}</div>
            <div className="metric-caption">Within latest {history.length} records</div>
            <div className="metric-line">
              <span style={{ width: `${history.length ? threatCount / history.length * 100 : 0}%` }}></span>
            </div>
          </div>

          <div className="metric-card safe-card">
            <div className="metric-top">
              <span>SAFE RESULTS</span><span className="metric-icon">✓</span>
            </div>
            <div className="metric-value">{safeCount}</div>
            <div className="metric-caption">Within latest {history.length} records</div>
            <div className="metric-line">
              <span style={{ width: `${history.length ? safeCount / history.length * 100 : 0}%` }}></span>
            </div>
          </div>

          <div className="metric-card medium-card">
            <div className="metric-top">
              <span>MEDIUM-RISK RESULTS</span><span className="metric-icon">◉</span>
            </div>
            <div className="metric-value">{mediumCount}</div>
            <div className="metric-caption">Within latest {history.length} records</div>
            <div className="metric-line">
              <span style={{ width: `${history.length ? mediumCount / history.length * 100 : 0}%` }}></span>
            </div>
          </div>
        </section>

        <section className="dashboard-grid">
          <div className="panel threat-panel">
            <div className="panel-heading">
              <div>
                <div className="section-kicker">INTELLIGENCE OVERVIEW</div>
                <h3>Threat distribution</h3>
              </div>
              <span className="panel-tag">LATEST 10 SCANS</span>
            </div>

            <div className="distribution-content">
              <div
                className="donut-chart"
                style={{
                  background: `conic-gradient(#ff5476 0% ${history.length ? threatCount / history.length * 100 : 0}%, #f3b84b ${history.length ? threatCount / history.length * 100 : 0}% ${history.length ? (threatCount + mediumCount) / history.length * 100 : 0}%, #38d6bd ${history.length ? (threatCount + mediumCount) / history.length * 100 : 0}% 100%)`,
                }}
              >
                <div className="donut-inner">
                  <strong>{history.length}</strong>
                  <span>SCANS</span>
                </div>
              </div>

              <div className="chart-legend">
                <div><i className="legend-dot high"></i><span>High risk</span><strong>{threatCount}</strong></div>
                <div><i className="legend-dot medium"></i><span>Medium risk</span><strong>{mediumCount}</strong></div>
                <div><i className="legend-dot low"></i><span>Low risk</span><strong>{safeCount}</strong></div>
                {!history.length && (
                  <small>Distribution will appear after saved scans are available.</small>
                )}
              </div>
            </div>
          </div>

          <div className="panel coverage-panel">
            <div className="panel-heading">
              <div>
                <div className="section-kicker">PROTECTION LAYERS</div>
                <h3>Detection modules</h3>
              </div>
              <span className="live-label"><i></i> READY</span>
            </div>

            <div className="coverage-list">
              {modules.map(module => (
                <button
                  type="button"
                  className="coverage-row"
                  key={module.id}
                  onClick={() => {
                    selectType(module.id)
                    document.getElementById('scanner')?.scrollIntoView({
                      behavior: 'smooth',
                    })
                  }}
                >
                  <span className="coverage-icon">{module.icon}</span>
                  <span className="coverage-info">
                    <strong>{module.name}</strong>
                    <small>{module.detail}</small>
                  </span>
                  <span className="coverage-arrow">↗</span>
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="language-intelligence panel">
          <div className="language-heading">
            <div>
              <div className="section-kicker">MULTILINGUAL AI CAPABILITY</div>
              <h3>Bilingual Language Intelligence</h3>
              <p>Understand threats in your preferred language.</p>
            </div>
            <div className="language-symbol">文</div>
          </div>

          <div className="language-options">
            <div className="language-card">
              <div className="language-code tamil-code">த</div>
              <div>
                <strong>Tamil Intelligence</strong>
                <small>தமிழில் விளக்கம் மற்றும் பகுப்பாய்வு</small>
              </div>
              <span className="language-active">SUPPORTED</span>
            </div>

            <div className="language-card">
              <div className="language-code english-code">EN</div>
              <div>
                <strong>English Intelligence</strong>
                <small>Threat analysis and AI explanations</small>
              </div>
              <span className="language-active">SUPPORTED</span>
            </div>
          </div>

          <div className="language-footer">
            <span className="language-ai-icon">✧</span>
            <span>AI EXPLANATION ENGINE</span>
            <span className="language-footer-note">
              Language selection available in scanner
            </span>
          </div>
        </section>

        <section className="scanner-section" id="scanner">
          <div className="section-title-row">
            <div>
              <div className="section-kicker">AI-POWERED ANALYSIS ENGINE</div>
              <h2>Threat analysis workspace</h2>
            </div>
            <span className="engine-status"><i></i> ANALYSIS ENGINE</span>
          </div>

          <div className="scanner-layout">
            <div className="panel scanner-panel">
              <div className="scanner-tabs">
                {modules.map(module => (
                  <button
                    type="button"
                    key={module.id}
                    className={analysisType === module.id ? 'active' : ''}
                    onClick={() => selectType(module.id)}
                  >
                    <span>{module.icon}</span> {module.name}
                  </button>
                ))}
              </div>

              <form onSubmit={handleAnalyze}>
                <label className="field-label">
                  {analysisType === 'message'
                    ? 'MESSAGE CONTENT'
                    : analysisType === 'url'
                      ? 'TARGET URL'
                      : 'JOB DESCRIPTION'}
                </label>

                <textarea
                  value={inputValue}
                  onChange={event => setInputValue(event.target.value)}
                  placeholder={placeholder}
                  rows={7}
                />

                <div className="form-options">
                  <label className="select-label">
                    OUTPUT LANGUAGE
                    <select
                      value={language}
                      onChange={event => setLanguage(event.target.value)}
                    >
                      <option>English</option>
                      <option>Tamil</option>
                    </select>
                  </label>

                  <label className="explanation-toggle">
                    <input
                      type="checkbox"
                      checked={includeExplanation}
                      onChange={event => setIncludeExplanation(event.target.checked)}
                    />
                    <span>AI explanation</span>
                  </label>
                </div>

                {error && <div className="error-message">⚠ {error}</div>}

                <button
                  className="analyze-button"
                  type="submit"
                  disabled={loading}
                >
                  {loading
                    ? <><span className="button-spinner"></span> ANALYSING THREAT...</>
                    : <>⌕ INITIATE AI SCAN <span>→</span></>}
                </button>
              </form>
            </div>

            <div className="panel result-panel">
              <div className="panel-heading">
                <div>
                  <div className="section-kicker">INTELLIGENCE REPORT</div>
                  <h3>Analysis output</h3>
                </div>
                <span className="report-icon">⌘</span>
              </div>

              {!result && !loading && (
                <div className="empty-result">
                  <div className="empty-scan-icon">⌕</div>
                  <strong>Awaiting scan input</strong>
                  <p>
                    Submit content to generate an AI-powered security assessment.
                  </p>
                  <div className="empty-line"></div>
                  <small>RESULTS WILL APPEAR HERE</small>
                </div>
              )}

              {loading && (
                <div className="scanning-state">
                  <div className="scan-ring"><span>AI</span></div>
                  <strong>Analysing input...</strong>
                  <p>Running threat detection models</p>
                  <div className="scan-progress"><span></span></div>
                </div>
              )}

              {result && (
                <div className="result-content">
                  <div className={`risk-result ${String(riskLevel).toLowerCase()}`}>
                    <div>
                      <small>OVERALL RISK LEVEL</small>
                      <strong>{String(riskLevel).toUpperCase()}</strong>
                    </div>
                    <div className="risk-score">
                      <strong>{Number.isFinite(riskScore) ? riskScore.toFixed(1) : '0.0'}</strong>
                      <small>/ 100</small>
                    </div>
                  </div>

                  <div className="score-track">
                    <span
                      style={{
                        width: `${Math.max(0, Math.min(100, Number.isFinite(riskScore) ? riskScore : 0))}%`,
                      }}
                    ></span>
                  </div>

                  <div className="result-meta">
                    <span>PROJECT</span>
                    <strong>{typeof result.project === 'string' ? result.project : 'ScamShield AI'}</strong>
                  </div>

                  <div className="result-meta">
                    <span>HIGHEST RISK COMPONENT</span>
                    <strong>
                      {typeof result.highest_risk_component === 'string'
                        ? result.highest_risk_component
                        : 'Not specified'}
                    </strong>
                  </div>

                  {/* Structured AI explanation */}
                  {result.explanation && (
                    <div className="explanation-box">
                      <small>AI SECURITY EXPLANATION</small>

                      {typeof result.explanation === 'string' ? (
                        <p>{result.explanation}</p>
                      ) : (
                        <div className="structured-explanation">
                          {Object.entries(result.explanation).map(([key, value]) => (
                            <div className="explanation-section" key={key}>
                              <strong>{formatHeading(key)}</strong>
                              <ExplanationValue value={value} />
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {result.disclaimer && (
                    <div className="disclaimer">
                      <ExplanationValue value={result.disclaimer} />
                    </div>
                  )}

                  <details className="raw-details">
                    <summary>View technical response</summary>
                    <pre>{JSON.stringify(result, null, 2)}</pre>
                  </details>
                </div>
              )}
            </div>
          </div>
        </section>

        <section className="panel activity-panel" id="activity">
          <div className="panel-heading">
            <div>
              <div className="section-kicker">DATABASE INTELLIGENCE</div>
              <h3>Recent threat activity</h3>
            </div>
            <span className="panel-tag">{totalRecords} TOTAL RECORDS</span>
          </div>

          {history.length === 0 ? (
            <div className="empty-history">
              No saved scan records found. Your analysis history will appear here.
            </div>
          ) : (
            <div className="activity-table-wrap">
              <table className="activity-table">
                <thead>
                  <tr>
                    <th>ANALYSIS ID</th>
                    <th>RISK LEVEL</th>
                    <th>RISK SCORE</th>
                    <th>DATE & TIME</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((item, index) => {
                    const level = item.result?.overall_risk_level || 'Unknown'
                    const score = Number(item.result?.overall_risk_score ?? 0)

                    return (
                      <tr key={item.analysis_id || index}>
                        <td className="id-cell">{item.analysis_id || '—'}</td>
                        <td>
                          <span className={`risk-badge ${String(level).toLowerCase()}`}>
                            {String(level)}
                          </span>
                        </td>
                        <td>{Number.isFinite(score) ? score.toFixed(1) : '0.0'} / 100</td>
                        <td>{formatDate(item.created_at)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <footer className="footer">
          <span>SCAMSHIELD AI <i>·</i> INTELLIGENT CYBER DEFENCE</span>
          <span>POWERED BY MACHINE LEARNING & AI</span>
        </footer>
      </main>
    </div>
  )
}

export default App
