import { useEffect, useRef, useState } from 'react'

const classificationSteps = [
  'Upload .xlsx workbook',
  'Validate kpi_ai_justification column',
  'Load 5 active M5 KPI policies',
  'Classify each row with local LLM',
  'Download classified Excel output',
]

export default function ExcelClassification({ connection }) {
  const [jobs, setJobs] = useState([])
  const [file, setFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [activeJobId, setActiveJobId] = useState(null)
  const inputRef = useRef(null)

  useEffect(() => {
    let active = true
    let timer

    async function loadJobs() {
      try {
        const res = await fetch('/api/kpi-classification')
        if (!res.ok) throw new Error()
        const data = await res.json()
        if (active) {
          setJobs(data)
        }
      } catch {
        // Connection banner is handled by App shell.
      }
      if (active) timer = setTimeout(loadJobs, 2500)
    }

    loadJobs()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [])

  function choose(selected) {
    if (!selected) return
    if (!selected.name.toLowerCase().endsWith('.xlsx') || !selected.size || selected.size > 50 * 1024 * 1024) {
      setError('Choose a nonempty Excel (.xlsx) file up to 50 MB.')
      setFile(null)
      return
    }
    setError('')
    setFile(selected)
  }

  async function submit() {
    if (!file || busy) return
    setBusy(true)
    setError('')
    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await fetch('/api/kpi-classification/upload', {
        method: 'POST',
        body: formData,
      })
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}))
        throw new Error(errBody.detail || 'Upload failed. Check the Excel file and backend connection.')
      }
      const created = await res.json()
      setJobs(prev => [created, ...prev.filter(j => j.id !== created.id)])
      setActiveJobId(created.id)
      setFile(null)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const activeJob = jobs.find(j => j.id === activeJobId) || jobs[0] || null

  return (
    <>
      <div className="eyebrow">M5 KPI CLASSIFICATION</div>
      <h1>Excel Justification Classifier</h1>
      <p>
        Upload an Excel (.xlsx) file containing a <code>kpi_ai_justification</code> column to classify rows
        against the 5 active M5 KPI policies using the local LLM.
      </p>

      <div className="columns">
        <section className="panel">
          <div className="eyebrow">INPUT WORKBOOK</div>
          <h2>Upload Excel file</h2>
          <p>Select a .xlsx file with a <code>kpi_ai_justification</code> column.</p>
          <button
            type="button"
            disabled={busy}
            className="drop"
            onClick={() => inputRef.current.click()}
            onDragOver={e => e.preventDefault()}
            onDrop={e => {
              e.preventDefault()
              if (!busy) choose(e.dataTransfer.files[0])
            }}
          >
            <strong>{file ? file.name : 'Drop your .xlsx file here'}</strong>
            <span>{file ? 'Ready to upload. Click to change file.' : 'or browse files'}</span>
            <small>XLSX · Up to 50 MB · Requires kpi_ai_justification column</small>
          </button>
          <input
            hidden
            type="file"
            ref={inputRef}
            accept=".xlsx"
            onChange={e => {
              choose(e.target.files[0])
              e.target.value = ''
            }}
          />
          {error && <p role="alert" className="alert">{error}</p>}
          <button
            type="button"
            className="primary"
            disabled={!file || busy || connection !== 'Connected'}
            onClick={submit}
          >
            {busy ? 'Uploading…' : 'Classify Excel'}
          </button>
        </section>

        <section className="panel">
          <div className="eyebrow">PIPELINE</div>
          <h2>Excel classification flow</h2>
          <ol className="pipeline">
            {classificationSteps.map((step, i) => (
              <li key={step}>
                <span>{i + 1}</span>
                {step}
              </li>
            ))}
          </ol>
        </section>
      </div>

      {activeJob && (
        <section className="panel history">
          <div className="sectionhead">
            <div>
              <div className="eyebrow">CURRENT RUN</div>
              <h2>{activeJob.filename}</h2>
              <small>
                Total rows: {activeJob.total_rows} · Processed: {activeJob.processed_rows}/{activeJob.total_rows}
                {activeJob.review_required_count > 0 ? ` · Manual review flagged: ${activeJob.review_required_count}` : ''}
              </small>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <span className={'badge ' + String(activeJob.status || '').toLowerCase()}>
                {activeJob.status}
              </span>
              {activeJob.status === 'Complete' && (
                <a className="download" href={activeJob.download_url}>
                  Download classified Excel ↓
                </a>
              )}
            </div>
          </div>
          {activeJob.error && <p role="alert" className="alert" style={{ marginTop: '12px' }}>{activeJob.error}</p>}
        </section>
      )}

      <section className="panel history">
        <div className="sectionhead">
          <h2>Classification history</h2>
        </div>
        {jobs.length ? (
          <div className="rows">
            {jobs.map(job => (
              <div className="row" key={job.id}>
                <div className="record">
                  {job.filename}
                  <small>
                    {job.total_rows} rows · {job.processed_rows}/{job.total_rows} processed ·{' '}
                    {new Date(job.created).toLocaleString()}
                  </small>
                </div>
                <span className={'badge ' + String(job.status || '').toLowerCase()}>{job.status}</span>
                {job.status === 'Complete' && (
                  <a className="download" href={job.download_url}>
                    Download Excel ↓
                  </a>
                )}
              </div>
            ))}
          </div>
        ) : (
          <div className="empty">
            <strong>No Excel classifications yet</strong>
            <small>Upload a .xlsx file above to classify KPI justifications.</small>
          </div>
        )}
      </section>
    </>
  )
}
