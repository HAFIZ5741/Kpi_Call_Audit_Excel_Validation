import { useEffect, useRef, useState } from 'react'
import './App.css'
import Architecture from './Architecture'
import RecordingDetails from './RecordingDetails'
import Evidence from './Evidence'
import Transcription from './Transcription'
import SpeakerClassification from './SpeakerClassification'
import CallReview from './CallReview'
import ExcelClassification from './ExcelClassification'

const icons = {
  Architecture: 'M8 3h8v5H8z M12 8v5 M5 16v-3h14v3 M2 16h6v5H2z M16 16h6v5h-6z',
  Overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  Recordings: 'M3 10v4 M7 6v12 M12 3v18 M17 7v10 M21 10v4',
  Reports: 'M5 3h9l5 5v13H5z M14 3v6h5 M8 13h8 M8 17h6',
  'Excel KPIs': 'M4 4h16v16H4z M4 10h16 M10 4v16',
  upload: 'M12 16V3 M7 8l5-5 5 5 M4 15v5h16v-5',
  time: 'M12 3a9 9 0 1 0 .01 0 M12 7v5l3 2',
  review: 'M12 3l9 16H3z M12 9v4 M12 16v.5',
  arrow: 'M4 12h15 M14 7l5 5-5 5',
}
function Icon({ name, size = 18 }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={icons[name]} /></svg>
}
const audioExtensions = ['.wav', '.mp3', '.mpeg', '.m4a', '.flac', '.ogg']
const formatLabel = audioExtensions.map(ext => ext.slice(1).toUpperCase()).join(', ')
const stages = ['Prepare audio', 'Diarization & speech-to-text', 'Classify speaker roles', 'Validate KPIs', 'Generate Excel report']
const pages = ['Overview', 'Recordings', 'Reports', 'Excel KPIs', 'Architecture']
const readRoute = () => decodeURIComponent(location.hash.slice(1)) || 'Overview'
const link = page => '#' + encodeURIComponent(page)
export function Badge({ job }) {
  const complete = job.status === 'Complete'
  const label = complete ? job.assessment_summary || 'Assessment unavailable' : job.status
  const tone = complete ? job.assessment_status || 'INCOMPLETE' : job.status
  return <span className={'badge ' + tone.toLowerCase()}>{label}</span>
}
function Wave() {
  return <div className="wave" aria-hidden="true">{Array.from({length: 96}, (_, i) => <i key={i} style={{height: (5 + 74 * Math.abs(Math.sin(i*.083)*Math.cos(i*.137)) * (.35+.65*Math.abs(Math.sin(i*1.7))))+'%'}} />)}</div>
}
function App() {
  const [route, setRoute] = useState(readRoute)
  const [jobs, setJobs] = useState([])
  const [connection, setConnection] = useState('Connecting')
  const [search, setSearch] = useState('')
  const [file, setFile] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const input = useRef(null)
  const submitting = useRef(false)
  useEffect(() => {
    const change = () => {setRoute(readRoute()); setSearch('')}
    window.addEventListener('hashchange', change)
    let active = true, timer
    async function poll() {
      try {
        const response = await fetch('/api/audits')
        if (!response.ok) throw Error()
        const data = await response.json()
        if (active) {setJobs(data); setConnection('Connected')}
      } catch { if (active) setConnection('Offline') }
      if (active) timer = setTimeout(poll, 3000)
    }
    poll()
    return () => {active = false; clearTimeout(timer); window.removeEventListener('hashchange', change)}
  }, [])
  const transcriptId = route.startsWith('transcription/') ? route.slice('transcription/'.length) : null
  const classificationId = route.startsWith('classification/') ? route.slice('classification/'.length) : null
  const reviewId = route.startsWith('review/') ? route.slice('review/'.length) : null
  const evidenceRoute = route.startsWith('evidence/') ? route.split('/') : null
  const detail = jobs.find(j => route === 'audit/' + j.id || transcriptId === j.id || classificationId === j.id || reviewId === j.id || evidenceRoute?.[1] === j.id)
  const tab = pages.includes(route) ? route : 'Recordings'
  const ready = jobs.filter(j => j.status === 'Complete')
  const queue = jobs.filter(j => ['Queued','Processing'].includes(j.status))
  function choose(selected) {
    if (!selected) return
    if (!audioExtensions.some(ext => selected.name.toLowerCase().endsWith(ext)) || !selected.size || selected.size > 100*1024*1024) {
      setError(`Choose a nonempty audio file up to 100 MB (${formatLabel}).`); setFile(null); return
    }
    setError(''); setFile(selected)
  }
  async function submit() {
    if (!file || submitting.current) return
    submitting.current = true; setBusy(true); setError('')
    try {
      const res = await fetch('/api/audits?filename='+encodeURIComponent(file.name), {method:'POST', headers:{'Content-Type':'application/octet-stream'}, body:file})
      if (!res.ok) throw Error((await res.json().catch(()=>({}))).detail || 'Upload failed. Check the backend connection.')
      const job = await res.json()
      setJobs(old => [job,...old.filter(j=>j.id!==job.id)]); setFile(null); location.hash = link('audit/'+job.id)
    } catch(e) {setError(e.message)} finally {submitting.current = false; setBusy(false)}
  }
  const report = j => <a className="download" href={'/api/audits/'+j.id+'/report'}>Download Excel ↓</a>
  function table(rows, isReports=false) {
    return rows.length ? <div className="rows">{rows.map(j=><div className="row" key={j.id}><span className="file-icon"><Icon name={isReports?'Reports':'Recordings'}/></span><a className="record" href={link('audit/'+j.id)}>{j.name}<small>{new Date(j.created).toLocaleString()}</small></a><Badge job={j}/>{isReports && report(j)}</div>)}</div> :
      <div className="empty"><Icon name={isReports?'Reports':'Recordings'} size={26}/><strong>{search?'No matching recordings':isReports?'No reports yet':'No recordings yet'}</strong><small>{search?'Try a different filename.':isReports?'Completed audits will have a downloadable Excel workbook.':'Upload a call recording to start your first audit.'}</small></div>
  }
  return <div className="shell">
    <aside><a className="brand" href="#Overview"><span><Icon name="Recordings" size={23}/></span>Call Ledger</a><div className="nav-label">WORKSPACE</div><nav>{pages.map(p=><a key={p} href={link(p)} aria-current={p===tab?'page':undefined}><Icon name={p}/>{p}</a>)}</nav><div className="side-foot"><span className="avatar">CL</span><div>Audit workspace<small>Local deployment</small></div></div></aside>
    <main><header><div>Workspace <span>/</span> <b>{tab}</b></div><span className={'connection '+connection}><i/>{connection}</span></header>
    <div className="content">{connection==='Offline' && <p className="alert" role="alert">Backend offline. Start the FastAPI server to sync recordings and reports.</p>}
    {reviewId ? <CallReview key={reviewId} id={reviewId} job={detail}/> : evidenceRoute ? <Evidence key={evidenceRoute[1]} id={evidenceRoute[1]} selected={evidenceRoute[2]} job={detail}/> : classificationId ? <SpeakerClassification key={classificationId} jobId={classificationId} job={detail}/> : transcriptId ? <Transcription key={transcriptId} jobId={transcriptId} job={detail}/> : route==='Excel KPIs' ? <ExcelClassification connection={connection}/> : route==='Architecture' ? <Architecture/> : route==='Overview' ? <>
      <div className="hero"><div className="eyebrow">CALL INTELLIGENCE</div><h1>HDFC Call Audit Overview</h1><p>Manage call recordings, monitor audits, and review findings.</p><Wave/></div>
      <div className="metrics">{[['Recordings','Total recordings',jobs.length],['time','In progress',queue.length],['review','Needs review',ready.filter(j=>j.manual_review_required).length],['Reports','Excel reports',ready.length]].map(([icon,label,num])=><div className="metric" key={label}><div><Icon name={icon}/>{label}</div><strong>{connection==='Connecting'?'—':num}</strong></div>)}</div>
      <div className="columns"><section className="panel"><div className="eyebrow">INTAKE</div><h2>Upload recording</h2><p>Choose a recording, then click Start audit to upload it.</p>
        <button disabled={busy} className="drop" onClick={()=>input.current.click()} onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault(); if(!busy)choose(e.dataTransfer.files[0])}}><span className="upload-icon"><Icon name="upload" size={24}/></span><strong>{file?file.name:'Drop your audio file here'}</strong><span>{file?'Ready to upload. Click to change recording.':'or browse files'}</span><small>{formatLabel} · Up to 100 MB</small></button>
        <input hidden type="file" ref={input} accept={audioExtensions.join(',')} onChange={e=>{choose(e.target.files[0]); e.target.value=''}}/>{error && <p role="alert" className="alert">{error}</p>}
        <button className="primary" disabled={!file||busy||connection!=='Connected'} onClick={submit}>{busy?'Uploading…':'Start audit'} <Icon name="arrow"/></button>
      </section><section className="panel"><div className="eyebrow">WORKFLOW</div><h2>Audit pipeline</h2><ol className="pipeline">{stages.map((s,i)=><li key={s}><span>{i+1}</span>{s}</li>)}</ol></section></div>
      <section className="panel history"><div className="sectionhead"><h2>Recent recordings</h2><a href="#Recordings">View all →</a></div>{table(jobs.slice(0,5))}</section>
    </> : route.startsWith('audit/') ? (detail ? <RecordingDetails key={detail.id} job={detail}/> : <p>{connection==='Connected'?'Recording unavailable.':'Loading recording?'}</p>) :
      <><div className="eyebrow">AUDIT WORKSPACE</div><h1>{tab}</h1><p>{tab==='Reports'?'Download Excel violation reports for completed audits.':'Find a recording and inspect its audit progress.'}</p><section className="panel history"><div className="sectionhead"><h2>{tab==='Reports'?'Report library':'Recording library'}</h2>{tab==='Reports' && <a className="download" href="/api/audits/reports/all">Download all calls (Excel)</a>}<input aria-label="Search by filename" placeholder="Search by filename" value={search} onChange={e=>setSearch(e.target.value)}/></div>{table((tab==='Reports'?ready:jobs).filter(j=>j.name.toLowerCase().includes(search.toLowerCase())),tab==='Reports')}</section></>}
    </div></main></div>
}
export default App
