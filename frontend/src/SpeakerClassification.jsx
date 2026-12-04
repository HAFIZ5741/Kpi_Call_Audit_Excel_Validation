import { useEffect, useState } from 'react'
import { timestamp } from './Transcription'
import './SpeakerClassification.css'

const text = value => typeof value === 'string' && value.length ? value : 'Not available'
const numeric = value => typeof value === 'number' && Number.isFinite(value) && value >= 0
const count = value => numeric(value) ? value : '—'
const records = value => Array.isArray(value) ? value.filter(row => row && typeof row === 'object' && !Array.isArray(row)) : []
const strings = value => Array.isArray(value) ? value.filter(item => typeof item === 'string' && item.length) : []

export function adaptClassification(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw Error('The saved classification has an invalid format.')
  // Use the saved role-enriched turns without rewriting or reordering them.
  return {
    recording_id: data.recording_id, source_file: data.source_file, duration: data.duration,
    classification_model: data.classification_model, classification_timestamp: data.classification_timestamp,
    classification_status: data.classification_status, processing_status: data.processing_status,
    classification_summary: data.classification_summary, requires_manual_review: data.requires_manual_review,
    review_reasons: strings(data.review_reasons), speaker_roles: records(data.speaker_roles),
    speaker_stats: records(data.speaker_stats), segments: records(data.segments),
  }
}

function Role({ value }) {
  const tone = value === 'RM' ? 'rm' : value === 'CUSTOMER' ? 'customer' : 'unknown'
  return <span className={`role-label role-${tone}`}>{text(value)}</span>
}

function reportTimestamp(value) {
  if (!numeric(value)) return '—'
  const seconds = value % 60
  // Match the TXT writer's two-decimal, ties-to-even formatting.
  const scaled = seconds * 100
  const exactTie = Number.isInteger(seconds * 8) && scaled % 1 === 0.5
  const rounded = exactTie && Math.floor(scaled) % 2 === 0 ? Math.floor(scaled) / 100 : seconds
  return `${String(Math.floor(value / 60)).padStart(2, '0')}:${rounded.toFixed(2).padStart(5, '0')}`
}

export function roleTurnParts(segment, assignments) {
  const ids = Array.isArray(segment.speaker_ids) ? segment.speaker_ids : []
  const speaker = ids.length > 1 ? ids.join(' + ') : segment.speaker_id ?? 'Not available'
  // Segment-level UNKNOWN must remain UNKNOWN, especially during overlapping speech.
  const role = segment.speaker_role || assignments.find(s => s.speaker_id === segment.speaker_id)?.role || 'UNKNOWN'
  const tags = `${segment.is_overlapping ? ' [OVERLAP]' : ''}${segment.status && segment.status !== 'SUCCESS' ? ` [${segment.status}]` : ''}`
  return { time: `[${reportTimestamp(segment.start)} -> ${reportTimestamp(segment.end)}]`, speaker: `[${speaker}]`, role, tags, text: typeof segment.text === 'string' ? segment.text : '' }
}

export function formatRoleTurn(segment, assignments) {
  const line = roleTurnParts(segment, assignments)
  return `${line.time} ${line.speaker} (${line.role})${line.tags}: ${line.text}`
}

function RoleConversation({ data }) {
  return <section className="panel classification-section role-conversation" aria-labelledby="role-conversation-title">
    <h2 id="role-conversation-title">Conversation Transcript</h2>
    <div className="role-legend">{data.speaker_roles.map((speaker, i) => <span key={i}>{text(speaker.speaker_id)} — <Role value={speaker.role}/></span>)}</div>
    {data.segments.length ? <div className="role-conversation-scroll" tabIndex={0} role="region" aria-label="Full role-enriched conversation transcript">
      {data.segments.map((segment, i) => {
        const line = roleTurnParts(segment, data.speaker_roles)
        return <div className="role-transcript-line" key={i}><span className="role-timestamp">{line.time}</span>{' '}<span className="role-speaker">{line.speaker}</span>{' '}<span className={`role-inline role-${line.role === 'RM' ? 'rm' : line.role === 'CUSTOMER' ? 'customer' : 'unknown'}`}>({line.role})</span>{line.tags}{': '}<span>{line.text}</span></div>
      })}
    </div> : <p>No role-enriched transcript segments are available.</p>}
  </section>
}

export function ClassificationResult({ data, job }) {
  return <>
    <section className="panel transcript-header" aria-label="Recording information">
      <div className="sectionhead"><h2>{text(job?.name || data.source_file)}</h2><span className="badge">{data.classification_status || 'Results available'}</span></div>
      <dl><div><dt>Recording ID</dt><dd>{text(data.recording_id || job?.id)}</dd></div><div><dt>Duration</dt><dd>{timestamp(data.duration, false)}</dd></div></dl>
    </section>
    <RoleConversation data={data}/>
    {data.speaker_stats.length > 0 && <section className="panel classification-section" aria-labelledby="classification-statistics"><h2 id="classification-statistics">Speaker Statistics</h2><p>Percentages use the backend’s share of total recording duration.</p><div className="stats-scroll"><table className="transcript-table"><thead><tr>{['Speaker ID', 'Assigned role', 'Turns', 'Words', 'Speaking time', 'Percentage'].map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead><tbody>{data.speaker_stats.map((speaker, i) => <tr key={i}><td>{text(speaker.speaker_id)}</td><td><Role value={speaker.role}/></td><td>{count(speaker.total_segments)}</td><td>{count(speaker.total_words)}</td><td>{numeric(speaker.total_talk_time_seconds) ? `${speaker.total_talk_time_seconds.toFixed(2)} sec` : '—'}</td><td>{numeric(speaker.talk_time_percentage) ? `${speaker.talk_time_percentage.toFixed(1)}%` : '—'}</td></tr>)}</tbody></table></div></section>}
  </>
}

export function ClassificationUnavailable({ job, jobId }) {
  const pending = job && ['Queued', 'Processing'].includes(job.status)
  return <section className="panel classification-section"><h2>{text(job?.name)}</h2><p>Recording ID: {jobId}</p><p role="status">{pending ? `Recording ${job.status.toLowerCase()}. Speaker classification results will appear automatically when saved.` : job?.status === 'Failed' ? 'No saved speaker classification is available. Recording processing failed.' : 'Speaker classification results are not available for this recording.'}</p></section>
}

export default function SpeakerClassification({ jobId, job }) {
  const [state, setState] = useState({ loading: true })
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let active = true, timer
    const controller = new AbortController()
    setState({ loading: true })
    async function load() {
      try {
        const response = await fetch(`/api/audits/${encodeURIComponent(jobId)}/files/roles.json`, { signal: controller.signal, cache: 'no-store' })
        if (response.status === 404) {
          if (active) setState({ missing: true })
        } else {
          if (!response.ok) throw Error('Unable to load speaker classification. Check the backend connection and retry.')
          const data = adaptClassification(await response.json())
          if (data.recording_id && data.recording_id !== jobId) throw Error('The saved classification does not match this recording.')
          if (active) setState({ data })
          return
        }
      } catch (error) {
        if (active) setState({ error: error.message })
      }
      if (active && (!job || ['Queued', 'Processing'].includes(job.status))) timer = setTimeout(load, 3000)
    }
    load()
    return () => { active = false; controller.abort(); clearTimeout(timer) }
  }, [jobId, job?.status, retry])
  return <div className="classification-page"><a href={'#' + encodeURIComponent('audit/' + jobId)}>Back to recording</a><h1>Speaker Classification</h1>
    {state.loading && <p role="status">Loading speaker classification…</p>}
    {state.error && <p className="alert" role="alert">{state.error}</p>}
    {state.missing && <ClassificationUnavailable job={job} jobId={jobId}/>}
    {(state.missing || state.error) && <button className="classification-retry" onClick={() => setRetry(n => n + 1)}>Retry loading results</button>}
    {state.data && <ClassificationResult data={state.data} job={job}/>}
  </div>
}
