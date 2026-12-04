import { useEffect, useState } from 'react'
import './Transcription.css'

const number = value => typeof value === 'number' && Number.isFinite(value) && value >= 0
export function timestamp(value, precise = true) {
  if (!number(value)) return '—'
  const ticks = Math.round(value * (precise ? 100 : 1))
  const seconds = precise ? Math.floor(ticks / 100) : ticks
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}${precise ? '.' + String(ticks % 100).padStart(2, '0') : ''}`
}
const count = value => number(value) ? value : '—'
const seconds = value => number(value) ? `${value.toFixed(2)} sec` : '—'
const date = value => value && !Number.isNaN(new Date(value).getTime()) ? new Date(value).toLocaleString() : 'Not available'
const records = value => Array.isArray(value) ? value.filter(item => item && typeof item === 'object') : []
export function adaptTranscript(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw Error('The saved transcript has an invalid format.')
  return { ...data, segments: records(data.segments), speaker_stats: records(data.speaker_stats) }
}
function Speaker({ id, speakers }) {
  const index = speakers.indexOf(id)
  return <span className={`speaker-label speaker-${index < 0 ? 0 : index % 4}`}>{id || 'Speaker unavailable'}</span>
}

export function TranscriptResult({ data, job }) {
  const speakers = [...new Set([...data.speaker_stats.map(s => s.speaker_id), ...data.segments.flatMap(s => s.speaker_ids?.length ? s.speaker_ids : [s.speaker_id])].filter(Boolean))]
  const status = { SUCCESS: 'Completed', PARTIAL: 'Partially completed', FAILED: 'Failed' }[data.status] || data.status || 'Status unavailable'
  return <>
    <section className="panel transcript-header" aria-label="Recording details">
      <div className="sectionhead"><h2>{job?.name || data.source_file || 'Recording'}</h2><span className={`badge ${data.status === 'SUCCESS' ? 'complete' : data.status === 'FAILED' ? 'failed' : 'incomplete'}`}>{status}</span></div>
      <dl><div><dt>Recording ID</dt><dd>{data.recording_id || job?.id || '—'}</dd></div><div><dt>Duration</dt><dd>{timestamp(data.duration, false)}</dd></div><div><dt>Processing date/time</dt><dd>{date(data.created_at)}</dd></div></dl>
    </section>
    <div className="transcript-metrics" aria-label="Processing summary">
      {[
        ['Duration', timestamp(data.duration, false)], ['Speakers detected', count(data.num_speakers_detected)],
        ['Total turns', count(data.total_turns_extracted)], ['Successful segments', count(data.successful_transcriptions)],
        ['Overlapping segments', count(data.overlapping_segments_count)], ['Processing time', seconds(data.processing_time_seconds)],
      ].map(([label, value]) => <div className="metric" key={label}><div>{label}</div><strong>{value}</strong></div>)}
    </div>
    <p className="transcript-meta">Empty segments: {count(data.empty_transcriptions)} · Failed segments: {count(data.failed_transcriptions)} · Overlapping pairs: {count(data.overlapping_pairs_count)}<br/>Transcription scope: {data.transcription_scope || 'Not available'}</p>
    {data.status !== 'SUCCESS' && <p className="alert" role="status">This transcription is incomplete. Available segments are shown below; empty or failed segments may leave gaps.</p>}
    <section className="panel transcript-section" aria-labelledby="conversation-title">
      <h2 id="conversation-title">Conversation Transcript</h2>
      {data.segments.length ? <div className="transcript-scroll" tabIndex={0} role="region" aria-label="Conversation transcript table"><table className="transcript-table"><thead><tr><th scope="col">Segment ID</th><th scope="col">Start – End</th><th scope="col">Speaker</th><th scope="col">Transcript</th></tr></thead><tbody>
        {data.segments.map((s, index) => <tr key={index}>
          <td>{s.segment_id ?? '—'}</td><td className="segment-time">{timestamp(s.start)} – {timestamp(s.end)}</td>
          <td><div className="speaker-labels">{(Array.isArray(s.speaker_ids) && s.speaker_ids.length ? s.speaker_ids : [s.speaker_id]).map((id, i) => <Speaker key={i} id={id} speakers={speakers}/>)}</div>{s.is_overlapping && <span className="segment-note">Overlapping speech</span>}</td>
          <td className="transcript-text"><span dir="auto">{typeof s.text === 'string' ? s.text : ''}</span>{!s.text && <span className="segment-note">{s.status === 'FAILED' ? 'Transcription failed' : 'No transcript text available'}</span>}{s.status === 'FAILED' && s.text && <span className="segment-note">Transcription failed</span>}{typeof s.error_details === 'string' && s.error_details && <span className="segment-note">{s.error_details}</span>}</td>
        </tr>)}
      </tbody></table></div> : <p>No transcript segments are available yet.</p>}
    </section>
    <section className="panel transcript-section" aria-labelledby="speakers-title"><h2 id="speakers-title">Speaker Statistics</h2><p>Speaking percentages are the backend’s share of total recording duration.</p>
      {data.speaker_stats.length ? <div className="stats-scroll"><table className="transcript-table"><thead><tr>{['Speaker', 'Turns', 'Words', 'Speaking time', 'Percentage'].map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead><tbody>{data.speaker_stats.map((s, i) => <tr key={i}><td><Speaker id={s.speaker_id} speakers={speakers}/></td><td>{count(s.total_segments)}</td><td>{count(s.total_words)}</td><td>{seconds(s.total_talk_time_seconds)}</td><td>{number(s.talk_time_percentage) ? `${s.talk_time_percentage.toFixed(1)}%` : '—'}</td></tr>)}</tbody></table></div> : <p>Speaker statistics are not available.</p>}
    </section>
  </>
}

export default function Transcription({ jobId, job }) {
  const [state, setState] = useState({ loading: true })
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let active = true, timer
    const controller = new AbortController()
    setState({ loading: true })
    async function load() {
      try {
        const response = await fetch(`/api/audits/${encodeURIComponent(jobId)}/files/transcript.json`, { signal: controller.signal, cache: 'no-store' })
        if (response.status === 404) {
          if (active) setState({ missing: true })
        } else {
          if (!response.ok) throw Error('Unable to load the transcript. Check the backend connection and retry.')
          const data = adaptTranscript(await response.json())
          if (data.recording_id && data.recording_id !== jobId) throw Error('The saved transcript does not match this recording.')
          if (active) setState({ data })
          if (data.status === 'SUCCESS') return
        }
      } catch (error) {
        if (active) setState({ error: error.message })
      }
      if (active && (!job || ['Queued', 'Processing'].includes(job.status))) timer = setTimeout(load, 3000)
    }
    load()
    return () => { active = false; controller.abort(); clearTimeout(timer) }
  }, [jobId, job?.status, retry])
  return <div className="transcription-page">
    <a href={'#' + encodeURIComponent('audit/' + jobId)}>Back to recording</a>
    <h1>Diarization &amp; Transcription</h1>
    {state.loading && <p role="status">Loading transcription…</p>}
    {state.error && <div className="alert" role="alert">{state.error} <button onClick={() => setRetry(n => n + 1)}>Retry</button></div>}
    {state.missing && <section className="panel"><h2>{job?.name || 'Recording'}</h2><p>Recording ID: {jobId}</p><p role="status">{job?.status === 'Failed' ? 'Diarization and transcription results are unavailable. Recording processing failed.' : job && ['Queued', 'Processing'].includes(job.status) ? `Recording ${job.status.toLowerCase()}. The transcript will appear automatically when it is saved.` : 'No saved transcription is available for this recording.'}</p><button onClick={() => setRetry(n => n + 1)}>Refresh results</button></section>}
    {state.data && <TranscriptResult data={state.data} job={job}/>}
  </div>
}
