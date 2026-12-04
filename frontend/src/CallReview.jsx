import { useRef, useState } from 'react'
import { exactTime, label, resolveCitation, rows, useAuditArtifacts, verdict } from './auditData'
import { ExplanationText } from './Evidence'
import { timestamp } from './Transcription'
import './CallReview.css'

const validTime = value => typeof value === 'number' && Number.isFinite(value) && value >= 0
const title = value => label(value).toLowerCase().replace(/\b\w/g, letter => letter.toUpperCase())
const speakerName = role => role === 'RM' ? 'RM' : role === 'CUSTOMER' ? 'Customer' : 'Unknown Speaker'
const tone = value => value === 'CONFIRMED_VIOLATION' ? 'violation' : value === 'COMPLIANT' ? 'compliant' : value === 'INSUFFICIENT_EVIDENCE' || value === 'REVIEW_REQUIRED' ? 'review' : 'neutral'

function highlight(text, query) {
  if (!query || typeof text !== 'string') return text
  const lower = text.toLocaleLowerCase()
  const needle = query.toLocaleLowerCase()
  const pieces = []
  let cursor = 0
  while (needle && cursor < text.length) {
    const index = lower.indexOf(needle, cursor)
    if (index < 0) break
    pieces.push(text.slice(cursor, index), <mark key={index}>{text.slice(index, index + query.length)}</mark>)
    cursor = index + query.length
  }
  pieces.push(text.slice(cursor))
  return pieces
}

function Citation({ citation, index, counter, transcript, roles, id, onSelect }) {
  const { turns } = resolveCitation(citation, transcript, roles, id)
  const sourceId = citation.resolved_source_segment_id ?? citation.segment_id
  const sources = turns.length ? turns : citation.source_transcript_text || citation.verified_source_quote ? [{
    segment_id: sourceId,
    start: citation.source_start_time ?? citation.start_time,
    end: citation.source_end_time ?? citation.end_time,
    text: citation.source_transcript_text || citation.verified_source_quote,
    speaker_id: citation.source_speaker_id ?? citation.speaker_id,
    classified_role: citation.source_speaker_role ?? citation.speaker_role,
  }] : []
  return <article className="review-citation">
    <h4>{counter ? 'Counter-evidence' : 'Evidence'} {index + 1}</h4>
    {citation.evidence_explanation && <div className="review-evidence-why"><strong>Why this evidence matters</strong><p dir="auto">{citation.evidence_explanation}</p></div>}
    {sources.length ? sources.map((source, sourceIndex) => {
      const primary = source.segment_id === sourceId
      const start = primary ? citation.source_start_time ?? citation.start_time ?? source.start : source.start
      const end = primary ? citation.source_end_time ?? citation.end_time ?? source.end : source.end
      const speaker = source.speaker_ids?.length > 1 ? source.speaker_ids.join(' + ') : source.speaker_id
      const canNavigate = rows(transcript?.segments).some(turn =>
        (source.segment_id != null && turn.segment_id === source.segment_id) ||
        (validTime(start) && validTime(turn.start) && Math.abs(turn.start - start) < 0.02))
      return <div className="review-source" key={`${source.segment_id ?? 'source'}-${sourceIndex}`}>
        <div className="review-source-label">Source conversation</div>
        <button type="button" className="review-source-link" disabled={!canNavigate} onClick={() => onSelect(source.segment_id, start)} title={canNavigate ? 'Show this turn in the conversation transcript' : undefined}>
          {exactTime(start)} – {exactTime(end)}{speaker && ` · ${speaker}`}{source.classified_role && ` (${speakerName(source.classified_role)})`}
        </button>
        {source.text ? <blockquote dir="auto">{source.text}</blockquote> : <p>Source transcript text is unavailable.</p>}
        {primary && citation.verified_source_quote && source.text && citation.verified_source_quote !== source.text && <p className="review-quoted-excerpt" dir="auto">Cited excerpt: <strong>{citation.verified_source_quote}</strong></p>}
      </div>
    }) : <p>Source conversation is unavailable for this evidence item.</p>}
  </article>
}

export function CallReviewContent({ id, job, state }) {
  const [query, setQuery] = useState('')
  const [activeMatch, setActiveMatch] = useState(0)
  const [selectedSegment, setSelectedSegment] = useState(null)
  const turnRefs = useRef(new Map())
  const transcriptPanel = useRef(null)

  const transcript = state.transcript
  const roles = state.roles
  const roleSegments = rows(roles?.segments)
  const baseSegments = rows(transcript?.segments)
  const segments = baseSegments.length ? baseSegments : roleSegments
  const assignments = new Map(rows(roles?.speaker_roles).map(item => [item.speaker_id, item.role]))
  const enriched = new Map(roleSegments.map(item => [String(item.segment_id), item]))
  const kpiRows = rows(state.kpi?.kpi_results).filter(item => item.processing_status !== 'PROCESSING_FAILED')
  const hasAssessment = kpiRows.length > 0 && ['SUCCESS', 'PARTIAL'].includes(state.kpi?.processing_metadata?.request_status || 'SUCCESS')
  const findings = hasAssessment ? kpiRows : []
  const flagged = findings.filter(item => (verdict(item) === 'CONFIRMED_VIOLATION' || item.manual_review_required) && (rows(item.evidence).length || rows(item.counter_evidence).length || verdict(item) === 'CONFIRMED_VIOLATION'))
  const matches = (() => {
    if (!query.trim()) return []
    const needle = query.trim().toLocaleLowerCase()
    return segments.flatMap((segment, index) => {
      const text = typeof segment.text === 'string' ? segment.text.toLocaleLowerCase() : ''
      const found = []
      for (let at = text.indexOf(needle); at >= 0; at = text.indexOf(needle, at + needle.length)) found.push(index)
      return found
    })
  })()

  function selectTurn(segmentId, start, focus = true) {
    let index = segments.findIndex(segment => segment.segment_id != null && String(segment.segment_id) === String(segmentId))
    if (index < 0 && validTime(start)) index = segments.findIndex(segment => validTime(segment.start) && Math.abs(segment.start - start) < 0.02)
    if (index < 0) return
    setSelectedSegment(index)
    turnRefs.current.get(index)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    if (focus) transcriptPanel.current?.focus({ preventScroll: true })
  }
  function navigateMatch(direction) {
    if (!matches.length) return
    const next = (activeMatch + direction + matches.length) % matches.length
    setActiveMatch(next)
    selectTurn(segments[matches[next]]?.segment_id, segments[matches[next]]?.start)
  }
  function changeSearch(value) {
    setQuery(value)
    setActiveMatch(0)
    if (!value.trim()) return
    const needle = value.trim().toLocaleLowerCase()
    const first = segments.find(segment => typeof segment.text === 'string' && segment.text.toLocaleLowerCase().includes(needle))
    if (first) selectTurn(first.segment_id, first.start, false)
  }
  const sources = flagged.flatMap(item => [...rows(item.evidence), ...rows(item.counter_evidence)])
    .flatMap(item => [item.verified_source_quote, item.source_transcript_text]).concat(segments.map(item => item.text))
    .filter(item => typeof item === 'string' && item.length)

  return <div className="call-review">
    <a className="review-back" href={'#' + encodeURIComponent('audit/' + id)}>Back to recording details</a>
    <div className="review-heading"><div><div className="eyebrow">CALL REVIEW</div><h1>{job?.name || roles?.source_file || transcript?.source_file || state.kpi?.source_file || 'Recording'}</h1><p>Complete conversation and audit findings in one view</p></div><span className={'badge ' + (job?.status || 'incomplete').toLowerCase()}>{job?.status || 'Status unavailable'}</span></div>
    <div className="review-meta"><span><strong>Duration</strong> {timestamp(transcript?.duration ?? roles?.duration ?? job?.duration, false)}</span><span><strong>Recording ID</strong> {id}</span>{job?.created && <span><strong>Uploaded</strong> {new Date(job.created).toLocaleString()}</span>}</div>
    {(state.kpiError || state.transcriptError || state.rolesError) && <div className="alert" role="alert">Some saved results could not be loaded. <button type="button" onClick={state.retry}>Retry</button></div>}
    <div className="review-grid">
      <section className="panel review-transcript" aria-labelledby="review-transcript-title">
        <div className="review-transcript-head"><div><h2 id="review-transcript-title">Conversation Transcript</h2><p>{segments.length ? `${segments.length} conversation turns` : 'Saved conversation turns will appear here'}</p></div>
          <div className="review-search"><label htmlFor="review-search-input">Search transcript</label><div><input id="review-search-input" type="search" value={query} placeholder="Find spoken words or phrases" onChange={event => changeSearch(event.target.value)}/>{query && <span>{matches.length ? `${activeMatch + 1} of ${matches.length}` : 'No matches'}</span>}</div>{matches.length > 0 && <div className="review-search-nav"><button type="button" onClick={() => navigateMatch(-1)} aria-label="Previous match">↑</button><button type="button" onClick={() => navigateMatch(1)} aria-label="Next match">↓</button></div>}</div>
        </div>
        {segments.length ? <div className="review-turns" tabIndex={0} role="region" aria-label="Full conversation transcript" ref={transcriptPanel}>{segments.map((segment, index) => {
          const roleSegment = enriched.get(String(segment.segment_id))
          const speakerId = segment.speaker_ids?.length > 1 ? segment.speaker_ids.join(' + ') : segment.speaker_id
          const role = roleSegment?.speaker_role || (segment.speaker_ids?.length > 1 ? 'UNKNOWN' : assignments.get(segment.speaker_id)) || 'UNKNOWN'
          const text = typeof segment.text === 'string' ? segment.text : ''
          return <div className={`review-turn role-${role === 'RM' ? 'rm' : role === 'CUSTOMER' ? 'customer' : 'unknown'}${selectedSegment === index ? ' selected' : ''}`} key={`${segment.segment_id ?? index}-${index}`} ref={element => { if (element) turnRefs.current.set(index, element); else turnRefs.current.delete(index) }}>
            <div className="review-turn-meta"><span className="review-turn-time">{timestamp(segment.start)} – {timestamp(segment.end)}</span><span className="review-turn-speaker">{speakerName(role)}{speakerId && <small>{speakerId}</small>}</span></div>
            <div className="review-turn-text" dir="auto">{text ? highlight(text, query.trim()) : <em>Transcript text unavailable</em>}</div>
          </div>
        })}</div> : <p className="review-empty" role="status">{state.loading ? 'Loading conversation transcript…' : job && ['Queued', 'Processing'].includes(job.status) ? 'Transcript processing is in progress.' : 'No saved conversation transcript is available.'}</p>}
      </section>
      <div className="review-right">
        <section className="panel review-summary" aria-labelledby="review-summary-title"><h2 id="review-summary-title">Call Audit Summary</h2>
          {hasAssessment ? <div className="review-summary-counts"><div><strong>{findings.filter(item => verdict(item) === 'CONFIRMED_VIOLATION').length}</strong><span>Confirmed violations</span></div><div><strong>{findings.filter(item => verdict(item) === 'INSUFFICIENT_EVIDENCE').length}</strong><span>Insufficient evidence</span></div><div><strong>{findings.filter(item => item.manual_review_required).length}</strong><span>Review required</span></div></div> : <p role="status">{job && ['Queued', 'Processing'].includes(job.status) ? 'Audit analysis in progress' : 'No completed KPI assessment is available.'}</p>}
          <h3>KPI Findings</h3>{hasAssessment ? <ul className="review-kpis">{findings.map(item => <li key={item.kpi_name}>{flagged.some(flag => flag.kpi_name === item.kpi_name) ? <button type="button" onClick={() => document.getElementById(`review-evidence-${item.kpi_name}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })}><strong>{title(item.kpi_name)}</strong><span className={`review-status ${tone(verdict(item))}`}>{label(verdict(item))}</span></button> : <div><strong>{title(item.kpi_name)}</strong><span className={`review-status ${tone(verdict(item))}`}>{label(verdict(item))}</span></div>}</li>)}</ul> : <p className="review-empty-inline">Findings will appear when validation is complete.</p>}
        </section>
        <section className="panel review-findings" aria-labelledby="review-findings-title"><h2 id="review-findings-title">Evidence &amp; Findings</h2>
          {!hasAssessment ? <p role="status">Evidence will appear after KPI validation.</p> : !flagged.length ? <p>No flagged findings with evidence are available for this call.</p> : flagged.map(item => <section className="review-finding" id={`review-evidence-${item.kpi_name}`} key={item.kpi_name}>
            <div className="review-finding-head"><h3>{title(item.kpi_name)}</h3><span className={`review-status ${tone(verdict(item))}`}>{label(verdict(item))}</span></div>
            {item.explanation && <div className="review-ai"><strong>AI Explanation</strong><p dir="auto"><ExplanationText text={item.explanation} sources={sources}/></p></div>}
            {rows(item.evidence).map((citation, index) => <Citation key={`evidence-${index}`} {...{citation, index, transcript, roles, id, onSelect: selectTurn}}/>)}
            {rows(item.counter_evidence).length > 0 && <div className="review-counter"><h4>Counter-evidence</h4>{rows(item.counter_evidence).map((citation, index) => <Citation key={`counter-${index}`} {...{citation, index, transcript, roles, id, onSelect: selectTurn}} counter/>)}</div>}
            {!rows(item.evidence).length && !rows(item.counter_evidence).length && <p>No supporting transcript excerpts are available for this finding.</p>}
          </section>)}
        </section>
      </div>
    </div>
  </div>
}

export default function CallReview({ id, job }) {
  const state = useAuditArtifacts(id, job?.status)
  return <CallReviewContent id={id} job={job} state={state}/>
}
