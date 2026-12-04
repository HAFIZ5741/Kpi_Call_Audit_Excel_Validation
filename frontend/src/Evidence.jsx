import { rows, label, verdict, exactTime, resolveCitation, evidenceLink, useAuditArtifacts } from './auditData'
import './RecordingDetails.css'
export function Verdict({ value }) { return <span className={'badge ' + (value || 'incomplete').toLowerCase()}>{label(value)}</span> }
export function EvidenceCitation({ citation, transcript, roles, id, index, counter = false, children }) {
  const { turns, missing } = resolveCitation(citation, transcript, roles, id)
  const primaryId = citation.resolved_source_segment_id ?? citation.segment_id
  const sources = [...turns]
  if (!sources.some(turn => turn.segment_id === primaryId) && citation.source_transcript_text) {
    sources.push({ segment_id: primaryId, text: citation.source_transcript_text,
      speaker_id: citation.source_speaker_id ?? citation.speaker_id,
      classified_role: citation.source_speaker_role ?? citation.speaker_role })
  }
  return <article className="evidence-citation">
    <h4>{counter ? 'Counter-evidence' : 'Evidence'} {index + 1}</h4>
    {sources.map(turn => {
      const primary = turn.segment_id === primaryId
      const quote = primary && citation.verified_source_quote || turn.text
      const start = primary ? citation.source_start_time ?? citation.start_time ?? turn.start : turn.start
      const end = primary ? citation.source_end_time ?? citation.end_time ?? turn.end : turn.end
      const speaker = turn.speaker_ids?.length > 1 ? turn.speaker_ids.join(' + ') : turn.speaker_id
      return <div className="source-conversation" key={turn.segment_id}>
        <div className="source-meta"><strong>{counter ? 'Source conversation' : 'Violation Source'}</strong>
          <span className="evidence-time">{exactTime(start)} &ndash; {exactTime(end)}</span>
          {speaker && <span className="evidence-speaker">{speaker}{turn.classified_role && ` (${turn.classified_role})`}</span>}
        </div>
        {quote ? <blockquote className="original-text" dir="auto"><strong>{quote}</strong></blockquote> : <p>No transcript text is available for this turn.</p>}
        {turn.text && turn.text !== quote && <details><summary>Full source turn</summary><p className="original-text" dir="auto"><strong>{turn.text}</strong></p></details>}
      </div>
    })}
    {missing.length > 0 && !sources.length && <p>The source conversation excerpt is unavailable.</p>}
    {children}
    {citation.evidence_explanation && <><h5>Why this evidence matters</h5><p className="original-text" dir="auto">{citation.evidence_explanation}</p></>}
  </article>
}

export function ExplanationText({ text, sources }) {
  // Match paired quotation marks without treating contractions as quotations.
  const quotes = /"([^"]+)"|“([^”]+)”|‘([^’]+)’|(?<![\p{L}\p{N}])'([^'\n]+)'(?![\p{L}\p{N}])|«([^»]+)»/gu
  const parts = []
  let cursor = 0
  for (const match of text.matchAll(quotes)) {
    const phrase = match.slice(1).find(value => value !== undefined).trim()
    if (!phrase || !/\p{L}/u.test(phrase)) continue
    if (!/\p{Script=Devanagari}/u.test(phrase) && !sources.some(source => source.includes(phrase))) continue
    parts.push(text.slice(cursor, match.index), <strong key={match.index}>{match[0]}</strong>)
    cursor = match.index + match[0].length
  }
  return [...parts, text.slice(cursor)]
}

export function EvidenceResult({ data, transcript, roles, id, selected }) {
  const flagged = rows(data.kpi_results).filter(k => verdict(k) === 'CONFIRMED_VIOLATION')
  const visible = selected ? flagged.filter(k => k.kpi_name === selected) : flagged
  if (!flagged.length) return <p>No confirmed violations were recorded for this call.</p>
  return <>
    <div className="evidence-navigation" aria-label="Flagged KPI categories">
      <a href={evidenceLink(id)} aria-current={!selected ? 'page' : undefined}>All flagged KPIs</a>
      {flagged.map(k => <a key={k.kpi_name} href={evidenceLink(id,k.kpi_name)} aria-current={selected === k.kpi_name ? 'page' : undefined}>{label(k.kpi_name)}</a>)}
    </div>
    {!visible.length && <p>No confirmed violation is available for the selected KPI.</p>}
    {visible.map(k => {
      const sources = [...rows(k.evidence), ...rows(k.counter_evidence)]
        .flatMap(citation => [citation.verified_source_quote, citation.source_transcript_text])
        .concat(rows(transcript?.segments).map(segment => segment.text))
        .filter(source => typeof source === 'string' && source.length)
      const explanation = <section className="model-explanation"><h3>AI Explanation</h3><p className="original-text" dir="auto"><ExplanationText text={k.explanation || 'No explanation was provided.'} sources={sources}/></p></section>
      const sourceStart = citation => resolveCitation(citation, transcript, roles, id).turns[0]?.start ?? Infinity
      const ordered = citations => rows(citations).sort((a,b) => sourceStart(a) - sourceStart(b))
      const support = ordered(k.evidence)
      const counter = ordered(k.counter_evidence)
      return <section className="panel evidence-kpi" key={k.kpi_name}>
        <div className="sectionhead"><h2>{label(k.kpi_name)}</h2><Verdict value={verdict(k)}/></div>
        {!support.length && <><p>No supporting conversation excerpts are available.</p>{explanation}</>}
        {support.map((citation,index) => <EvidenceCitation key={index} {...{citation, transcript, roles, id, index}}>{index === 0 && explanation}</EvidenceCitation>)}
        {counter.length > 0 && <section><h3>Counter-evidence</h3>{counter.map((citation,index) => <EvidenceCitation key={index} counter {...{citation, transcript, roles, id, index}}/>)}</section>}
      </section>
    })}
  </>
}
export default function Evidence({ id, job, selected }) {
  const state = useAuditArtifacts(id, job?.status)
  return <div className="recording-details"><a href={'#'+encodeURIComponent('audit/'+id)}>Back to recording details</a><div className="evidence-heading"><h1>Evidence</h1><p>{job?.name || state.kpi?.source_file || 'Recording'}</p></div>
    {state.loading ? <p role="status">Loading saved evidence&hellip;</p> : <>{(state.kpiError || state.transcriptError || state.rolesError) && <p role="alert" className="alert">Some information could not be loaded. Please refresh the results.</p>}{state.kpi ? <EvidenceResult data={state.kpi} transcript={state.transcript} roles={state.roles} id={id} selected={selected}/> : <p>No KPI validation result is available yet. Recording status: {job?.status || 'Unavailable'}.</p>}<button className="secondary-button" onClick={state.retry}>Refresh results</button></>}
  </div>
}
