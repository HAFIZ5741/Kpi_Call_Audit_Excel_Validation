import { rows, label, verdict, evidenceLink, useAuditArtifacts } from './auditData'
import './RecordingDetails.css'
const stages = ['Prepare audio', 'Diarization & Speech-to-text', 'Classify speaker roles', 'Validate KPIs', 'Generate Excel report']
export function progressState(job, index) {
  if (job.status === 'Complete' || (Number.isInteger(job.stage) && index < job.stage)) return 'Completed'
  if (index === job.stage && job.status === 'Failed') return 'Failed'
  if (index === job.stage && job.status === 'Processing') return 'In progress'
  return 'Pending'
}
export default function RecordingDetails({ job }) {
  const state = useAuditArtifacts(job.id, job.status)
  return <RecordingDashboard job={job} state={state}/>
}

export function RecordingDashboard({ job, state }) {
  const requestStatus = state.kpi?.processing_metadata?.request_status
  const hasAssessment = Array.isArray(state.kpi?.kpi_results)
    && (!requestStatus || ['SUCCESS', 'PARTIAL'].includes(requestStatus))
    && state.kpi.kpi_results.some(item => item.processing_status !== 'PROCESSING_FAILED')
  const result = hasAssessment ? state.kpi : null
  const kpis = rows(result?.kpi_results)
  const review = job.manual_review_required ?? result?.manual_review_required ?? job.review
  const metrics = [
    ['Confirmed violations', result?.confirmed_violation_count],
    ['Insufficient evidence', result?.insufficient_evidence_count],
    ['Review required', result && typeof review === 'boolean' ? (review ? 'Yes' : 'No') : null],
  ]
  const actions = [
    { stage: 1, ready: state.transcript && ['SUCCESS', 'PARTIAL'].includes(state.transcript.status),
      title: 'View Diarization & Transcription', busy: 'Transcribing audio', href: '#' + encodeURIComponent('transcription/' + job.id) },
    { stage: 2, ready: Array.isArray(state.roles?.speaker_roles),
      title: 'View Speaker Classification', busy: 'Classifying speakers', href: '#' + encodeURIComponent('classification/' + job.id) },
    { stage: 3, ready: hasAssessment, title: 'View Evidence', busy: 'Validating KPIs', href: evidenceLink(job.id) },
  ]
  const awaiting = job.status === 'Failed' || job.status === 'Complete' ? 'Unavailable' : 'Not yet assessed'
  return <div className="recording-details"><a href="#Recordings">Back to recordings</a>
    <section className="panel recording-header"><div className="sectionhead"><h1>{job.name}</h1><span className={'badge '+job.status.toLowerCase()}>{job.status}</span></div>
      <p>{job.assessment_summary || 'Audit assessment is not available yet.'}</p>
      <dl className="recording-summary">
        {metrics.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value ?? <>&mdash;<small>{state.loading ? 'Loading' : awaiting}</small></>}</dd></div>)}
      </dl>
      <div className="recording-page-links stage-actions">
        <a className="download" href={'#' + encodeURIComponent('review/' + job.id)}>Review Call</a>
        {actions.map(action => {
          if (action.ready) return <a key={action.stage} className="download" href={action.href}>{action.title}</a>
          if (progressState(job, action.stage) === 'In progress') return <button key={action.stage} disabled className="download stage-processing"><span className="stage-spinner" aria-hidden="true"/>{action.busy}&hellip;</button>
          return null
        })}
      </div>
    </section>
    <div className="recording-layout"><div><section className="panel recording-progress"><h2>Audit Progress</h2><ol>{stages.map((stage,i) => <li key={stage}><span className={'progress-dot '+progressState(job,i).toLowerCase().replaceAll(' ','-')} aria-hidden="true"/><div>{stage}<small>{progressState(job,i)}</small></div></li>)}</ol>{job.error && <p className="alert">{job.error}</p>}</section>
      </div>
      <section className="panel recording-findings"><h2>KPI Findings</h2>
        {state.kpiError && <p className="alert">KPI results could not be loaded. <button onClick={state.retry}>Retry</button></p>}
        {!kpis.length && !state.kpiError && <p className="assessment-empty" role="status">{state.loading ? 'Loading assessment...' : ['Complete','Failed'].includes(job.status) ? 'No completed KPI assessment is available for this recording.' : 'KPI assessment will appear here once validation is complete.'}</p>}
        {kpis.length > 0 && <ul className="kpi-list">
          {kpis.map(kpi => <li key={kpi.kpi_name}>
            <strong>{label(kpi.kpi_name)}</strong>
            <small className={verdict(kpi) === 'CONFIRMED_VIOLATION' ? 'confirmed-violation' : undefined}>{label(verdict(kpi))}</small>
          </li>)}
        </ul>}
        {job.report_warning && <p className="alert">{job.report_warning}</p>}
        {job.status === 'Complete' && <a className="download" href={`/api/audits/${job.id}/report`}>Download Excel <span aria-hidden="true">&darr;</span></a>}
      </section></div>
  </div>
}
