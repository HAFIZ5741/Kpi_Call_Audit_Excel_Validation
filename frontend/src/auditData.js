import { useEffect, useState } from 'react'
export const rows = value => Array.isArray(value) ? value.filter(x => x && typeof x === 'object') : []
export const label = value => typeof value === 'string' ? value.replaceAll('_', ' ') : 'Not available'
export const evidenceLink = (id, kpi = '') => '#' + encodeURIComponent('evidence/' + id + (kpi ? '/' + kpi : ''))
export const verdict = kpi => kpi.processing_status === 'PROCESSING_FAILED' ? 'PROCESSING_FAILED' : kpi.verdict
export function exactTime(value) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return 'Not available'
  const [whole, fraction] = String(value).split('.')
  const total = Number(whole)
  return [Math.floor(total / 3600), Math.floor(total / 60) % 60, total % 60].map(n => String(n).padStart(2, '0')).join(':') + '.' + (fraction || '').padEnd(3, '0')
}
export function resolveCitation(citation, transcript, roles, id) {
  if (transcript?.recording_id !== id || (roles && roles.recording_id !== id)) return { turns: [], missing: ['Source recording mismatch or unavailable'] }
  const ids = [...new Set([citation.resolved_source_segment_id ?? citation.segment_id, ...(citation.overlapping_source_segment_ids || [])].filter(x => x !== null && x !== undefined))]
  const turns = [], missing = []
  for (const sourceId of ids) {
    const matches = rows(transcript.segments).filter(s => s.segment_id === sourceId)
    if (matches.length !== 1) { missing.push(`Segment ${sourceId} cannot be uniquely resolved`); continue }
    const source = matches[0]
    const enriched = rows(roles?.segments).find(s => s.segment_id === sourceId && s.speaker_id === source.speaker_id)
    const role = enriched?.speaker_role || rows(roles?.speaker_roles).find(s => s.speaker_id === source.speaker_id)?.role
    turns.push({ ...source, classified_role: role })
  }
  if (!ids.length) missing.push('No source segment ID provided')
  turns.sort((a,b) => a.start - b.start)
  return { turns, missing }
}
export function useAuditArtifacts(id, status) {
  const [state, setState] = useState({ loading: true })
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let active = true, timer
    const controller = new AbortController()
    setState({ loading: true })
    async function load() {
      const entries = await Promise.all(['kpi', 'transcript', 'roles'].map(async key => {
        try {
          const response = await fetch(`/api/audits/${encodeURIComponent(id)}/files/${key}.json`, { signal: controller.signal, cache: 'no-store' })
          if (response.status === 404) return [key, null]
          if (!response.ok) throw Error(`Unable to load ${key} data`)
          const data = await response.json()
          if (data.recording_id !== id) throw Error(`${key}: recording identity does not match`)
          return [key, data]
        } catch (error) { return [key + 'Error', error.message] }
      }))
      if (!active) return
      setState(Object.fromEntries(entries))
      if (!status || ['Queued', 'Processing'].includes(status)) timer = setTimeout(load, 4000)
    }
    load()
    return () => { active = false; controller.abort(); clearTimeout(timer) }
  }, [id, status, retry])
  return { ...state, retry: () => setRetry(n => n + 1) }
}
