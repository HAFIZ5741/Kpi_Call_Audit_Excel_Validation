import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile, readdir } from 'node:fs/promises'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { resolveCitation, exactTime, evidenceLink } from '../src/auditData.js'

const read = async path => JSON.parse(await readFile(path, 'utf8'))
test('saved evidence resolves by recording and segment ID, preserving full source turns', async () => {
 const server = await createServer({server:{middlewareMode:true,hmr:false}})
 try {
  const { EvidenceResult, ExplanationText } = await server.ssrLoadModule('/src/Evidence.jsx')
  const explanation = 'The customer’s RM said “पाँच प्रतिशत” ("five percent"), then «merci».'
  const formatted = renderToStaticMarkup(createElement(ExplanationText, {text: explanation, sources: ['merci beaucoup']}))
  assert.ok(formatted.includes('<strong>“पाँच प्रतिशत”</strong>'))
  assert.ok(formatted.includes('<strong>«merci»</strong>'))
  assert.ok(formatted.includes('(&quot;five percent&quot;)'))
  const { progressState, RecordingDashboard } = await server.ssrLoadModule('/src/RecordingDetails.jsx')
  for (const status of ['CONFIRMED_VIOLATION', 'COMPLIANT', 'NOT_APPLICABLE', 'INSUFFICIENT_EVIDENCE', 'FALSE_POSITIVE', 'PROCESSING_FAILED']) {
   const html = renderToStaticMarkup(createElement(RecordingDashboard, { state: { kpi: { kpi_results: [{ kpi_name: 'financial_misconduct', verdict: status }] } }, job: { id: 'visibility-test', name: 'Call.mp3', status: 'Complete', results: [{ name: 'financial_misconduct', verdict: status }] } }))
   const findings = html.split('class="panel recording-findings"')[1]
   const list = findings.split('<ul class="kpi-list">')[1].split('</ul>')[0]
   assert.ok(list.includes(status.replaceAll('_', ' ')))
   assert.ok(!findings.includes('View Evidence'))
   assert.ok(findings.indexOf('/api/audits/visibility-test/report') > findings.indexOf('</ul>'))
  }
  const processingJob = { id: 'demo', name: 'Call.mp3', status: 'Processing', stage: 1, confirmed_violation_count: 0, review: false }
  const dashboard = (job, state) => renderToStaticMarkup(createElement(RecordingDashboard, { job, state }))
  const running = dashboard(processingJob, {})
  assert.ok(running.includes('Transcribing audio') && running.includes('disabled'))
  assert.ok(running.includes('Not yet assessed') && !running.includes('View Evidence'))
  const classifying = dashboard({...processingJob, stage: 2}, {transcript: {status: 'SUCCESS'}})
  assert.ok(classifying.includes('View Diarization') && classifying.includes('Classifying speakers'))
  assert.ok(!classifying.includes('View Speaker Classification'))
  const failed = dashboard({...processingJob, status: 'Failed', stage: 3}, {transcript: {status:'SUCCESS'}, roles:{speaker_roles:[]}})
  assert.ok(failed.includes('View Speaker Classification') && !failed.includes('View Evidence'))
  const statuses = new Set(); let citations=0, recordings=0, multiple=false
  for (const id of await readdir('../output/dashboard')) {
   let kpi, transcript, roles
   try {
    kpi=await read(`../output/dashboard/${id}/${id}_m5_validation.json`)
    transcript=await read(`../output/dashboard/${id}/transcript/${id}.json`)
    roles=await read(`../output/dashboard/${id}/roles/${id}.json`)
   } catch { continue }
   recordings++
   if (kpi.kpi_results.filter(k=>k.verdict==='CONFIRMED_VIOLATION').length>1) multiple=true
   for (const k of kpi.kpi_results) {
    statuses.add(k.verdict)
    const html=renderToStaticMarkup(createElement(EvidenceResult,{data:kpi,transcript,roles,id,selected:k.kpi_name}))
    if (k.verdict !== 'CONFIRMED_VIOLATION' || k.processing_status === 'PROCESSING_FAILED') {
     assert.ok(!html.includes('class="panel evidence-kpi"'))
     continue
    }
    assert.ok(html.includes('AI Explanation'))
    assert.equal((html.match(/class="panel evidence-kpi"/g)||[]).length,1)
    const allEvidence = [...(k.evidence||[]),...(k.counter_evidence||[])]
    assert.equal((html.match(/class="evidence-citation"/g)||[]).length, allEvidence.length)
    assert.ok(!html.includes('Quote verification:'))
    assert.ok(!html.includes('Evidence verification notes'))
    const escapeText = value => renderToStaticMarkup(createElement('span',null,value)).slice(6,-7)
    if (k.explanation) assert.ok(html.replaceAll(/<\/?strong>/g, '').includes(escapeText(k.explanation)))
    for (const citation of allEvidence) {
     if (citation.evidence_explanation) assert.ok(html.includes(escapeText(citation.evidence_explanation)))
    }

    for (const citation of [...(k.evidence||[]),...(k.counter_evidence||[])]) {
     const resolved=resolveCitation(citation,transcript,roles,id)
     for (const turn of resolved.turns) {
      citations++
      const source=transcript.segments.find(s=>s.segment_id===turn.segment_id)
      assert.equal(turn.text,source.text)
      assert.equal(turn.start,source.start);assert.equal(turn.end,source.end)
      assert.ok(html.includes(exactTime(turn.segment_id === (citation.resolved_source_segment_id ?? citation.segment_id) ? citation.source_start_time ?? citation.start_time ?? source.start : source.start)))
      assert.ok(html.includes(exactTime(turn.segment_id === (citation.resolved_source_segment_id ?? citation.segment_id) ? citation.source_end_time ?? citation.end_time ?? source.end : source.end)))
      const escaped=renderToStaticMarkup(createElement('span',null,source.text)).slice(6,-7)
      assert.ok(html.includes(escaped))
     }
    }
   }
  }
  for(const s of ['CONFIRMED_VIOLATION','INSUFFICIENT_EVIDENCE','COMPLIANT','NOT_APPLICABLE']) assert.ok(statuses.has(s),s)
  assert.ok(multiple);assert.ok(citations>0)
  console.log(`Verified ${citations} source-turn mappings across ${recordings} saved recordings`)
  assert.equal(progressState({status:'Failed',stage:3},2),'Completed')
  assert.equal(progressState({status:'Failed',stage:3},3),'Failed')
  assert.equal(progressState({status:'Failed',stage:3},4),'Pending')
 } finally {await server.close()}
})
test('mapping rejects wrong recordings and ambiguous IDs; never matches by quote',()=>{
 const transcript={recording_id:'a',segments:[{segment_id:0,start:1.001,end:2.999,text:'original',speaker_id:'X'},{segment_id:2,start:3,end:4,text:'second',speaker_id:'Y'}]}
 const roles={recording_id:'a',speaker_roles:[{speaker_id:'X',role:'CUSTOMER'}]}
 assert.equal(resolveCitation({segment_id:0},transcript,roles,'b').turns.length,0)
 assert.equal(resolveCitation({segment_id:9,exact_quote:'original'},transcript,roles,'a').turns.length,0)
 const result=resolveCitation({segment_id:99,resolved_source_segment_id:0,overlapping_source_segment_ids:[2]},transcript,roles,'a')
 assert.deepEqual(result.turns.map(t=>t.segment_id),[0,2])
 assert.equal(result.turns[0].classified_role,'CUSTOMER')
 assert.equal(resolveCitation({segment_id:0},{...transcript,segments:[transcript.segments[0],transcript.segments[0]]},roles,'a').turns.length,0)
 assert.equal(exactTime(3601.1234),'01:00:01.1234')
 assert.equal(exactTime(null),'Not available')
 assert.equal(decodeURIComponent(evidenceLink('a','financial_misconduct')),'#evidence/a/financial_misconduct')
})
