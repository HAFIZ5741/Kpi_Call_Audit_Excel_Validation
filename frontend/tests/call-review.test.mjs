import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

test('call review renders a saved flagged recording with every transcript turn and evidence item', async () => {
  const server = await createServer({ server: { middlewareMode: true, hmr: false } })
  try {
    const { CallReviewContent } = await server.ssrLoadModule('/src/CallReview.jsx')
    const id = '14cb55cc-d906-4fba-9aef-788c6b2e5df4'
    const root = `../output/dashboard/${id}`
    const [job, kpi, transcript, roles] = await Promise.all([
      `${root}/job.json`, `${root}/${id}_m5_validation.json`,
      `${root}/transcript/${id}.json`, `${root}/roles/${id}.json`,
    ].map(async path => JSON.parse(await readFile(path, 'utf8'))))
    const html = renderToStaticMarkup(createElement(CallReviewContent, { id, job, state: { kpi, transcript, roles } }))
    assert.equal((html.match(/class="review-turn role-/g) || []).length, transcript.segments.length)
    const flagged = kpi.kpi_results.filter(row => row.verdict === 'CONFIRMED_VIOLATION')
    assert.equal((html.match(/class="review-citation"/g) || []).length,
      flagged.reduce((total, row) => total + row.evidence.length + row.counter_evidence.length, 0))
    for (const row of flagged) {
      assert.ok(html.includes(row.kpi_name.replaceAll('_', ' ').replace(/\b\w/g, letter => letter.toUpperCase())))
      assert.ok(html.includes(row.explanation.slice(0, 30)))
    }
    assert.ok(html.includes('Search transcript'))
    assert.ok(html.includes('Source conversation'))
    assert.ok(html.includes('CONFIRMED VIOLATION'))
  } finally { await server.close() }
})

test('call review handles processing, missing evidence, and incomplete transcript', async () => {
  const server = await createServer({ server: { middlewareMode: true, hmr: false } })
  try {
    const { CallReviewContent } = await server.ssrLoadModule('/src/CallReview.jsx')
    const render = (job, state) => renderToStaticMarkup(createElement(CallReviewContent, { id: 'pending', job, state }))
    const pending = render({ name: 'Pending call', status: 'Processing' }, { transcript: null, roles: null, kpi: null })
    assert.ok(pending.includes('Audit analysis in progress'))
    assert.ok(pending.includes('Transcript processing is in progress'))
    assert.ok(!pending.includes('>?</'))
    const partial = render({ name: 'Partial call', status: 'Failed' }, {
      transcript: { recording_id: 'pending', duration: 4, segments: [{ segment_id: 1, start: 0, end: 2, text: 'Original text', speaker_id: 'SPEAKER_00' }] },
      roles: null,
      kpi: { recording_id: 'pending', processing_metadata: { request_status: 'PARTIAL' }, kpi_results: [{ kpi_name: 'insider_trading', verdict: 'CONFIRMED_VIOLATION', explanation: 'Explanation', evidence: [], counter_evidence: [] }] },
    })
    assert.ok(partial.includes('Original text'))
    assert.ok(partial.includes('Unknown Speaker'))
    assert.ok(partial.includes('No supporting transcript excerpts are available'))
    assert.ok(partial.includes('Explanation'))
  } finally { await server.close() }
})
