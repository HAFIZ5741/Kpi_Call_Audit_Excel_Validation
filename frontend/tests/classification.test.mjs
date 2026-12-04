import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

test('speaker classification preserves stored results and handles missing and review states', async () => {
  const server = await createServer({ server: { middlewareMode: true, hmr: false } })
  try {
    const { adaptClassification, ClassificationResult, ClassificationUnavailable, formatRoleTurn } = await server.ssrLoadModule('/src/SpeakerClassification.jsx')
    const render = (data, job = {}) => renderToStaticMarkup(createElement(ClassificationResult, { data: adaptClassification(data), job }))
    const escaped = value => renderToStaticMarkup(createElement('span', null, value)).slice(6, -7)
    for (const id of ['a3f95705-f6d6-49a7-a118-0d6917cb638d', '0aa91f5a-b895-40ae-a290-4c8abeef8c2e']) {
      const source = JSON.parse(await readFile(`../output/dashboard/${id}/roles/${id}.json`, 'utf8'))
      const job = JSON.parse(await readFile(`../output/dashboard/${id}/job.json`, 'utf8'))
      const html = render(source, job)
      assert.ok(html.includes(job.name))
      assert.ok(html.includes(source.recording_id))
      assert.ok(html.includes('Results available'))
      for (const heading of ['Classification Metadata', 'Classification Summary', 'Manual review required', 'Speaker Role Assignments']) assert.ok(!html.includes(heading))
      assert.ok(!html.includes(escaped(source.classification_summary)))
      assert.ok(!html.includes(source.classification_model))
      for (const speaker of source.speaker_roles) assert.ok(html.includes(speaker.role))
      assert.ok(html.includes('Conversation Transcript'))
      assert.equal((html.match(/class="role-transcript-line"/g) || []).length, source.segments.length)
      const report = await readFile(`../output/dashboard/${id}/roles/${id}.txt`, 'utf8')
      const expected = report.split('=== CONVERSATION TRANSCRIPT ===')[1].trim().split(/\r?\n/).filter(line => /^\[\d+:/.test(line))
      assert.deepEqual(source.segments.map(segment => formatRoleTurn(segment, source.speaker_roles)), expected)
      assert.ok(!html.includes('KPI findings'))
      assert.ok(!html.includes('CONFIRMED_VIOLATION'))
      assert.deepEqual(adaptClassification(source).segments, source.segments)
      if (id.startsWith('a3f')) {
        assert.ok(html.includes('66.8%'))
        assert.ok(html.includes('141.50 sec'))
      }
    }
    const html = render({
      classification_summary: 'Original summary.\nNo rewriting.', requires_manual_review: true,
      review_reasons: ['Speaker unclear.'],
      speaker_roles: [
        { speaker_id: 'A', role: 'RM', confidence_level: 'HIGH', reasoning: 'Introduces themself.', requires_manual_review: false },
        { speaker_id: 'B', role: 'CUSTOMER', confidence_level: 'MEDIUM' },
        { speaker_id: 'C', role: 'UNKNOWN', confidence_level: 'LOW', requires_manual_review: true, review_reason: 'Speech unclear.' },
      ],
      segments: [{ text: 'SECRET TRANSCRIPT' }], evidence: ['SECRET EVIDENCE'],
    })
    assert.ok(html.includes('UNKNOWN'))
    for (const value of ['Manual review required', 'Speech unclear.', 'Original summary.\nNo rewriting.']) assert.ok(!html.includes(value))
    assert.ok(!html.includes('Speaker Statistics'))
    assert.ok(html.includes('SECRET TRANSCRIPT'))
    assert.ok(!html.includes('SECRET EVIDENCE'))
    assert.equal(formatRoleTurn({start: 1.125, end: 2.375, speaker_id: 'B', text: 'hello  world'}, [{speaker_id: 'B', role: 'CUSTOMER'}]), '[00:01.12 -> 00:02.38] [B] (CUSTOMER): hello  world')
    assert.ok(formatRoleTurn({start: 0, end: 1, speaker_id: 'A', speaker_ids: ['A', 'B'], speaker_role: 'UNKNOWN', is_overlapping: true, status: 'EMPTY', text: ''}, [{speaker_id: 'A', role: 'RM'}]).includes('[A + B] (UNKNOWN) [OVERLAP] [EMPTY]: '))
    assert.equal((html.match(/class="panel speaker-assignment"/g) || []).length, 0)
    assert.ok(render({}).includes('No role-enriched transcript segments are available'))
    assert.throws(() => adaptClassification(null))
    for (const [status, message] of [['Queued', 'automatically'], ['Processing', 'automatically'], ['Failed', 'processing failed'], ['Complete', 'not available']]) {
      const missing = renderToStaticMarkup(createElement(ClassificationUnavailable, { job: { status, name: 'Call.mp3' }, jobId: 'id' }))
      assert.ok(missing.includes(message))
    }
  } finally { await server.close() }
})
