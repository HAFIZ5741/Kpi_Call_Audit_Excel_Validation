import assert from 'node:assert/strict'
import test from 'node:test'
import { readFile } from 'node:fs/promises'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

test('transcription page renders real processed recordings and incomplete output', async () => {
  const server = await createServer({ server: { middlewareMode: true, hmr: false } })
  try {
    const { TranscriptResult, adaptTranscript, timestamp } = await server.ssrLoadModule('/src/Transcription.jsx')
    for (const [id, name] of [
      ['a3f95705-f6d6-49a7-a118-0d6917cb638d', 'FMcall1'],
      ['0aa91f5a-b895-40ae-a290-4c8abeef8c2e', 'HDFC_Call2'],
    ]) {
      const source = JSON.parse(await readFile(`../output/speaker_wise_bodhan/${name}__${id}.json`, 'utf8'))
      const data = adaptTranscript(source)
      const html = renderToStaticMarkup(createElement(TranscriptResult, { data, job: { name: `${name}.mp3`, status: 'Failed' } }))
      assert.ok(html.includes('Conversation Transcript'))
      assert.ok(html.includes('Speaker Statistics'))
      assert.ok(html.includes(id))
      assert.equal((html.match(/class="transcript-text"/g) || []).length, source.segments.length)
      for (let i = 0; i < source.segments.length; i++) {
        assert.equal(data.segments[i].text, source.segments[i].text)
        assert.equal(data.segments[i].segment_id, source.segments[i].segment_id)
      }
      assert.ok(!html.includes('KPI findings'))
      assert.ok(!html.includes('CONFIRMED_VIOLATION'))
      if (name === 'FMcall1') {
        assert.ok(html.includes('अच्छा'))
        assert.ok(html.includes('66.8%'))
        assert.ok(html.includes('141.50 sec'))
        assert.ok(html.includes('26.57 sec'))
      }
    }
    const partial = adaptTranscript({ status: 'PARTIAL', segments: [
      { start: 0, end: 1.25, speaker_ids: ['SPEAKER_00', 'SPEAKER_01'], is_overlapping: true, text: 'हेलो  hello\nworld' },
      { segment_id: 8, status: 'FAILED', text: '', error_details: 'Service unavailable' },
    ] })
    const html = renderToStaticMarkup(createElement(TranscriptResult, { data: partial }))
    assert.ok(html.includes('हेलो  hello\nworld'))
    assert.ok(html.includes('Overlapping speech'))
    assert.ok(html.includes('Service unavailable'))
    assert.ok(html.includes('Partially completed'))
    assert.equal(partial.segments[0].segment_id, undefined)
    assert.equal(timestamp(59.999), '01:00.00')
    assert.equal(timestamp(0), '00:00.00')
    assert.equal(timestamp(null), '—')
    assert.throws(() => adaptTranscript(null))
    const empty = renderToStaticMarkup(createElement(TranscriptResult, { data: adaptTranscript({}) }))
    assert.ok(empty.includes('No transcript segments are available'))
    assert.ok(empty.includes('Speaker statistics are not available'))
  } finally { await server.close() }
})
