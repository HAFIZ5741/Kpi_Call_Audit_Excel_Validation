import assert from 'node:assert/strict'
import test from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

test('completed dashboard badges render the backend assessment verbatim', async () => {
  const server = await createServer({ server: { middlewareMode: true, hmr: false } })
  try {
    const { Badge } = await server.ssrLoadModule('/src/App.jsx')
    for (const [status, summary] of [
      ['UNRESOLVED', 'UNRESOLVED — 0 confirmed — 1 insufficient — review required'],
      ['CONFIRMED_AND_UNRESOLVED', 'CONFIRMED VIOLATION + UNRESOLVED — 1 confirmed — 1 insufficient — review required'],
      ['REVIEW_REQUIRED', 'REVIEW REQUIRED'],
      ['ALL_COMPLIANT', 'ALL COMPLIANT'],
      [undefined, undefined],
    ]) {
      const job = { status: 'Complete', assessment_status: status, assessment_summary: summary }
      const html = renderToStaticMarkup(createElement(Badge, { job }))
      assert.ok(html.includes(summary ?? 'Assessment unavailable'))
      assert.ok(html.includes((status ?? 'INCOMPLETE').toLowerCase()))
    }
  } finally {
    await server.close()
  }
})
