// Where the UI sends its requests. Run as serviceMode.test.mjs says, with this file's name.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { apiBase, withBase } from './base.ts'

const at = (href) => ({ href, search: new URL(href).search })

test('the base is the folder the page was loaded from', () => {
  assert.equal(apiBase(at('http://127.0.0.1:7860/')), '')
  assert.equal(apiBase(at('http://127.0.0.1:7860/omnillm/?view=router')), '/omnillm')
})

test('?api_base= is only a path on this origin', () => {
  assert.equal(apiBase(at('http://127.0.0.1:7860/omnillm/?api_base=/x/')), '/x')
  const bad = ['//evil.example', 'https://evil.example', 'api', '/\\evil.example', '/\t/evil.example', '/\n/evil.example']
  for (const ref of [...bad, '/\r\n/evil.example', '\t//evil.example', '/.//evil.example', '/x/..//evil.example', '//[']) {
    assert.equal(apiBase(at(`http://127.0.0.1:7860/omnillm/?api_base=${encodeURIComponent(ref)}`)), '/omnillm', ref)
  }
  assert.equal(apiBase(at('http://127.0.0.1:7860//evil.example/')), '')
})

test('only paths on this origin take the base', () => {
  assert.equal(withBase('/api/models', '/omnillm'), '/omnillm/api/models')
  assert.equal(withBase('//evil.example/x', '/omnillm'), '//evil.example/x')
})
