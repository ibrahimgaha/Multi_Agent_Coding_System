import assert from 'node:assert/strict'
import { after, afterEach, test } from 'node:test'
import { JSDOM } from 'jsdom'
import { createServer } from 'vite'

const dom = new JSDOM('<!doctype html><html><body></body></html>', { url: 'http://localhost' })
globalThis.window = dom.window
globalThis.document = dom.window.document
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true })
globalThis.HTMLElement = dom.window.HTMLElement
globalThis.IS_REACT_ACT_ENVIRONMENT = true

const { render, screen, fireEvent, cleanup } = await import('@testing-library/react')
const { createElement } = await import('react')
const vite = await createServer({ server: { middlewareMode: true }, appType: 'custom',
  optimizeDeps: { noDiscovery: true, include: [] } })
const { DeploymentApproval, validDeploymentBranch } = await vite.ssrLoadModule('/src/DeploymentApproval.tsx')

const execution = {
  snapshot_digest: 'a'.repeat(64),
  changed_files: ['stats.py'],
  diff: '+ return 20.0',
  history: [
    { agent: 'test', result: { test: { exit_code: 0, stdout: '3 passed', stderr: '', timed_out: false } } },
    { agent: 'review', result: { review: { findings: [{ severity: 'low', path: 'stats.py', description: 'Style' }] } } },
  ],
}

afterEach(cleanup)
after(async () => { await vite.close(); dom.window.close() })

test('shows evidence and requires the user to enter a valid branch', () => {
  const approved = []
  render(createElement(DeploymentApproval, { execution, busy: false,
    onApprove: branch => approved.push(branch), onReject: () => assert.fail('unexpected reject') }))
  assert.ok(screen.getByText('stats.py'))
  assert.ok(screen.getByText('+ return 20.0'))
  assert.ok(screen.getByText('3 passed'))
  assert.ok(screen.getByText(/low · stats.py · Style/))
  const input = screen.getByLabelText('Git branch name')
  const approve = screen.getByRole('button', { name: 'Approve & Deploy' })
  assert.equal(input.value, '')
  assert.equal(approve.disabled, true)
  for (const branch of ['main', '../bad', 'has space']) {
    fireEvent.change(input, { target: { value: branch } })
    assert.equal(approve.disabled, true)
  }
  fireEvent.change(input, { target: { value: 'feature/grades' } })
  assert.equal(approve.disabled, false)
  fireEvent.click(approve)
  assert.deepEqual(approved, ['feature/grades'])
})

test('rejects without deploying and disables actions while busy', () => {
  let rejected = 0
  const props = { execution, busy: false, onApprove: () => assert.fail('unexpected approval'),
    onReject: () => rejected++ }
  const view = render(createElement(DeploymentApproval, props))
  fireEvent.click(screen.getByRole('button', { name: 'Reject' }))
  assert.equal(rejected, 1)
  view.rerender(createElement(DeploymentApproval, { ...props, busy: true }))
  assert.equal(screen.getByRole('button', { name: 'Reject' }).disabled, true)
  assert.equal(screen.getByRole('button', { name: 'Approve & Deploy' }).disabled, true)
})

test('missing reviewed snapshot prevents approval', () => {
  render(createElement(DeploymentApproval, { execution: { ...execution, snapshot_digest: '' },
    busy: false, onApprove: () => assert.fail('unexpected approval'), onReject: () => {} }))
  fireEvent.change(screen.getByLabelText('Git branch name'), { target: { value: 'feature' } })
  assert.equal(screen.getByRole('button', { name: 'Approve & Deploy' }).disabled, true)
  assert.equal(validDeploymentBranch('master'), false)
})

test('missing or failed test evidence prevents approval', () => {
  render(createElement(DeploymentApproval, { execution: { ...execution, history: [] },
    busy: false, onApprove: () => assert.fail('unexpected approval'), onReject: () => {} }))
  fireEvent.change(screen.getByLabelText('Git branch name'), { target: { value: 'feature' } })
  assert.equal(screen.getByRole('button', { name: 'Approve & Deploy' }).disabled, true)
  assert.ok(screen.getByText(/passing test run and completed review/))
})
