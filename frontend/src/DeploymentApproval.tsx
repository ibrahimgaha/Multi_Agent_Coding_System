import { useState, type FormEvent } from 'react'
import type { Execution } from './tasks'

export function validDeploymentBranch(branch: string): boolean {
  return /^[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}$/.test(branch) &&
    !['main', 'master', 'head'].includes(branch.toLowerCase()) &&
    !branch.toLowerCase().startsWith('refs/') &&
    !branch.includes('..') && !branch.includes('//') && !/[/.]$/.test(branch) &&
    branch.split('/').every(part => !part.startsWith('.') && !part.toLowerCase().endsWith('.lock'))
}

export function DeploymentApproval({ execution, busy, onApprove, onReject }: {
  execution: Execution
  busy: boolean
  onApprove: (branch: string) => void
  onReject: () => void
}) {
  const [branch, setBranch] = useState('')
  const test = [...execution.history].reverse().find(event => event.agent === 'test')?.result?.test
  const review = [...execution.history].reverse().find(event => event.agent === 'review')?.result?.review
  const evidenceReady = !!test && test.exit_code === 0 && !test.timed_out && !test.error &&
    !!review && !review.findings.some(finding => finding.severity === 'critical')
  const ready = validDeploymentBranch(branch) && /^[0-9a-f]{64}$/.test(execution.snapshot_digest ?? '') &&
    evidenceReady
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (ready && !busy) onApprove(branch)
  }
  return <section className="deployment-approval">
    <h3>Human approval</h3>
    <h4>Generated changes</h4>
    <ul>{execution.changed_files.map(path => <li key={path}><code>{path}</code></li>)}</ul>
    <pre>{execution.diff || 'No diff available.'}</pre>
    <h4>Testing results</h4>
    {test ? <><p>Exit code · {test.exit_code ?? 'Unavailable'}{test.timed_out ? ' · Timed out' : ''}</p>
      {test.error && <p className="error-text">{test.error}</p>}
      <pre>{test.stdout}</pre>{test.stderr && <pre>{test.stderr}</pre>}</> : <p>Test results unavailable.</p>}
    <h4>Code review</h4>
    {review?.summary && <p>{review.summary}</p>}
    {review ? review.findings.length
      ? <ul>{review.findings.map((finding, index) => <li key={index}>
          {finding.severity} · {finding.path} · {finding.description}
        </li>)}</ul>
      : <p>No findings.</p> : <p>Review results unavailable.</p>}
    <form onSubmit={submit}>
      <label htmlFor="deployment-branch">Git branch name</label>
      <input id="deployment-branch" required maxLength={200} value={branch} disabled={busy}
        onChange={event => setBranch(event.target.value)} autoComplete="off"
        placeholder="Enter a new branch name"/>
      {branch && !validDeploymentBranch(branch) && <p className="error-text">Enter a valid new branch name.</p>}
      {!execution.snapshot_digest && <p className="error-text">Reviewed snapshot unavailable.</p>}
      {!evidenceReady && <p className="error-text">A passing test run and completed review are required.</p>}
      <div className="form-footer">
        <button className="primary" disabled={busy || !ready}>Approve &amp; Deploy</button>
        <button type="button" className="secondary" disabled={busy} onClick={onReject}>Reject</button>
      </div>
    </form>
  </section>
}
