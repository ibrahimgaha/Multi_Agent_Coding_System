import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { DeploymentApproval } from './DeploymentApproval'

type Step = { title: string; description: string; expected_outcome: string }
type Plan = { summary: string; steps: Step[] }
type LLMRequest = { stage: string; estimated_input_tokens: number; token_budget: number
  output_allowance: number; file_count: number; retry_attempts: number; status: string
  provider_error: string | null }
export type Execution = {
  branch: string | null
  commit: string | null
  git_note: string | null
  snapshot_digest: string
  deployment?: { status: string; branch: string | null; commit: string | null
    url: string | null; error: string | null } | null
  changed_files: string[]
  diff: string
  repair_attempts: number
  started_at: string
  finished_at: string | null
  history: { agent: string; status: string; duration_seconds: number; error: string | null
    llm_requests?: LLMRequest[]
    result: { summary: string; implementation_tasks?: string[]; test: { exit_code: number | null; stdout: string; stderr: string
      timed_out: boolean; error: string | null } | null
      review: { summary?: string; findings: { severity: string; path: string; description: string }[] } | null
    } | null }[]
}
export type Task = {
  task_id: string
  original_request: string
  acceptance_criteria: string[]
  clarification_questions: string[]
  clarifications: string[]
  plan: Plan | null
  current_status: string
  current_step: string
  approval_status: string
  agent_results: { source: string; analysis: {
    approach: string; affected_areas: string[]; risks: string[]; verification: string[]
  }; token_usage: Record<string, number> }[]
  token_usage: Record<string, number>
  error: string | null
  execution: Execution | null
}

function workspaceKey(): string {
  const stored = localStorage.getItem('forge.workspaceKey')
  if (stored && /^[0-9a-f]{64}$/.test(stored)) return stored
  const bytes = crypto.getRandomValues(new Uint8Array(32))
  const key = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
  localStorage.setItem('forge.workspaceKey', key)
  return key
}

class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}

async function api<T>(key: string, path: string, body?: unknown, method?: string,
  idempotencyKey?: string): Promise<T> {
  const response = await fetch(`/api/v1${path}`, {
    method: method ?? (body === undefined ? 'GET' : 'POST'),
    headers: { 'Content-Type': 'application/json', 'X-Workspace-Key': key,
      ...(idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const message = data?.message || (response.status === 502
      ? 'Gateway could not reach the backend (HTTP 502).' : `Request failed (${response.status}).`)
    const id = data?.request_id || response.headers.get('X-Request-ID')
    throw new ApiError(id ? `${message} Reference: ${id}` : message, response.status)
  }
  return data as T
}

async function createWithRetry<T>(key: string, body: unknown, requestKey: string): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try { return await api<T>(key, '/tasks', body, 'POST', requestKey) }
    catch (error) {
      const temporary = error instanceof TypeError ||
        (error instanceof ApiError && [502, 503, 504].includes(error.status))
      if (!temporary || attempt >= 2) throw error
      await new Promise(resolve => window.setTimeout(resolve, 500 * 2 ** attempt + Math.random() * 150))
    }
  }
}

export function useTasks() {
  const [key] = useState(workspaceKey)
  const [tasks, setTasks] = useState<Task[]>([])
  const [selectedId, setSelectedId] = useState(() => localStorage.getItem('forge.selectedTask'))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [listError, setListError] = useState('')
  const [listLoading, setListLoading] = useState(true)
  const [actionId, setActionId] = useState<string | null>(null)
  const deleted = useRef(new Set<string>())
  const pendingCreate = useRef<{ payload: string; key: string } | null>(null)
  const refresh = useCallback(async (silent = false) => {
    if (!silent) setListLoading(true)
    try { setTasks((await api<Task[]>(key, '/tasks')).filter(t => !deleted.current.has(t.task_id))); setListError('') }
    catch (e) { setListError(e instanceof Error ? e.message : 'Cannot load tasks.') }
    finally { setListLoading(false) }
  }, [key])
  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!busy && !tasks.some(t => ['assessing', 'planning', 'analyzing', 'inspecting', 'developing', 'testing', 'reviewing', 'repairing', 'committing'].includes(t.current_status))) return
    const timer = window.setInterval(() => void refresh(true), 3000)
    return () => window.clearInterval(timer)
  }, [busy, tasks, refresh])
  const select = (id: string) => {
    setSelectedId(id); localStorage.setItem('forge.selectedTask', id); setError('')
  }
  const run = async (path: string, body: unknown, requestKey?: string): Promise<Task | null> => {
    setBusy(true); setError('')
    try {
      const task = requestKey ? await createWithRetry<Task>(key, body, requestKey) : await api<Task>(key, path, body)
      if (!deleted.current.has(task.task_id)) {
        setTasks(previous => [task, ...previous.filter(t => t.task_id !== task.task_id)])
        select(task.task_id)
      }
      return task
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Request failed.')
      return null
    } finally { setBusy(false) }
  }
  const load = async (id: string) => {
    select(id); setBusy(true)
    try {
      const task = await api<Task>(key, `/tasks/${id}`)
      if (!deleted.current.has(id)) setTasks(previous => [task, ...previous.filter(t => t.task_id !== id)])
    } catch (e) { setError(e instanceof Error ? e.message : 'Cannot load task.') }
    finally { setBusy(false) }
  }
  const manage = async (id: string, action: 'stop' | 'delete') => {
    setActionId(id); setError('')
    try {
      if (action === 'stop') {
        await api<void>(key, `/tasks/${id}/stop`, {})
        setTasks(previous => previous.map(t => t.task_id === id ? { ...t, current_status: 'stopped', current_step: 'stopped' } : t))
      } else {
        await api<void>(key, `/tasks/${id}`, undefined, 'DELETE')
        deleted.current.add(id)
        setTasks(previous => previous.filter(t => t.task_id !== id))
        if (localStorage.getItem('forge.selectedTask') === id) {
          localStorage.removeItem('forge.selectedTask'); setSelectedId(null)
        }
      }
      return true
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Task action failed.')
      return false
    } finally { setActionId(null) }
  }
  return {
    tasks, selected: tasks.find(t => t.task_id === selectedId), selectedId,
    busy, error, listError, listLoading, refresh, load, manage, actionId,
    create: async (request: string, criteria: string[], deletions: string[]) => {
      const body = { request, acceptance_criteria: criteria, allowed_deletions: deletions }
      const payload = JSON.stringify(body)
      if (pendingCreate.current?.payload !== payload) {
        pendingCreate.current = { payload, key: crypto.randomUUID() }
      }
      const result = await run('/tasks', body, pendingCreate.current!.key)
      if (result) pendingCreate.current = null
      return result
    },
    chat: (task_id: string, message: string) => run('/chat', { task_id, message }),
    decide: (id: string, approved: boolean) => run(`/tasks/${id}/${approved ? 'approve' : 'reject'}`, {}),
    deploy: (id: string, branch: string, snapshot_digest: string) =>
      run(`/tasks/${id}/deploy`, { branch, snapshot_digest }),
    rejectDeployment: (id: string) => run(`/tasks/${id}/reject-deployment`, {}),
  }
}

type Workspace = ReturnType<typeof useTasks>
export function statusLabel(status: string) {
  return status.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase())
}

const terminalStatuses = new Set(['completed', 'failed', 'rejected', 'provider_unavailable', 'limit_reached', 'stopped'])

function TaskActions({ task, workspace, onDeleted }: { task: Task; workspace: Workspace; onDeleted?: () => void }) {
  const terminal = terminalStatuses.has(task.current_status)
  const paused = ['awaiting_clarification', 'awaiting_approval', 'awaiting_commit_approval'].includes(task.current_status)
  const act = async (action: 'stop' | 'delete') => {
    const message = action === 'stop'
      ? 'Stop this task? It cannot be resumed. Existing workspace changes will be kept.'
      : 'Delete this task from history? Its checkpoints will be removed. The isolated workspace will be kept.'
    if (window.confirm(message) && await workspace.manage(task.task_id, action) && action === 'delete') onDeleted?.()
  }
  return <div className="task-actions">
    {!terminal && <button className="secondary task-action" disabled={!!workspace.actionId || task.current_status === 'committing'} onClick={() => void act('stop')}>Stop</button>}
    <button className="secondary task-action danger" disabled={!!workspace.actionId || (!terminal && !paused)}
      title={!terminal && !paused ? 'Stop the task before deleting it' : 'Delete task history'}
      onClick={() => void act('delete')}>Delete</button>
  </div>
}

export function TaskWorkspace({ page, workspace, navigate }: {
  page: 'create' | 'activity' | 'execution'
  workspace: Workspace
  navigate: (page: 'create' | 'activity' | 'execution') => void
}) {
  const [request, setRequest] = useState('')
  const [criteria, setCriteria] = useState('')
  const [deletions, setDeletions] = useState('')
  const [answer, setAnswer] = useState('')
  const { selected: task, busy, error } = workspace
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    const result = await workspace.create(request.trim(), criteria.split('\n').map(s => s.trim()).filter(Boolean),
      deletions.split('\n').map(s => s.trim()).filter(Boolean))
    if (result) { setRequest(''); setCriteria(''); setDeletions(''); navigate('execution') }
  }
  const reply = async (e: FormEvent) => {
    e.preventDefault()
    if (task && await workspace.chat(task.task_id, answer.trim())) setAnswer('')
  }
  return <>
    {page === 'create' && <section className="panel form-panel">
      <h2>Task request</h2><p>Describe the change and how to verify it.</p>
      <form onSubmit={e => void submit(e)}>
        <label htmlFor="request">Coding request</label>
        <textarea id="request" required maxLength={12000} rows={6} value={request} onChange={e => setRequest(e.target.value)} placeholder="Describe the repository change…"/>
        <label htmlFor="criteria">Acceptance criteria · one per line</label>
        <textarea id="criteria" maxLength={6000} rows={3} value={criteria} onChange={e => setCriteria(e.target.value)} placeholder="Describe observable success…"/>
        <label htmlFor="deletions">Explicitly permitted deletions · optional, one path per line</label>
        <textarea id="deletions" maxLength={6000} rows={2} value={deletions} onChange={e => setDeletions(e.target.value)}/>
        <div className="form-footer"><span>{busy ? 'Assessing request and preparing plan…' : 'The model may request clarification.'}</span>
          <button className="primary" disabled={busy || !request.trim() || criteria.split('\n').filter(s => s.trim()).length > 12 || deletions.split('\n').filter(s => s.trim()).length > 20}>Create task</button></div>
      </form>
    </section>}
    {page === 'activity' && <section className="panel form-panel">
      <div className="section-heading"><h2>Task history</h2><button className="secondary" onClick={() => void workspace.refresh()} disabled={workspace.listLoading}>Refresh</button></div>
      {workspace.listLoading && <p>Loading tasks…</p>}
      {workspace.listError && <p className="error-text">{workspace.listError}</p>}
      {!workspace.listLoading && !workspace.listError && !workspace.tasks.length && <p>No tasks yet. Create a request to begin.</p>}
      {workspace.tasks.map(t => <div className="history-row" key={t.task_id}>
        <button className="task-list-row" onClick={() => { void workspace.load(t.task_id); navigate('execution') }}>
          <span>{t.original_request.slice(0, 100)}</span><small>{statusLabel(t.current_status)}</small>
        </button><TaskActions task={t} workspace={workspace}/>
      </div>)}
      <button className="text-button" onClick={() => navigate('create')}>Create a task</button>
    </section>}
    {page === 'execution' && <section className="panel form-panel">
      <button className="text-button" onClick={() => navigate('activity')}>← Task history</button>
      {!task && <p>{workspace.listLoading || busy ? 'Loading task…' : 'No task selected. Open a task from history.'}</p>}
      {task && <>
        <div className="section-heading"><h2>Task execution</h2><span className="badge muted">{statusLabel(task.current_status)}</span></div>
        <TaskActions task={task} workspace={workspace} onDeleted={() => navigate('activity')}/>
        <p className="task-text">{task.original_request}</p>
        <div className="setting-row"><span>Task ID</span><code>{task.task_id.slice(0, 8)}</code></div>
        {task.error && <p className="error-text">{task.error}</p>}
        {!!task.acceptance_criteria.length && <><h3>Acceptance criteria</h3><ul>{task.acceptance_criteria.map((c, i) => <li key={i}>{c}</li>)}</ul></>}
        {task.current_status === 'awaiting_clarification' && <form onSubmit={e => void reply(e)}>
          <h3>Clarification needed</h3><ul>{task.clarification_questions.map((q, i) => <li key={i}>{q}</li>)}</ul>
          <label htmlFor="answer">Your response</label><textarea id="answer" required maxLength={12000} rows={4} value={answer} onChange={e => setAnswer(e.target.value)}/>
          <button className="primary" disabled={busy || !answer.trim()}>{busy ? 'Processing…' : 'Send response'}</button>
        </form>}
        {task.clarifications.map((c, i) => <p className="task-text" key={i}>Clarification {i + 1} · {c}</p>)}
        {task.plan && <><h3>Proposed plan</h3><p>{task.plan.summary}</p><ol>{task.plan.steps.map((s, i) => <li key={i}>
          <strong>{s.title}</strong><p>{s.description}</p><small>Expected outcome · {s.expected_outcome}</small>
        </li>)}</ol></>}
        {task.current_status === 'awaiting_approval' && <div className="form-footer">
          <span>Approval starts analysis and, when enabled, isolated implementation.</span>
          <button className="primary" disabled={busy} onClick={() => void workspace.decide(task.task_id, true)}>Approve plan</button>
          <button className="secondary" disabled={busy} onClick={() => void workspace.decide(task.task_id, false)}>Reject</button>
        </div>}
        {task.execution && <div>
          <h3>Execution report</h3>
          <p>Repairs · {task.execution.repair_attempts} · Branch · {task.execution.branch ?? 'Unavailable'}</p>
          {task.execution.git_note && <p>{task.execution.git_note}</p>}
          {task.execution.commit && <p>Commit · <code>{task.execution.commit}</code></p>}
          <h4>Changed files</h4><ul>{task.execution.changed_files.map(p => <li key={p}>{p}</li>)}</ul>
          {task.execution.history.map((event, i) => <details key={i}>
            <summary>{event.agent} · {event.status} · {event.duration_seconds.toFixed(1)}s</summary>
            <p>{event.error ?? event.result?.summary}</p>
            {event.llm_requests?.map((r, j) => <p key={j}>
              {r.stage} · {r.status} · {r.estimated_input_tokens} input tokens estimated ·
              {' '}{r.token_budget} budget · {r.output_allowance} output · {r.file_count} files ·
              {' '}{r.retry_attempts} retries{r.provider_error ? ` · ${r.provider_error}` : ''}
            </p>)}
            {!!event.result?.implementation_tasks?.length && <ol>
              {event.result.implementation_tasks.map((t, j) => <li key={j}>{t}</li>)}
            </ol>}
            {event.result?.test && <><p>Exit code · {event.result.test.exit_code ?? 'Unavailable'}
              {event.result.test.timed_out && ' · Timed out'}</p>
              <pre>{event.result.test.stdout}</pre><pre>{event.result.test.stderr}</pre>
              <p>{event.result.test.error}</p></>}
            {event.result?.review?.findings.map((f, j) => <p key={j}>{f.severity} · {f.path} · {f.description}</p>)}
          </details>)}
          {task.execution.diff && task.current_status !== 'awaiting_commit_approval' &&
            <details><summary>Review diff</summary><pre>{task.execution.diff}</pre></details>}
          {task.execution.deployment && <div>
            <h4>Deployment · {task.execution.deployment.status}</h4>
            {task.execution.deployment.branch && <p>Branch · <code>{task.execution.deployment.branch}</code></p>}
            {task.execution.deployment.commit && <p>Commit · <code>{task.execution.deployment.commit}</code></p>}
            {task.execution.deployment.url && <a href={task.execution.deployment.url} target="_blank"
              rel="noopener noreferrer">Open GitHub branch</a>}
            {task.execution.deployment.error && <p className="error-text">{task.execution.deployment.error}</p>}
          </div>}
        </div>}
        {task.current_status === 'awaiting_commit_approval' && task.execution &&
          <DeploymentApproval key={task.task_id} execution={task.execution} busy={busy}
            onApprove={branch => void workspace.deploy(task.task_id, branch, task.execution!.snapshot_digest)}
            onReject={() => void workspace.rejectDeployment(task.task_id)}/>}
        {task.agent_results.map((r, i) => <div key={i}><h3>Development analysis · {r.source}</h3><p>{r.analysis.approach}</p>
          {(['affected_areas', 'risks', 'verification'] as const).map(k => <div key={k}><h4>{statusLabel(k)}</h4><ul>{r.analysis[k].map((v, j) => <li key={j}>{v}</li>)}</ul></div>)}
        </div>)}
        {!!Object.keys(task.token_usage).length && <p>Reported tokens · {task.token_usage.total_tokens ?? 'Unavailable'}</p>}
        <button className="text-button" disabled={busy} onClick={() => void workspace.load(task.task_id)}>Refresh task</button>
      </>}
    </section>}
    {error && <p className="error-text" role="alert">{error}</p>}
  </>
}
