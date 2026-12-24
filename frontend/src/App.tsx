import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { statusLabel, TaskWorkspace, useTasks } from './tasks'

type IconName = 'grid' | 'message' | 'activity' | 'settings' | 'layers' | 'code' | 'test' | 'deploy' | 'pulse' | 'database' | 'cache' | 'arrow' | 'branch' | 'refresh' | 'terminal' | 'clock' | 'spark' | 'chevron'

const paths: Record<IconName, ReactNode> = {
  grid: <><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></>,
  message: <path d="M21 11a8 8 0 0 1-8 8H8l-5 3V11a9 9 0 0 1 18 0Z"/>,
  activity: <><path d="M3 12h4l3-8 4 16 3-8h4"/></>,
  settings: <><circle cx="12" cy="12" r="3"/><path d="m10 3 4 0 1 3 3 1 3 3-2 3 0 3-3 2-2 3h-4l-1-3-3-1-3-3 2-3 0-3 3-2Z"/></>,
  layers: <><path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/></>,
  code: <><path d="m8 7-5 5 5 5m8-10 5 5-5 5m-3-13-2 16"/></>,
  test: <><path d="M9 3h6m-5 0v7l-6 8a2 2 0 0 0 2 3h12a2 2 0 0 0 2-3l-6-8V3M7 15h10"/></>,
  deploy: <><path d="M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5"/></>,
  pulse: <><path d="M3 12h4l3-6 4 12 3-6h4"/><circle cx="12" cy="12" r="10"/></>,
  database: <><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/></>,
  cache: <path d="m13 2-9 12h7l-1 8 10-13h-8l1-7Z"/>,
  arrow: <path d="M4 12h15m-6-6 6 6-6 6"/>,
  branch: <><circle cx="6" cy="4" r="2"/><circle cx="6" cy="20" r="2"/><circle cx="18" cy="5" r="2"/><path d="M6 6v12m12-11c0 6-12 3-12 9"/></>,
  refresh: <><path d="M20 8a8 8 0 0 0-14-2L3 9m0-5v5h5m-4 7a8 8 0 0 0 14 2l3-3m0 5v-5h-5"/></>,
  terminal: <><rect x="3" y="4" width="18" height="16" rx="3"/><path d="m7 9 3 3-3 3m6 0h4"/></>,
  clock: <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l4 2"/></>,
  spark: <path d="m12 2 2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5L12 2Z"/>,
  chevron: <path d="m9 6 6 6-6 6"/>,
}

function Icon({ name, size = 19 }: { name: IconName; size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>
}

type Service = { status: 'healthy' | 'unavailable'; latency_ms: number | null }
type Status = { status: 'healthy' | 'degraded'; checked_at: string; services: Record<string, Service> }
type Page = 'overview' | 'create' | 'activity' | 'execution' | 'system' | 'settings'
const navigation: { id: Page; label: string; icon: IconName }[] = [
  { id: 'overview', label: 'Overview', icon: 'grid' },
  { id: 'create', label: 'New task', icon: 'message' },
  { id: 'activity', label: 'Task activity', icon: 'activity' },
  { id: 'system', label: 'System status', icon: 'pulse' },
  { id: 'settings', label: 'Settings', icon: 'settings' },
]
const agents: { name: string; description: string; icon: IconName; color: string }[] = [
  { name: 'Orchestrator', description: 'Planning & coordination', icon: 'layers', color: 'violet' },
  { name: 'Development', description: 'Code & repository changes', icon: 'code', color: 'blue' },
  { name: 'Testing', description: 'Validation & quality gates', icon: 'test', color: 'teal' },
  { name: 'Deployment', description: 'Preview & release', icon: 'deploy', color: 'amber' },
]

function currentPage(): Page {
  const hash = window.location.hash.slice(1)
  if (hash === 'execution') return 'execution'
  return navigation.some(item => item.id === hash) ? hash as Page : 'overview'
}

function WorkflowGraphic() {
  return <svg className="workflow-graphic" viewBox="0 0 330 150" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="line" x1="0" y1="0" x2="330" y2="150"><stop stopColor="#a391ff"/><stop offset="1" stopColor="#5544a5"/></linearGradient>
      <pattern id="dots" width="13" height="13" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" fill="#9688da" opacity=".26"/></pattern>
    </defs>
    <rect width="330" height="150" fill="url(#dots)"/>
    <g stroke="url(#line)" strokeWidth="1.5" opacity=".8"><path d="M67 75h40q12 0 12-12V37q0-12 12-12h30M107 75q12 0 12 12v26q0 12 12 12h30M67 75h94M203 25h25q13 0 13 13v25q0 12 12 12h20M203 75h70M203 125h25q13 0 13-13V87q0-12 12-12h20"/></g>
    <g fill="#27223f" stroke="#8f7ce7" strokeWidth="1.5"><rect x="24" y="54" width="43" height="43" rx="10"/><rect x="160" y="5" width="43" height="40" rx="9"/><rect x="160" y="55" width="43" height="40" rx="9"/><rect x="160" y="105" width="43" height="40" rx="9"/><rect x="272" y="54" width="43" height="43" rx="10"/></g>
    <g stroke="#c8bdff" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d="m45 62 12 7-12 7-12-7 12-7Zm-12 12 12 7 12-7m-24 5 12 7 12-7"/><path d="m174 19-5 6 5 6m14-12 5 6-5 6m-5-15-4 18"/><path d="m175 64 13 0m-10 0v8l-6 9h18l-6-9v-8"/><path d="M181 114v20m-7-12 7-8 7 8"/><path d="m285 75 6 6 12-14"/></g>
  </svg>
}

function Badge({ children, tone = 'muted' }: { children: ReactNode; tone?: string }) {
  return <span className={`badge ${tone}`}><span className="dot"/>{children}</span>
}

export function App() {
  const [page, setPage] = useState<Page>(currentPage)
  const [status, setStatus] = useState<Status | null>(null)
  const [error, setError] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const workspace = useTasks()
  const refresh = useCallback(async (signal?: AbortSignal) => {
    setRefreshing(true)
    try {
      const response = await fetch('/api/v1/system/status', { signal })
      if (!response.ok) throw new Error('Status unavailable')
      const data = await response.json() as Status
      if (!data.services?.postgres || !data.services?.redis) throw new Error('Invalid status')
      setStatus(data); setError(false)
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) { setError(true); setStatus(null) }
    } finally { if (!signal?.aborted) setRefreshing(false) }
  }, [])
  useEffect(() => {
    const onHash = () => setPage(currentPage())
    window.addEventListener('hashchange', onHash)
    const controller = new AbortController()
    void refresh(controller.signal)
    const timer = window.setInterval(() => void refresh(controller.signal), 30000)
    return () => { window.removeEventListener('hashchange', onHash); window.clearInterval(timer); controller.abort() }
  }, [refresh])
  const navigate = (target: Page) => { window.location.hash = target; setPage(target) }
  const healthy = status?.status === 'healthy'
  const overall = error ? 'API unreachable' : !status ? 'Checking' : healthy ? 'Operational' : 'Degraded'
  const tone = error || (status && !healthy) ? 'warning' : healthy ? 'good' : 'muted'
  const title = page === 'execution' ? 'Execution details' : navigation.find(item => item.id === page)!.label

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Icon name="terminal" size={23}/></div><div><strong>Forge</strong><small>Agent workspace</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      <nav aria-label="Workspace navigation">{navigation.map(item => {
        const selected = page === item.id || (page === 'execution' && item.id === 'activity')
        return <button key={item.id} className={`nav-item ${selected ? 'selected' : ''}`} aria-label={item.label} title={item.label} aria-current={selected ? 'page' : undefined} onClick={() => navigate(item.id)}><Icon name={item.icon}/><span>{item.label}</span>{selected && <i/>}</button>
      })}</nav>
      <div className="sidebar-bottom"><div className="workspace-icon"><Icon name="branch" size={17}/></div><div><strong>Local workspace</strong><small>Planning · v0.2</small></div></div>
    </aside>
    <div className="main-area">
      <header className="topbar"><div className="crumb">Workspace <Icon name="chevron" size={14}/> <span>{title}</span></div><Badge tone={tone}>{overall}</Badge></header>
      <main className="content">
        {page === 'overview' && <>
          <div className="page-heading"><div><div className="eyebrow"><span className="eyebrow-line"/> CONTROL CENTER</div><h1>Workspace overview</h1><p>Monitor your coding agents and system infrastructure.</p></div><button className="primary" onClick={() => navigate('create')}><Icon name="message" size={17}/> New task</button></div>
          <section className="hero"><div className="hero-copy"><div className="hero-tag"><Icon name="spark" size={14}/> AGENT WORKSPACE</div><h2>Multi-Agent Coding System</h2><p>Plan coding tasks and review development analysis.</p><div className="hero-meta"><Icon name="branch" size={15}/> Local environment <span>·</span> Planning phase</div></div><WorkflowGraphic/></section>
          <section className="section"><div className="section-heading"><div><div className="section-kicker">01 / AGENTS</div><h2>Agent roster</h2></div><span className="count">4 agents</span></div>
            <div className="agent-grid">{agents.map((agent, index) => <article className="agent-card" key={agent.name}><div className="card-top"><div className={`icon-box ${agent.color}`}><Icon name={agent.icon} size={21}/></div><Badge>{index < 2 ? 'Planning' : 'Planned'}</Badge></div><h3>{agent.name}</h3><p>{agent.description}</p></article>)}</div>
          </section>
          <section className="section lower-grid">
            <div><div className="section-heading"><div><div className="section-kicker">02 / INFRASTRUCTURE</div><h2>System health</h2></div><button className="icon-button" aria-label="Refresh system health" onClick={() => void refresh()} disabled={refreshing}><Icon name="refresh" size={17}/></button></div>
              <div className="panel health-panel">{error ? <p className="error-text">Cannot reach the backend. Check the API connection.</p> : !status ? <p>Checking infrastructure…</p> : <>
                <HealthRow icon="database" name="PostgreSQL" detail="Persistent storage" service={status.services.postgres}/>
                <HealthRow icon="cache" name="Redis" detail="Session infrastructure" service={status.services.redis}/>
                <div className="checked"><Icon name="clock" size={14}/> Checked {new Date(status.checked_at).toLocaleTimeString()}</div>
              </>}</div>
            </div>
            <div><div className="section-heading"><div><div className="section-kicker">03 / WORK</div><h2>Recent activity</h2></div><button className="text-button" onClick={() => navigate('activity')}>View all <Icon name="arrow" size={15}/></button></div>
              <div className="panel">{workspace.listLoading ? <p>Loading activity…</p> : workspace.listError ? <p className="error-text">{workspace.listError}</p> : workspace.tasks.length ? workspace.tasks.slice(0, 4).map(task => <button className="task-list-row" key={task.task_id} onClick={() => { void workspace.load(task.task_id); navigate('execution') }}><span>{task.original_request.slice(0, 75)}</span><small>{statusLabel(task.current_status)}</small></button>) : <div className="empty-panel"><div className="empty-icon"><Icon name="activity" size={22}/></div><strong>No tasks yet</strong><p>Create a task to start planning.</p></div>}</div>
            </div>
          </section>
        </>}
        {(page === 'create' || page === 'activity' || page === 'execution') && <>
          <PageHeading kicker="WORKSPACE / TASKS" title={page === 'create' ? 'New task' : page === 'activity' ? 'Task activity' : 'Execution details'} description="Review requests, plans and development analysis."/>
          <TaskWorkspace page={page} workspace={workspace} navigate={navigate}/>
        </>}
        {page === 'system' && <><PageHeading kicker="WORKSPACE / INFRASTRUCTURE" title="System status" description="Inspect the API and its connected services."/><section className="panel form-panel"><div className="section-heading"><h2>Service health</h2><button className="secondary" onClick={() => void refresh()} disabled={refreshing}><Icon name="refresh" size={16}/> Refresh</button></div>
          {(status || error) && <HealthRow icon="terminal" name="Backend API" detail="Status endpoint connection" service={{ status: status ? 'healthy' : 'unavailable', latency_ms: null }}/>}
          {error && <p className="error-text">Cannot reach the backend. Infrastructure status is unknown.</p>}
          {status && <><HealthRow icon="database" name="PostgreSQL" detail="Persistent storage" service={status.services.postgres}/><HealthRow icon="cache" name="Redis" detail="Session infrastructure" service={status.services.redis}/><div className="checked"><Icon name="clock" size={14}/> Checked {new Date(status.checked_at).toLocaleString()}</div></>}
          {!status && !error && <p>Checking infrastructure…</p>}
        </section></>}
        {page === 'settings' && <><PageHeading kicker="WORKSPACE / CONFIGURATION" title="Settings" description="Inspect the current workspace configuration."/><section className="panel form-panel"><h2>Connection settings</h2><p>Configuration is managed through environment variables.</p><div className="setting-row"><span>API endpoint</span><code>/api/v1</code></div><div className="setting-row"><span>Health refresh</span><code>30 seconds</code></div><div className="setting-row"><span>Workspace</span><code>Local</code></div></section></>}
        <footer className="footer"><span>FORGE / AGENT WORKSPACE</span><span>Planning release</span></footer>
      </main>
    </div>
  </div>
}

function HealthRow({ icon, name, detail, service }: { icon: IconName; name: string; detail: string; service: Service }) {
  return <div className="health-row"><div className="service-icon"><Icon name={icon} size={18}/></div><div className="service-name"><strong>{name}</strong><small>{detail}</small></div><div className="service-state"><Badge tone={service.status === 'healthy' ? 'good' : 'warning'}>{service.status === 'healthy' ? 'Healthy' : 'Unavailable'}</Badge>{service.latency_ms !== null && <small>{service.latency_ms} ms</small>}</div></div>
}

function PageHeading({ kicker, title, description }: { kicker: string; title: string; description: string }) {
  return <div className="page-heading"><div><div className="eyebrow"><span className="eyebrow-line"/>{kicker}</div><h1>{title}</h1><p>{description}</p></div></div>
}
