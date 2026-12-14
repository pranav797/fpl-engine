import { useEffect, useMemo, useState } from 'react'

type Transfer = { out: number; in: number; why: string }
type Plan = { gw: number; xi: number[]; bench: number[]; captain: number; vice: number }
type Option = {
  transfers: Transfer[]; hits: number; xp_next_gw: number; gain_vs_hold: number
  xp_horizon: number; captain: string; plans: Plan[]
}
type Rec = {
  gw: number; bank: number; ft: number; hold_xp: number
  names: Record<string, string>; positions: Record<string, string>; options: Option[]
}
type Player = {
  element: number; web_name: string; position: string; team_name: string; now_cost: number
  status: string; selected_by_percent: number; xp: number; xp_next: number
}
type BacktestRow = { season: string; strategy: string; gw: number; points: number; cumulative: number }

const POSITIONS = ['GKP', 'DEF', 'MID', 'FWD']

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url)
  const body = await r.json()
  if (!r.ok) throw new Error(body.detail ?? r.statusText)
  return body
}

export default function App() {
  const [tab, setTab] = useState<'plan' | 'players' | 'backtest'>('plan')
  return (
    <main>
      <h1>FPL Intelligence</h1>
      <nav role="tablist">
        {(['plan', 'players', 'backtest'] as const).map(t => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
            {{ plan: 'My plan', players: 'Players', backtest: 'Backtest' }[t]}
          </button>
        ))}
      </nav>
      {tab === 'plan' && <PlanTab />}
      {tab === 'players' && <PlayersTab />}
      {tab === 'backtest' && <BacktestTab />}
    </main>
  )
}

function PlanTab() {
  const [entry, setEntry] = useState(localStorage.getItem('entry') ?? '')
  const [horizon, setHorizon] = useState(5)
  const [risk, setRisk] = useState(0)
  const [rec, setRec] = useState<Rec | null>(null)
  const [pick, setPick] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function run(e: React.FormEvent) {
    e.preventDefault()
    localStorage.setItem('entry', entry)
    setBusy(true); setError(''); setRec(null)
    try {
      setRec(await get<Rec>(`/api/recommend/${entry}?horizon=${horizon}&risk=${risk}`)); setPick(0)
    } catch (err) { setError(String((err as Error).message)) }
    setBusy(false)
  }

  const opt = rec?.options[pick]
  const n = (id: number) => rec!.names[id]
  return (
    <>
      <form className="card row" onSubmit={run}>
        <label>FPL team ID
          <input required inputMode="numeric" pattern="[0-9]+" value={entry}
                 onChange={e => setEntry(e.target.value)} />
        </label>
        <label>Horizon (GWs)
          <select value={horizon} onChange={e => setHorizon(+e.target.value)}>
            {[1, 2, 3, 4, 5].map(h => <option key={h}>{h}</option>)}
          </select>
        </label>
        <label>Risk aversion: {risk.toFixed(2)}
          <input type="range" min={0} max={2} step={0.25} value={risk}
                 onChange={e => setRisk(+e.target.value)} />
        </label>
        <button className="primary" disabled={busy}>{busy ? 'Optimizing…' : 'Get plan'}</button>
      </form>
      <p className="muted" aria-live="polite">
        {busy && 'Solving 5 optimizations in parallel. This takes about 30 seconds.'}
      </p>
      {error && <p className="error" role="alert">{error}</p>}
      {rec && opt && (
        <>
          <p>
            GW{rec.gw} · £{(rec.bank / 10).toFixed(1)}m in the bank · {rec.ft} free transfer{rec.ft === 1 ? '' : 's'} ·
            keeping your team scores <b>{rec.hold_xp.toFixed(1)} xP</b>
          </p>
          <div className="options">
            {rec.options.map((o, i) => (
              <button key={i} aria-pressed={i === pick} onClick={() => setPick(i)}>
                <b>{o.transfers.length ? `${o.transfers.length} transfer${o.transfers.length > 1 ? 's' : ''}` : 'Roll'}</b>
                {o.hits > 0 && ` (−${4 * o.hits})`}<br />
                <span className="gain">{o.gain_vs_hold >= 0 ? '+' : ''}{o.gain_vs_hold.toFixed(1)}</span>
                <span className="muted"> this GW · {o.xp_horizon.toFixed(0)} xP over {o.plans.length}</span>
              </button>
            ))}
          </div>
          <div className="grid2">
            <section className="card" aria-label="Transfers">
              {opt.transfers.length === 0 && <p>No transfers: bank the free transfer.</p>}
              {opt.transfers.map(t => (
                <div className="transfer" key={t.in}>
                  <b>{n(t.out)} → {n(t.in)}</b>
                  <div className="muted">{t.why}</div>
                </div>
              ))}
              <div className="transfer"><b>Captain</b><div className="muted">{opt.captain}</div></div>
            </section>
            <Pitch plan={opt.plans[0]} name={n} pos={id => rec.positions[id]} />
          </div>
        </>
      )}
    </>
  )
}

function Pitch({ plan, name, pos }: { plan: Plan; name: (id: number) => string; pos: (id: number) => string }) {
  const tag = (id: number) => id === plan.captain ? ' (C)' : id === plan.vice ? ' (V)' : ''
  return (
    <section className="pitch" aria-label={`Starting XI for GW${plan.gw}`}>
      {POSITIONS.map(p => (
        <div className="line" key={p}>
          {plan.xi.filter(id => pos(id) === p).map(id => (
            <span className="shirt" key={id}>{name(id)}<b>{tag(id)}</b></span>
          ))}
        </div>
      ))}
      <div className="line bench" aria-label="Bench">
        {plan.bench.map(id => <span className="shirt muted" key={id}>{name(id)}</span>)}
      </div>
    </section>
  )
}

function PlayersTab() {
  const [rows, setRows] = useState<Player[]>([])
  const [pos, setPos] = useState('')
  const [q, setQ] = useState('')
  const [error, setError] = useState('')
  useEffect(() => { get<Player[]>('/api/players').then(setRows, e => setError(e.message)) }, [])
  const shown = rows.filter(r => (!pos || r.position === pos)
    && r.web_name.toLowerCase().includes(q.toLowerCase())).slice(0, 100)
  return (
    <div className="card">
      <div className="row">
        <label>Search<input value={q} onChange={e => setQ(e.target.value)} /></label>
        <label>Position
          <select value={pos} onChange={e => setPos(e.target.value)}>
            <option value="">All</option>
            {POSITIONS.map(p => <option key={p}>{p}</option>)}
          </select>
        </label>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      <table>
        <thead><tr>
          <th>Player</th><th>Team</th><th>Pos</th><th className="num">Price</th>
          <th className="num">xP next GW</th><th className="num">xP next 5</th><th className="num">Owned</th>
        </tr></thead>
        <tbody>
          {shown.map(r => (
            <tr key={r.element}>
              <td>{r.web_name}{r.status !== 'a' && <span className="flag" title="Flagged"> ⚠ flagged</span>}</td>
              <td>{r.team_name}</td><td>{r.position}</td>
              <td className="num">£{(r.now_cost / 10).toFixed(1)}m</td>
              <td className="num">{r.xp_next.toFixed(1)}</td>
              <td className="num">{r.xp.toFixed(1)}</td>
              <td className="num">{r.selected_by_percent.toFixed(1)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function BacktestTab() {
  const [rows, setRows] = useState<BacktestRow[]>([])
  const [season, setSeason] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    get<BacktestRow[]>('/api/backtest').then(r => {
      setRows(r); setSeason(r.at(-1)?.season ?? '')
    }, e => setError(e.message))
  }, [])
  const seasons = [...new Set(rows.map(r => r.season))]
  const totals = useMemo(() => {
    const t = new Map<string, { total: number; gws: number }>()
    for (const r of rows.filter(r => r.season === season)) {
      const v = t.get(r.strategy) ?? { total: 0, gws: 0 }
      t.set(r.strategy, { total: v.total + r.points, gws: v.gws + 1 })
    }
    return [...t].map(([strategy, v]) => ({ strategy, ...v })).sort((a, b) => b.total - a.total)
  }, [rows, season])
  const max = Math.max(...totals.map(t => t.total), 1)
  if (error) return <p className="error" role="alert">{error}</p>
  return (
    <div className="card">
      <div className="row">
        <label>Season
          <select value={season} onChange={e => setSeason(e.target.value)}>
            {seasons.map(s => <option key={s}>{s}</option>)}
          </select>
        </label>
      </div>
      <h2>Total points by strategy</h2>
      <p className="muted">Each strategy replayed GW by GW with only pre-deadline information, scored on real points.</p>
      <div className="bars" role="list">
        {totals.map(t => (
          <div role="listitem" key={t.strategy} className={`bar${t.strategy.startsWith('engine') ? ' hl' : ''}`}
               title={`${t.strategy}: ${t.total.toFixed(0)} pts over ${t.gws} GWs (${(t.total / t.gws).toFixed(1)}/GW)`}>
            <span>{t.strategy}</span>
            <span className="track">
              <span className="fill" style={{ width: `${(t.total / max) * 85}%` }} />
              <span className="v">{t.total.toFixed(0)}</span>
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}
