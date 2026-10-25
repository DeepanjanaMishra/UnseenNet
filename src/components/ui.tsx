import { ArrowUpRight, Search } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Flow } from '../types'

export const Badge = ({ status }: { status: string }) => <span className={`badge ${status === 'Potential Anomaly' ? 'danger' : status === 'Normal' ? 'success' : 'warn'}`}>{status}</span>

export function Metric({ label, value, detail, accent = 'cyan', icon }: { label: string; value: string; detail: string; accent?: string; icon?: ReactNode }) {
  return <article className={`metric ${accent}`}><div className="metric-top"><span>{label}</span>{icon && <i className="metric-icon">{icon}</i>}</div><strong>{value}</strong><small>{detail}</small></article>
}

export function Section({ title, action, children, description = 'Live telemetry · Demo mode' }: { title: string; action?: ReactNode; children: ReactNode; description?: string }) {
  return <section className="panel"><div className="panel-head"><div><h2>{title}</h2><p>{description}</p></div>{action}</div>{children}</section>
}

export function FlowTable({ flows, compact = false }: { flows: Flow[]; compact?: boolean }) {
  return <div className="table-wrap"><table><thead><tr><th>Flow ID</th><th>Timestamp</th><th>Source</th><th>Destination</th><th>Error</th><th>Classification</th>{!compact && <th>Bytes</th>}</tr></thead><tbody>{flows.map(f => <tr key={f.id}><td className="mono">{f.id}</td><td>{f.time}</td><td>{f.source}</td><td>{f.destination}</td><td className={f.error > .0184 ? 'red mono' : 'mono'}>{f.error.toFixed(4)}</td><td><Badge status={f.status}/></td>{!compact && <td>{f.bytes.toLocaleString()}</td>}</tr>)}</tbody></table></div>
}

export function Empty({ text }: { text: string }) { return <div className="empty"><Search size={25}/><p>{text}</p></div> }
export const LinkButton = ({ children }: { children: ReactNode }) => <button className="text-button">{children}<ArrowUpRight size={15}/></button>
