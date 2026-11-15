import { Download, Search, Upload } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { fetchEvaluationSummary, getLastAnalysisResult } from '../services/api'
import type { Flow } from '../types'
import { Badge, Empty, Section } from '../components/ui'

export default function Anomalies() {
  const latest = getLastAnalysisResult()
  const [threshold, setThreshold] = useState<number>(latest?.threshold ?? 0)
  const [term, setTerm] = useState('')

  useEffect(() => {
    if (!latest) {
      fetchEvaluationSummary()
        .then(s => setThreshold(s.threshold))
        .catch(() => {})
    }
  }, [latest])

  const allFlows = latest?.flows ?? []
  const flows = useMemo(
    () =>
      allFlows
        .filter(f => f.status !== 'Normal' && `${f.id} ${f.source} ${f.destination}`.toLowerCase().includes(term.toLowerCase()))
        .sort((a, b) => b.error - a.error),
    [allFlows, term]
  )

  const [chosen, setChosen] = useState<Flow | undefined>(flows[0])

  useEffect(() => {
    setChosen(flows[0])
  }, [flows])

  const exportCsv = () => {
    const rows = [
      'flow_id,source,destination,protocol,reconstruction_error,threshold,status',
      ...flows.map(f => `${f.id},${f.source},${f.destination},${f.protocol},${f.error},${threshold},${f.status}`),
    ]
    const url = URL.createObjectURL(new Blob([rows.join('\n')], { type: 'text/csv' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'unseennet-potential-anomalies.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  const maxScale = Math.max(threshold * 4, chosen?.error ?? 0.001, 0.001)

  return (
    <div className="page">
      <div className="page-top">
        <p>Prioritised by reconstruction error for detecting previously unseen attack patterns.</p>
        <div style={{ display: 'flex', gap: '10px' }}>
          <Link to="/analyze" className="button small">
            <Upload size={15} /> Analyse CSV
          </Link>
          <button className="button ghost small" onClick={exportCsv} disabled={!flows.length}>
            <Download size={15} /> Export CSV
          </button>
        </div>
      </div>

      <div className="investigate-grid">
        <Section title="Potential anomalies" description={`Ranked by reconstruction error (threshold: ${threshold.toFixed(6)} MSE)`}>
          <div className="table-tools">
            <div className="search">
              <Search size={16} />
              <input
                aria-label="Search potential anomalies"
                value={term}
                onChange={e => setTerm(e.target.value)}
                placeholder="Search label, port, or flow ID"
              />
            </div>
            <span>{flows.length} records</span>
          </div>
          {flows.length ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Flow</th>
                    <th>Source / Label</th>
                    <th>Destination</th>
                    <th>Error (MSE) ↓</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {flows.map(f => (
                    <tr
                      className={chosen?.id === f.id ? 'selected' : ''}
                      onClick={() => setChosen(f)}
                      key={f.id}
                      tabIndex={0}
                      onKeyDown={e => {
                        if (e.key === 'Enter' || e.key === ' ') setChosen(f)
                      }}
                    >
                      <td className="mono">{f.id}</td>
                      <td>{f.source}</td>
                      <td>{f.destination}</td>
                      <td className="red mono">{f.error.toFixed(6)}</td>
                      <td>
                        <Badge status={f.status} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty
              text={
                latest
                  ? 'No potential anomalies match this search.'
                  : 'Upload and run anomaly detection on a CSV in the Traffic Analysis tab to inspect anomalous flows here.'
              }
            />
          )}
        </Section>

        <Section title="Record investigation" description="Select a record to inspect its threshold comparison">
          {chosen ? (
            <div className="details">
              <Badge status={chosen.status} />
              <h3>{chosen.id}</h3>
              <p>
                This flow exceeded the validation reconstruction-error threshold ({threshold.toFixed(6)} MSE) by{' '}
                <b>{(chosen.error - threshold).toFixed(6)} MSE</b>. Its feature pattern differs substantially from the model&apos;s learned benign baseline.
              </p>
              <div className="threshold" aria-label={`Reconstruction error ${chosen.error.toFixed(6)} against threshold ${threshold.toFixed(6)}`}>
                <span>0</span>
                <div>
                  <i style={{ width: `${Math.min(100, (chosen.error / maxScale) * 100)}%` }} />
                  <b style={{ left: `${Math.min(95, (threshold / maxScale) * 100)}%` }}>Threshold</b>
                </div>
                <span>{maxScale.toFixed(4)}</span>
              </div>
              <dl>
                <dt>Source / label</dt>
                <dd>
                  {chosen.source} → {chosen.destination}
                </dd>
                <dt>Protocol</dt>
                <dd>{chosen.protocol}</dd>
                <dt>Flow duration</dt>
                <dd>{chosen.duration}s</dd>
                <dt>Bytes transferred</dt>
                <dd>{chosen.bytes.toLocaleString()}</dd>
                <dt>Reconstruction error</dt>
                <dd className="red">{chosen.error.toFixed(6)} MSE</dd>
              </dl>
              <div className="explanation">
                <b>Why it was flagged</b>
                <p>
                  Observed feature values could not be accurately reconstructed by the 64-32-16 benign-traffic representation, indicating a potential anomaly or previously unseen attack pattern.
                </p>
              </div>
            </div>
          ) : (
            <Empty text="Select a flagged flow from the table to inspect its reconstruction error details." />
          )}
        </Section>
      </div>
    </div>
  )
}
