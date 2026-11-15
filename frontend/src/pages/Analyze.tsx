import { CheckCircle2, Database, Download, FileUp, LoaderCircle, Radio, Trash2, UploadCloud, Wifi, XCircle } from 'lucide-react'
import { ChangeEvent, DragEvent, useEffect, useState } from 'react'
import { analyseTraffic, clearLiveFlows, fetchLiveFlows, fetchSampleCsvFile, triggerLiveBurst } from '../services/api'
import type { AnalysisResult } from '../types'
import { Badge, FlowTable, Section } from '../components/ui'

function parseCsv(text: string) {
  const lines = text.trim().split(/\r?\n/)
  if (lines.length < 2) throw new Error('The CSV needs a header and at least one data row.')
  const headers = lines[0].split(',').map(x => x.trim())
  return {
    headers,
    rows: lines
      .slice(1, 101)
      .filter(Boolean)
      .map(line => Object.fromEntries(headers.map((h, i) => [h, line.split(',')[i]?.trim() ?? '']))),
    total: lines.length - 1,
  }
}

export default function Analyze() {
  const [file, setFile] = useState<File>()
  const [preview, setPreview] = useState<{ headers: string[]; rows: Record<string, string>[]; total: number }>()
  const [result, setResult] = useState<AnalysisResult>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [liveActive, setLiveActive] = useState(true)
  const [hostIp, setHostIp] = useState('10.12.21.83')

  // Poll live Wi-Fi / Hotspot flows when Live Monitor is active
  useEffect(() => {
    if (!liveActive) return
    let mounted = true
    const poll = async () => {
      try {
        const state = await fetchLiveFlows()
        if (!mounted) return
        setHostIp(state.host_ip)
        if (state.flows.length > 0) {
          setResult({ threshold: state.threshold, flows: state.flows })
        }
      } catch {
        /* ignore transient polling errors */
      }
    }
    poll()
    const timer = window.setInterval(poll, 1500)
    return () => {
      mounted = false
      window.clearInterval(timer)
    }
  }, [liveActive])

  const accept = async (f?: File) => {
    setError('')
    setResult(undefined)
    if (!f) return
    if (!f.name.toLowerCase().endsWith('.csv')) return setError('Please select a CSV file.')
    try {
      setFile(f)
      setPreview(parseCsv(await f.text()))
    } catch (e) {
      setFile(undefined)
      setPreview(undefined)
      setError(e instanceof Error ? e.message : 'Unable to read CSV.')
    }
  }

  const run = async () => {
    if (!file || !preview) return
    setLoading(true)
    setError('')
    try {
      setResult(await analyseTraffic(file, preview.rows))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Analysis could not be completed.')
    } finally {
      setLoading(false)
    }
  }

  const loadRealSample = async () => {
    setError('')
    setLoading(true)
    try {
      const sampleFile = await fetchSampleCsvFile()
      await accept(sampleFile)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load real CICIDS2017 sample.')
    } finally {
      setLoading(false)
    }
  }

  const sendBurst = async (mode: string) => {
    setError('')
    try {
      const state = await triggerLiveBurst(mode, 5)
      setHostIp(state.host_ip)
      setResult({ threshold: state.threshold, flows: state.flows })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not trigger live traffic burst.')
    }
  }

  const clearLive = async () => {
    setError('')
    try {
      await clearLiveFlows()
      setResult(undefined)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not clear live flows.')
    }
  }

  const download = () => {
    if (!result) return
    const content = [
      'flow_id,timestamp,source_ip_and_label,destination,reconstruction_error,threshold,status',
      ...result.flows.map(f => `${f.id},${f.time},${f.source},${f.destination},${f.error},${result.threshold},${f.status}`),
    ].join('\n')
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([content], { type: 'text/csv' }))
    a.download = 'unseennet-results.csv'
    a.click()
    URL.revokeObjectURL(a.href)
  }

  return (
    <div className="page">
      <div className="page-top">
        <div>
          <p>Live Wi-Fi / Hotspot traffic capture and CSV anomaly scoring against previously unseen attack patterns.</p>
        </div>
      </div>

      <Section
        title="Live Wi-Fi / Hotspot traffic capture (Two-Laptop Demo)"
        description={`Listening on http://${hostIp}:8000 · Open http://${hostIp}:8000/remote on Laptop 2 to send live traffic`}
        action={
          <div style={{ display: 'flex', gap: '8px' }}>
            <button type="button" className={liveActive ? 'button small' : 'button ghost small'} onClick={() => setLiveActive(!liveActive)}>
              <Radio size={15} /> {liveActive ? 'Live Monitor: ON' : 'Live Monitor: OFF'}
            </button>
            <button type="button" className="button ghost small" onClick={clearLive}>
              <Trash2 size={15} /> Clear
            </button>
          </div>
        }
      >
        <p style={{ fontSize: '12px', color: '#9ab0ca', marginBottom: '12px' }}>
          <Wifi size={14} style={{ verticalAlign: 'middle', marginRight: '6px', color: '#4ce0d2' }} />
          On <b>Laptop 2</b> (connected to the same Wi-Fi or Hotspot), open{' '}
          <a href={`http://${hostIp}:8000/remote`} target="_blank" rel="noreferrer" style={{ color: '#4ce0d2', textDecoration: 'underline' }}>
            http://{hostIp}:8000/remote
          </a>{' '}
          in a browser or run <code>python 07_live_traffic_sender.py http://{hostIp}:8000</code>, or trigger a live burst below:
        </p>
        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
          <button type="button" className="button ghost small" onClick={() => sendBurst('benign')}>
            +5 Benign Flows
          </button>
          <button type="button" className="button small" onClick={() => sendBurst('ddos')}>
            +5 DDoS Attack Flows
          </button>
          <button type="button" className="button small" onClick={() => sendBurst('dos_hulk')}>
            +5 DoS Hulk Flows
          </button>
          <button type="button" className="button small" onClick={() => sendBurst('dos_slowhttptest')}>
            +5 DoS Slowhttptest Flows
          </button>
          <button type="button" className="button small" onClick={() => sendBurst('dos_slowloris')}>
            +5 DoS Slowloris Flows
          </button>
          <button type="button" className="button small" onClick={() => sendBurst('portscan')}>
            +5 PortScan Flows
          </button>
          <button type="button" className="button small" onClick={() => sendBurst('heartbleed')}>
            +5 Heartbleed Flows
          </button>
        </div>
      </Section>

      <div style={{ height: '15px' }} />

      <Section title="Upload network flows (CSV)" description="Scores rows using saved scaler.joblib, feature_columns.json, and autoencoder.pt">
        <div
          className="upload-zone"
          onDragOver={e => e.preventDefault()}
          onDrop={(e: DragEvent) => {
            e.preventDefault()
            accept(e.dataTransfer.files[0])
          }}
        >
          <UploadCloud size={34} />
          <h3>Drop a CSV file here</h3>
          <p>or select a file from your device. Data is scored locally by the FastAPI inference service.</p>
          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', justifyContent: 'center' }}>
            <label className="button ghost">
              Browse Files
              <input type="file" accept=".csv,text/csv" onChange={(e: ChangeEvent<HTMLInputElement>) => accept(e.target.files?.[0])} />
            </label>
            <button type="button" className="button" onClick={loadRealSample} disabled={loading}>
              <Database size={15} /> Load Real CICIDS2017 Sample (10 Benign + 10 DDoS)
            </button>
          </div>
        </div>
        {error && (
          <div className="message error">
            <XCircle size={17} />
            {error}
          </div>
        )}
        {file && (
          <div className="file-valid">
            <CheckCircle2 size={18} />
            <span>
              <b>{file.name}</b>
              <small>{(file.size / 1024).toFixed(1)} KB · CSV format validated</small>
            </span>
          </div>
        )}
      </Section>

      {preview && (
        <>
          <div className="metrics small-metrics">
            <div className="metric cyan">
              <span>ROWS DETECTED</span>
              <strong>{preview.total.toLocaleString()}</strong>
            </div>
            <div className="metric green">
              <span>COLUMNS DETECTED</span>
              <strong>{preview.headers.length}</strong>
            </div>
            <div className="metric amber">
              <span>MISSING VALUES (PREVIEW)</span>
              <strong>{preview.rows.flatMap(x => Object.values(x)).filter(x => !x).length}</strong>
            </div>
            <div className="metric cyan">
              <span>FEATURE CHECK</span>
              <strong>{preview.headers.length >= 68 ? 'Review ready' : 'Insufficient'}</strong>
            </div>
          </div>

          <Section
            title="CSV preview"
            description="First 5 rows and 7 columns"
            action={
              <button className="button small" onClick={run} disabled={loading}>
                {loading ? <LoaderCircle className="spin" size={16} /> : <FileUp size={16} />}
                {loading ? 'Running detection…' : 'Run Anomaly Detection'}
              </button>
            }
          >
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    {preview.headers.slice(0, 7).map(h => (
                      <th key={h}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.rows.slice(0, 5).map((r, i) => (
                    <tr key={i}>
                      {preview.headers.slice(0, 7).map(h => (
                        <td key={h}>{r[h]}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>
        </>
      )}

      {result && (
        <Section
          title="Prediction results"
          description={`Scored ${result.flows.length} valid row(s) with trained Autoencoder (64-32-16)`}
          action={
            <button className="button ghost small" onClick={download}>
              <Download size={15} /> Download CSV
            </button>
          }
        >
          <div className="result-summary">
            <Badge status="Potential Anomaly" />
            <span>
              Threshold used: <b>{result.threshold.toFixed(6)} MSE</b>
            </span>
            <span>
              <b>{result.flows.filter(f => f.status !== 'Normal').length}</b> potential anomalies /{' '}
              <b>{result.flows.filter(f => f.status === 'Normal').length}</b> normal flows
            </span>
          </div>
          <FlowTable flows={result.flows} threshold={result.threshold} />
        </Section>
      )}
    </div>
  )
}
