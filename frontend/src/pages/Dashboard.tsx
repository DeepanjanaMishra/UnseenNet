import { BarChart, Bar, CartesianGrid, Cell, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ArrowRight, Upload } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { fetchEvaluationSummary, getLastAnalysisResult } from '../services/api'
import type { EvaluationSummary } from '../types'
import { Empty, FlowTable, Metric, Section } from '../components/ui'

const tip = { contentStyle: { background: '#101c31', border: '1px solid #263957', borderRadius: 10 }, labelStyle: { color: '#c6d7ee' } }

export default function Dashboard() {
  const [summary, setSummary] = useState<EvaluationSummary>()
  const [error, setError] = useState('')
  const latestAnalysis = getLastAnalysisResult()

  useEffect(() => {
    fetchEvaluationSummary()
      .then(setSummary)
      .catch(e => setError(e instanceof Error ? e.message : 'Could not load model metrics.'))
  }, [])

  if (error) {
    return (
      <div className="page">
        <div className="message error">{error}</div>
      </div>
    )
  }

  if (!summary) {
    return (
      <div className="page">
        <p>Loading real evaluation telemetry from backend...</p>
      </div>
    )
  }

  const ae = summary.autoencoder_metrics
  const totalTestFlows = ae.TN + ae.FP + ae.FN + ae.TP
  const flaggedAnomalies = ae.TP + ae.FP
  const classifiedNormal = ae.TN + ae.FN
  const anomalyRatePct = (100 * flaggedAnomalies / totalTestFlows).toFixed(2)
  const normalRatePct = (100 * classifiedNormal / totalTestFlows).toFixed(2)

  const anomalousFlows = latestAnalysis ? latestAnalysis.flows.filter(f => f.status !== 'Normal') : []

  return (
    <div className="page">
      <div className="page-top">
        <div>
          <p>
            Real evaluation summary from CICIDS2017 held-out test set ({totalTestFlows.toLocaleString()} flows) for detecting previously unseen attack patterns
          </p>
        </div>
        <Link to="/analyze" className="button small">
          <Upload size={15} /> Analyse CSV
        </Link>
      </div>

      <div className="metrics">
        <Metric
          label="TEST FLOWS EVALUATED"
          value={totalTestFlows.toLocaleString()}
          detail={`${summary.preprocessing_summary.test_rows_benign.toLocaleString()} benign + ${summary.preprocessing_summary.test_rows_attack.toLocaleString()} attack`}
        />
        <Metric
          label="FLAGGED ANOMALIES (TP + FP)"
          value={flaggedAnomalies.toLocaleString()}
          detail={`TP: ${ae.TP.toLocaleString()} · FP: ${ae.FP.toLocaleString()}`}
          accent="red"
        />
        <Metric
          label="CLASSIFIED NORMAL (TN + FN)"
          value={classifiedNormal.toLocaleString()}
          detail={`TN: ${ae.TN.toLocaleString()} · FN: ${ae.FN.toLocaleString()}`}
          accent="green"
        />
        <Metric
          label="VALIDATION THRESHOLD (P99)"
          value={summary.threshold.toFixed(6)}
          detail={`Precision: ${(ae.precision * 100).toFixed(2)}% · Recall: ${(ae.recall * 100).toFixed(2)}%`}
          accent="amber"
        />
      </div>

      <div className="chart-grid">
        <Section title="Autoencoder training & validation MSE loss" description={`100 epochs · Best epoch: ${summary.threshold_info.best_epoch}`}>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={summary.training_history}>
              <CartesianGrid stroke="#21324d" vertical={false} />
              <XAxis dataKey="epoch" stroke="#8497b4" />
              <YAxis stroke="#8497b4" />
              <Tooltip {...tip} />
              <Line type="monotone" dataKey="train_loss" name="Train MSE" stroke="#22d3c5" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="val_loss" name="Validation MSE" stroke="#fb6376" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </Section>

        <Section title="Test set classification split" description="Evaluated at p99 validation threshold">
          <div className="donut">
            <ResponsiveContainer width="100%" height={225}>
              <PieChart>
                <Pie
                  data={[
                    { name: 'Classified Normal', value: classifiedNormal },
                    { name: 'Flagged Anomaly', value: flaggedAnomalies },
                  ]}
                  dataKey="value"
                  innerRadius={60}
                  outerRadius={83}
                  paddingAngle={3}
                >
                  {[0, 1].map(i => (
                    <Cell key={i} fill={i ? '#fb6376' : '#22d3c5'} />
                  ))}
                </Pie>
                <Tooltip {...tip} />
              </PieChart>
            </ResponsiveContainer>
            <div className="donut-label">
              <b>{totalTestFlows.toLocaleString()}</b>
              <small>test flows</small>
            </div>
          </div>
          <div className="legend">
            <span>
              <i className="normal" />
              Normal {normalRatePct}%
            </span>
            <span>
              <i className="anomaly" />
              Flagged {anomalyRatePct}%
            </span>
          </div>
        </Section>
      </div>

      <div className="chart-grid">
        <Section title="Detection rate by previously unseen attack pattern" description="Held-out test set detection rate at p99 threshold">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={summary.per_attack_detection}>
              <CartesianGrid stroke="#21324d" vertical={false} />
              <XAxis dataKey="label" stroke="#8497b4" tick={{ fontSize: 10 }} interval={0} angle={-25} textAnchor="end" height={60} />
              <YAxis stroke="#8497b4" domain={[0, 1]} />
              <Tooltip {...tip} />
              <Bar dataKey="detection_rate" name="Detection Rate">
                {summary.per_attack_detection.map((d, i) => (
                  <Cell key={i} fill={d.detection_rate >= 0.5 ? '#22d3c5' : '#fb6376'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <p className="chart-note">
            <i /> Threshold fixed at <b>{summary.threshold.toFixed(6)} MSE</b> (99th percentile of benign validation errors)
          </p>
        </Section>

        <Section title="System status" description="Live backend artifact verification">
          <div className="status-list">
            <div>
              <i className="pulse" />
              <span>
                <b>Dataset & Scaler</b>
                <small>
                  CICIDS2017 · {summary.preprocessing_summary.number_of_features} features (MinMaxScaler)
                </small>
              </span>
              <strong>Loaded</strong>
            </div>
            <div>
              <i className="pulse" />
              <span>
                <b>Autoencoder (64-32-16)</b>
                <small>Best epoch {summary.threshold_info.best_epoch} · ROC-AUC {ae.roc_auc.toFixed(4)}</small>
              </span>
              <strong>Ready</strong>
            </div>
            <div>
              <i className="pulse" />
              <span>
                <b>FastAPI Inference Engine</b>
                <small>Connected to real saved model artifacts</small>
              </span>
              <strong>Active</strong>
            </div>
          </div>
        </Section>
      </div>

      <Section
        title="Flagged flows from latest CSV analysis"
        description={
          latestAnalysis
            ? `${anomalousFlows.length} potential anomalies flagged out of ${latestAnalysis.flows.length} uploaded rows`
            : 'Upload a CSV file on the Traffic Analysis page to inspect individual flow predictions'
        }
        action={
          <Link to={latestAnalysis ? '/anomalies' : '/analyze'} className="text-button">
            {latestAnalysis ? 'Investigate anomalies' : 'Upload CSV'} <ArrowRight size={15} />
          </Link>
        }
      >
        {anomalousFlows.length > 0 ? (
          <FlowTable flows={anomalousFlows.slice(0, 15)} threshold={latestAnalysis?.threshold} compact />
        ) : (
          <Empty
            text={
              latestAnalysis
                ? 'No potential anomalies were flagged in the latest uploaded CSV.'
                : 'No CSV uploaded yet in this session. Use "Analyse CSV" to score real CICIDS2017 rows.'
            }
          />
        )}
      </Section>
    </div>
  )
}
