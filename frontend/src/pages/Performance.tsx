import { useEffect, useState } from 'react'
import { fetchEvaluationSummary } from '../services/api'
import type { EvaluationSummary } from '../types'
import { Metric, Section } from '../components/ui'

export default function Performance() {
  const [summary, setSummary] = useState<EvaluationSummary>()
  const [error, setError] = useState('')

  useEffect(() => {
    fetchEvaluationSummary()
      .then(setSummary)
      .catch(e => setError(e instanceof Error ? e.message : 'Could not load evaluation results.'))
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
        <p>Loading verified evaluation metrics from backend...</p>
      </div>
    )
  }

  const ae = summary.autoencoder_metrics

  return (
    <div className="page">
      <div className="page-top">
        <p>
          Verified evaluation on CICIDS2017 held-out test set ({(ae.TN + ae.FP + ae.FN + ae.TP).toLocaleString()} rows) at p{ae.threshold_percentile} benign validation threshold ({ae.threshold.toFixed(6)} MSE).
        </p>
      </div>

      <div className="performance-grid">
        <Metric label="PRECISION" value={`${(ae.precision * 100).toFixed(2)}%`} detail={`TP: ${ae.TP.toLocaleString()} / FP: ${ae.FP.toLocaleString()}`} accent="green" />
        <Metric label="RECALL" value={`${(ae.recall * 100).toFixed(2)}%`} detail={`TP: ${ae.TP.toLocaleString()} / FN: ${ae.FN.toLocaleString()}`} accent="cyan" />
        <Metric label="F1-SCORE" value={`${(ae.f1 * 100).toFixed(2)}%`} detail={`Accuracy: ${(ae.accuracy * 100).toFixed(2)}%`} accent="cyan" />
        <Metric label="FALSE POSITIVE RATE" value={`${(ae.fpr * 100).toFixed(2)}%`} detail={`TN: ${ae.TN.toLocaleString()} benign flows`} accent="amber" />
        <Metric label="ROC-AUC" value={ae.roc_auc.toFixed(4)} detail="Autoencoder (64-32-16)" accent="green" />
      </div>

      <div className="chart-grid">
        <Section title="Autoencoder vs. Isolation Forest baseline" description="Evaluated on the same held-out test set at p99 benign validation threshold">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Accuracy</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                  <th>FPR</th>
                  <th>ROC-AUC</th>
                  <th>TP</th>
                  <th>FP</th>
                  <th>FN</th>
                  <th>TN</th>
                </tr>
              </thead>
              <tbody>
                {summary.model_comparison.map(row => (
                  <tr key={row.model}>
                    <td>
                      <b>{row.model}</b>
                    </td>
                    <td className="mono">{(row.accuracy * 100).toFixed(2)}%</td>
                    <td className="mono">{(row.precision * 100).toFixed(2)}%</td>
                    <td className="mono">{(row.recall * 100).toFixed(2)}%</td>
                    <td className="mono">{(row.f1 * 100).toFixed(2)}%</td>
                    <td className="mono">{(row.fpr * 100).toFixed(2)}%</td>
                    <td className="mono">{row.roc_auc.toFixed(4)}</td>
                    <td className="mono">{row.TP.toLocaleString()}</td>
                    <td className="mono">{row.FP.toLocaleString()}</td>
                    <td className="mono">{row.FN.toLocaleString()}</td>
                    <td className="mono">{row.TN.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>

        <Section title="Confusion matrix (Autoencoder 64-32-16)" description={`Threshold: ${ae.threshold.toFixed(6)} MSE (p${ae.threshold_percentile})`}>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Actual \ Predicted</th>
                  <th>Predicted Benign (0)</th>
                  <th>Predicted Anomaly (1)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>
                    <b>Actual Benign (0)</b>
                  </td>
                  <td className="mono">TN: {ae.TN.toLocaleString()}</td>
                  <td className="mono red">FP: {ae.FP.toLocaleString()}</td>
                </tr>
                <tr>
                  <td>
                    <b>Actual Attack (1)</b>
                  </td>
                  <td className="mono red">FN: {ae.FN.toLocaleString()}</td>
                  <td className="mono">TP: {ae.TP.toLocaleString()}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </Section>
      </div>

      <div className="chart-grid">
        <Section title="Autoencoder threshold sweep" description="Validation percentile thresholds evaluated on held-out test set">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Percentile</th>
                  <th>Threshold (MSE)</th>
                  <th>Recall</th>
                  <th>Precision</th>
                  <th>FPR</th>
                  <th>F1-Score</th>
                  <th>Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {summary.threshold_sweep.map(s => (
                  <tr key={s.percentile}>
                    <td className="mono">p{s.percentile}</td>
                    <td className="mono">{s.threshold.toFixed(6)}</td>
                    <td className="mono">{(s.recall * 100).toFixed(2)}%</td>
                    <td className="mono">{(s.precision * 100).toFixed(2)}%</td>
                    <td className="mono">{(s.fpr * 100).toFixed(2)}%</td>
                    <td className="mono">{(s.f1 * 100).toFixed(2)}%</td>
                    <td className="mono">{(s.accuracy * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>

        <Section title="Previously unseen attack patterns evaluation" description="Detection rate per attack family (Autoencoder vs. Isolation Forest)">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Attack Pattern</th>
                  <th>Test Rows</th>
                  <th>Autoencoder Detection</th>
                  <th>Isolation Forest Detection</th>
                </tr>
              </thead>
              <tbody>
                {summary.model_comparison_per_attack.map(row => (
                  <tr key={row.label}>
                    <td>{row.label}</td>
                    <td className="mono">{row.rows.toLocaleString()}</td>
                    <td className="mono">{(row.autoencoder * 100).toFixed(2)}%</td>
                    <td className="mono">{(row.isolation_forest * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      </div>
    </div>
  )
}
