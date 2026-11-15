export type FlowStatus = 'Normal' | 'Potential Anomaly'

export interface Flow {
  id: string
  time: string
  source: string
  destination: string
  protocol: string
  bytes: number
  duration: number
  error: number
  status: FlowStatus
  features?: Record<string, string | number>
  reconstructed?: Record<string, string | number>
}

export interface AnalysisResult {
  threshold: number
  flows: Flow[]
}

export interface ModelMetrics {
  TN: number
  FP: number
  FN: number
  TP: number
  accuracy: number
  precision: number
  recall: number
  f1: number
  fpr: number
  threshold_percentile: number
  threshold: number
  roc_auc: number
}

export interface EvaluationSummary {
  threshold: number
  threshold_info: {
    main_percentile: number
    main_threshold: number
    best_epoch: number
    epochs_run: number
    stopped_early: boolean
  }
  autoencoder_metrics: ModelMetrics
  isolation_forest_metrics: ModelMetrics
  preprocessing_summary: {
    rows_after_merge: number
    train_rows: number
    validation_rows: number
    test_rows_benign: number
    test_rows_attack: number
    number_of_features: number
  }
  per_attack_detection: Array<{
    label: string
    rows: number
    detected: number
    missed: number
    detection_rate: number
  }>
  threshold_sweep: Array<{
    percentile: number
    threshold: number
    TN: number
    FP: number
    FN: number
    TP: number
    accuracy: number
    precision: number
    recall: number
    f1: number
    fpr: number
  }>
  training_history: Array<{
    epoch: number
    train_loss: number
    val_loss: number
    lr: number
  }>
  model_comparison: Array<{
    model: string
    accuracy: number
    precision: number
    recall: number
    f1: number
    fpr: number
    roc_auc: number
    TP: number
    FP: number
    FN: number
    TN: number
  }>
  model_comparison_per_attack: Array<{
    label: string
    rows: number
    autoencoder: number
    isolation_forest: number
  }>
}
