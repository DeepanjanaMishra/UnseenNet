import type { AnalysisResult, EvaluationSummary, Flow } from '../types'

// Default to http://127.0.0.1:8000 if VITE_API_BASE_URL is not set
const baseUrl = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

// Keep the latest CSV analysis result in memory so Dashboard and Anomalies can inspect it
let lastAnalysisResult: AnalysisResult | undefined

export function getLastAnalysisResult(): AnalysisResult | undefined {
  return lastAnalysisResult
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseAnalysisResult(value: unknown): AnalysisResult {
  if (!isRecord(value) || typeof value.threshold !== 'number' || !Number.isFinite(value.threshold) || !Array.isArray(value.flows)) {
    throw new Error('The analysis API returned an invalid response. Expected a numeric threshold and a flows array.')
  }

  const flows: Flow[] = value.flows.map((item, index) => {
    if (!isRecord(item) || typeof item.id !== 'string' || typeof item.error !== 'number' || !Number.isFinite(item.error)) {
      throw new Error(`The analysis API returned invalid flow data at row ${index + 1}.`)
    }
    const status = item.status
    if (status !== 'Normal' && status !== 'Potential Anomaly') {
      throw new Error(`The analysis API returned an unsupported status at row ${index + 1}.`)
    }
    return {
      id: item.id,
      error: item.error,
      status,
      time: typeof item.time === 'string' ? item.time : '',
      source: typeof item.source === 'string' ? item.source : '',
      destination: typeof item.destination === 'string' ? item.destination : '',
      protocol: typeof item.protocol === 'string' ? item.protocol : '',
      bytes: typeof item.bytes === 'number' && Number.isFinite(item.bytes) ? item.bytes : 0,
      duration: typeof item.duration === 'number' && Number.isFinite(item.duration) ? item.duration : 0,
      ...(isRecord(item.features) ? { features: item.features as Flow['features'] } : {}),
      ...(isRecord(item.reconstructed) ? { reconstructed: item.reconstructed as Flow['reconstructed'] } : {}),
    }
  })
  return { threshold: value.threshold, flows }
}

export async function analyseTraffic(file: File, rows: Record<string, string>[]): Promise<AnalysisResult> {
  void rows // The CSV file itself is sent so the API can validate and preprocess every row.
  const body = new FormData()
  body.append('file', file)
  let response: Response
  try {
    response = await fetch(`${baseUrl}/analyze`, { method: 'POST', body })
  } catch {
    throw new Error(`Could not reach the analysis API at ${baseUrl}. Check that the backend is running and allows this frontend origin through CORS.`)
  }
  if (!response.ok) {
    let detail = ''
    try {
      const errBody: unknown = await response.json()
      if (isRecord(errBody) && typeof errBody.detail === 'string') detail = `: ${errBody.detail}`
    } catch {
      /* The server may return a non-JSON error page. */
    }
    throw new Error(`Analysis request failed (${response.status})${detail}`)
  }
  const parsed = parseAnalysisResult(await response.json())
  lastAnalysisResult = parsed
  return parsed
}

export async function fetchEvaluationSummary(): Promise<EvaluationSummary> {
  let response: Response
  try {
    response = await fetch(`${baseUrl}/metrics`)
  } catch {
    throw new Error(`Could not reach the backend API at ${baseUrl}/metrics.`)
  }
  if (!response.ok) {
    throw new Error(`Failed to load model metrics (${response.status}).`)
  }
  return (await response.json()) as EvaluationSummary
}

export async function fetchSampleCsvFile(): Promise<File> {
  const response = await fetch(`${baseUrl}/sample-csv`)
  if (!response.ok) {
    throw new Error(`Failed to load CICIDS2017 sample CSV (${response.status}).`)
  }
  const data = (await response.json()) as { filename: string; csv: string }
  return new File([data.csv], data.filename, { type: 'text/csv' })
}

export interface LiveCaptureState extends AnalysisResult {
  host_ip: string
}

export async function fetchLiveFlows(): Promise<LiveCaptureState> {
  const response = await fetch(`${baseUrl}/live/flows`)
  if (!response.ok) {
    throw new Error(`Failed to fetch live flows (${response.status}).`)
  }
  const raw = (await response.json()) as { threshold: number; host_ip: string; flows: unknown[] }
  const parsed = parseAnalysisResult({ threshold: raw.threshold, flows: raw.flows })
  if (parsed.flows.length > 0) {
    lastAnalysisResult = parsed
  }
  return { ...parsed, host_ip: raw.host_ip || '127.0.0.1' }
}

export async function triggerLiveBurst(mode: string, count = 5): Promise<LiveCaptureState> {
  const response = await fetch(`${baseUrl}/live/send?mode=${encodeURIComponent(mode)}&count=${count}`, {
    method: 'POST',
  })
  if (!response.ok) {
    throw new Error(`Failed to trigger live traffic burst (${response.status}).`)
  }
  const raw = (await response.json()) as { threshold: number; host_ip: string; flows: unknown[] }
  const parsed = parseAnalysisResult({ threshold: raw.threshold, flows: raw.flows })
  lastAnalysisResult = parsed
  return { ...parsed, host_ip: raw.host_ip || '127.0.0.1' }
}

export async function clearLiveFlows(): Promise<LiveCaptureState> {
  const response = await fetch(`${baseUrl}/live/clear`, { method: 'POST' })
  if (!response.ok) {
    throw new Error(`Failed to clear live flows (${response.status}).`)
  }
  const raw = (await response.json()) as { threshold: number; host_ip: string; flows: unknown[] }
  return { threshold: raw.threshold, host_ip: raw.host_ip || '127.0.0.1', flows: [] }
}
