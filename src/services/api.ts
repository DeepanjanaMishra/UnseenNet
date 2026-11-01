import type { AnalysisResult, Flow } from '../types'

const baseUrl = import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '')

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
  if (!baseUrl) throw new Error('Analysis API is not configured. Set VITE_API_BASE_URL in .env and restart the frontend.')
  const body = new FormData(); body.append('file', file)
  let response: Response
  try {
    response = await fetch(`${baseUrl}/analyze`, { method: 'POST', body })
  } catch {
    throw new Error(`Could not reach the analysis API at ${baseUrl}. Check that the backend is running and allows this frontend origin through CORS.`)
  }
  if (!response.ok) {
    let detail = ''
    try {
      const body: unknown = await response.json()
      if (isRecord(body) && typeof body.detail === 'string') detail = `: ${body.detail}`
    } catch { /* The server may return a non-JSON error page. */ }
    throw new Error(`Analysis request failed (${response.status})${detail}`)
  }
  try {
    return parseAnalysisResult(await response.json())
  } catch (error) {
    if (error instanceof Error) throw error
    throw new Error('The analysis API response could not be read as JSON.')
  }
}
