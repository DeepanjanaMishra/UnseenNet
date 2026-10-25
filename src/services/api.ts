import type { AnalysisResult, Flow } from '../types'
import { demoFlows, threshold } from '../data/demo'
const baseUrl = import.meta.env.VITE_API_BASE_URL
export async function analyseTraffic(file: File, rows: Record<string, string>[]): Promise<AnalysisResult> {
  if (!baseUrl) { await new Promise(resolve => setTimeout(resolve, 1200)); return { threshold, flows: rows.map((row, i) => ({ ...demoFlows[i % demoFlows.length], id: `CSV-${String(i + 1).padStart(4, '0')}`, features: row })) } }
  const body = new FormData(); body.append('file', file)
  const response = await fetch(`${baseUrl}/analyze`, { method: 'POST', body })
  if (!response.ok) throw new Error(`Analysis request failed (${response.status})`)
  return response.json()
}
