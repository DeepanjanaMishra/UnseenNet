export type FlowStatus = 'Normal' | 'Potential Anomaly'
export interface Flow { id: string; time: string; source: string; destination: string; protocol: string; bytes: number; duration: number; error: number; status: FlowStatus; features?: Record<string, string | number>; reconstructed?: Record<string, string | number> }
export interface AnalysisResult { threshold: number; flows: Flow[] }
