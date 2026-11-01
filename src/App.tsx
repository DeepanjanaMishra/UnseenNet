import { Route, Routes } from 'react-router-dom'
import AppLayout from './layouts/AppLayout'
import Home from './pages/Home'
import Dashboard from './pages/Dashboard'
import Analyze from './pages/Analyze'
import Anomalies from './pages/Anomalies'
import Performance from './pages/Performance'
export default function App(){return <Routes><Route path="/" element={<Home/>}/><Route element={<AppLayout/>}><Route path="/dashboard" element={<Dashboard/>}/><Route path="/analyze" element={<Analyze/>}/><Route path="/anomalies" element={<Anomalies/>}/><Route path="/performance" element={<Performance/>}/></Route></Routes>}
