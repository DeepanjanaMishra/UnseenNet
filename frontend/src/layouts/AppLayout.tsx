import { Activity, ChevronLeft, Database, Gauge, Home, Menu, Radar, Search, ShieldAlert, ShieldCheck, X } from 'lucide-react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { useState } from 'react'

const nav = [
  { to: '/dashboard', label: 'Security Dashboard', icon: Home },
  { to: '/analyze', label: 'Traffic Analysis', icon: Radar },
  { to: '/anomalies', label: 'Anomaly Investigation', icon: ShieldAlert },
  { to: '/performance', label: 'Model Performance', icon: Gauge },
]

export default function AppLayout() {
  const [open, setOpen] = useState(false)
  const [collapsed, setCollapsed] = useState(false)
  const location = useLocation()
  const title = nav.find(n => n.to === location.pathname)?.label ?? 'Security Command Center'
  return (
    <div className={`shell ${collapsed ? 'collapsed' : ''}`}>
      <aside className={open ? 'mobile-open' : ''}>
        <div className="brand">
          <span className="brand-mark">
            <ShieldCheck size={19} />
          </span>
          {!collapsed && (
            <div>
              <b>
                UNSEEN<span>NET</span>
              </b>
              <small>THREAT INTELLIGENCE</small>
            </div>
          )}
          <button className="icon mobile-close" aria-label="Close navigation" onClick={() => setOpen(false)}>
            <X />
          </button>
        </div>
        {!collapsed && <p className="nav-caption">WORKSPACE</p>}
        <nav>
          {nav.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} onClick={() => setOpen(false)}>
              <Icon size={18} />
              {!collapsed && label}
            </NavLink>
          ))}
        </nav>
        <div className="side-bottom">
          <div className="runtime-card">
            <Activity size={15} />
            {!collapsed && (
              <span>
                <b>Autoencoder (64-32-16)</b>
                <small>Ready for inference</small>
              </span>
            )}
          </div>
          <div className="model-dot">
            <i /> {!collapsed && <span>CICIDS2017 artifacts active</span>}
          </div>
          <button className="collapse icon" aria-label="Collapse navigation" onClick={() => setCollapsed(!collapsed)}>
            <ChevronLeft size={18} />
          </button>
        </div>
      </aside>
      <main>
        <header>
          <button className="icon menu" aria-label="Open navigation" onClick={() => setOpen(true)}>
            <Menu />
          </button>
          <div>
            <p className="breadcrumb">
              <span>UNSEENNET</span>
              <b>/</b>
              {title}
            </p>
            <h1>{title}</h1>
          </div>
          <div className="header-actions">
            <div className="search">
              <Search size={17} />
              <input aria-label="Search flows" placeholder="Search flows..." />
            </div>
            <div className="top-status">
              <Database size={14} />
              <span>CICIDS2017 ready</span>
            </div>
            <div className="top-status model">
              <i />
              <span>Model ready</span>
            </div>
            <div className="avatar">UN</div>
          </div>
        </header>
        <Outlet />
      </main>
    </div>
  )
}
