// Top navigation bar: brand, page links, backend status, and a compact menu on mobile.
import { useState } from 'react'
import HealthStatus from './HealthStatus.jsx'
import { CloseIcon, MenuIcon } from './Icons.jsx'

export default function Navbar({ routes, currentPath, health }) {
  const [menuOpen, setMenuOpen] = useState(false)

  return (
    <header className="navbar">
      <div className="navbar__inner container">
        <a href="#/" className="brand" onClick={() => setMenuOpen(false)}>
          <img src="/favicon.svg" alt="" className="brand__mark" width="36" height="36" />
          <span>
            <span className="brand__name">TerraWise</span>
            <span className="brand__tagline">Intelligent Agriculture. Informed Decisions.</span>
          </span>
        </a>

        <nav id="main-navigation" className={`navbar__links ${menuOpen ? 'is-open' : ''}`} aria-label="Main">
          {routes.map((route) => (
            <a
              key={route.path}
              href={`#${route.path}`}
              className={route.path === currentPath ? 'is-active' : ''}
              aria-current={route.path === currentPath ? 'page' : undefined}
              onClick={() => setMenuOpen(false)}
            >
              {route.label}
            </a>
          ))}
        </nav>

        {/* Always visible (also on mobile, outside the collapsible menu) */}
        <HealthStatus health={health} />

        {/* Mobile menu button (hidden on desktop by CSS) */}
        <button
          type="button"
          className="navbar__toggle"
          aria-expanded={menuOpen}
          aria-controls="main-navigation"
          onClick={() => setMenuOpen(!menuOpen)}
        >
          {menuOpen ? <CloseIcon /> : <MenuIcon />}
          <span className="visually-hidden">{menuOpen ? 'Close menu' : 'Open menu'}</span>
        </button>
      </div>
    </header>
  )
}
