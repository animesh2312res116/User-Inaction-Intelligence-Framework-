import React from 'react';
import { NavLink } from 'react-router-dom';
import { LayoutDashboard, Users, Activity, BarChart3, Zap, BrainCircuit, ChevronRight } from 'lucide-react';
import styles from './Sidebar.module.css';

const NAV_ITEMS = [
  { to: '/',          icon: <LayoutDashboard size={18} />, label: 'Dashboard' },
  { to: '/users',     icon: <Users size={18} />,           label: 'Users' },
  { to: '/sessions',  icon: <Activity size={18} />,        label: 'Sessions' },
  { to: '/analytics', icon: <BarChart3 size={18} />,       label: 'Analytics' },
  { to: '/predict',   icon: <Zap size={18} />,             label: 'Predict' },
];

export function Sidebar() {
  return (
    <aside className={styles.sidebar} aria-label="Main navigation">
      <div className={styles.logo}>
        <BrainCircuit size={24} className={styles.logoIcon} />
        <div>
          <p className={styles.logoTitle}>InAction AI</p>
          <p className={styles.logoSub}>Intelligence System</p>
        </div>
      </div>
      <nav className={styles.nav}>
        <p className={styles.navSection}>Main</p>
        {NAV_ITEMS.map(({ to, icon, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) => `${styles.navItem} ${isActive ? styles.active : ''}`}
          >
            <span className={styles.navIcon}>{icon}</span>
            <span className={styles.navLabel}>{label}</span>
            <ChevronRight size={14} className={styles.chevron} />
          </NavLink>
        ))}
      </nav>
      <div className={styles.footer}>
        <div className={styles.footerBadge}>
          <span className={styles.dot} />
          <span>Capstone Project 2025</span>
        </div>
      </div>
    </aside>
  );
}
