import React from 'react';
import { Bell, RefreshCw } from 'lucide-react';
import styles from './Header.module.css';

export function Header({ title, subtitle, onRefresh }) {
  return (
    <header className={styles.header}>
      <div className={styles.left}>
        <h1 className={styles.title}>{title}</h1>
        {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
      </div>
      <div className={styles.right}>
        {onRefresh && (
          <button className={styles.iconBtn} onClick={onRefresh} aria-label="Refresh data">
            <RefreshCw size={16} />
          </button>
        )}
        <button className={styles.iconBtn} aria-label="Notifications">
          <Bell size={16} />
          <span className={styles.notifDot} aria-hidden="true" />
        </button>
        <div className={styles.avatar}>FE</div>
      </div>
    </header>
  );
}
