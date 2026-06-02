import React from 'react';
import styles from './StatCard.module.css';

export function StatCard({ icon, label, value, sub, color = 'blue' }) {
  return (
    <div className={styles.card}>
      <div className={`${styles.iconWrap} ${styles[color]}`}>{icon}</div>
      <div className={styles.body}>
        <p className={styles.label}>{label}</p>
        <p className={styles.value}>{value}</p>
        {sub && <p className={styles.sub}>{sub}</p>}
      </div>
    </div>
  );
}
