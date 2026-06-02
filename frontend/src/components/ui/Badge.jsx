import React from 'react';
import styles from './Badge.module.css';

const VARIANTS = { High: 'high', Medium: 'medium', Low: 'low', default: 'default', blue: 'blue', purple: 'purple' };

export function Badge({ label, variant }) {
  const cls = VARIANTS[variant] || VARIANTS[label] || VARIANTS.default;
  return <span className={`${styles.badge} ${styles[cls]}`}>{label}</span>;
}

export function RiskBadge({ level }) {
  return <Badge label={level} variant={level} />;
}
