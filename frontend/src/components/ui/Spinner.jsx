import React from 'react';
import styles from './Spinner.module.css';

export function Spinner({ size = 'md', label = 'Loading...' }) {
  return (
    <div className={styles.wrapper} role="status" aria-label={label}>
      <div className={`${styles.spinner} ${styles[size]}`} />
      {label && <span className={styles.label}>{label}</span>}
    </div>
  );
}

export function PageSpinner() {
  return <div className={styles.page}><Spinner size="lg" /></div>;
}
