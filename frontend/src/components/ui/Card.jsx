import React from 'react';
import styles from './Card.module.css';

export function Card({ children, className = '', onClick }) {
  return (
    <div className={`${styles.card} ${className} ${onClick ? styles.clickable : ''}`} onClick={onClick}>
      {children}
    </div>
  );
}

export function CardHeader({ title, subtitle, action }) {
  return (
    <div className={styles.header}>
      <div>
        <h3 className={styles.title}>{title}</h3>
        {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
      </div>
      {action && <div className={styles.action}>{action}</div>}
    </div>
  );
}
