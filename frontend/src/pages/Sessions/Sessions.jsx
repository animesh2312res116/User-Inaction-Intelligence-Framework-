import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Activity, ChevronLeft, ChevronRight, Search } from 'lucide-react';
import { Header } from '../../components/layout/Header';
import { Card } from '../../components/ui/Card';
import { RiskBadge } from '../../components/ui/Badge';
import { PageSpinner } from '../../components/ui/Spinner';
import { useApi } from '../../hooks/useApi';
import { fetchSessions } from '../../api/client';
import styles from './Sessions.module.css';

function ProgressBar({ completed, total }) {
  const pct = Math.round((completed / total) * 100);
  const color = pct === 100 ? '#10b981' : pct >= 50 ? '#f59e0b' : '#ef4444';
  return (
    <div className={styles.progressWrap}>
      <div className={styles.progressTrack}><div className={styles.progressFill} style={{ width: `${pct}%`, background: color }} /></div>
      <span className={styles.progressLabel} style={{ color }}>{completed}/{total}</span>
    </div>
  );
}

export function Sessions() {
  const navigate = useNavigate();
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const PER_PAGE = 20;

  const { data, loading, error, refetch } = useApi(() => fetchSessions(page, PER_PAGE), [page]);

  if (loading) return <PageSpinner />;
  if (error) return (
    <div className={styles.error}>
      <p>Failed to load sessions: {error}</p>
      <button onClick={refetch} className={styles.retryBtn}>Retry</button>
    </div>
  );

  const sessions = data?.sessions || [];
  const total = data?.total || 0;
  const totalPages = Math.ceil(total / PER_PAGE);

  const filtered = search
    ? sessions.filter(s =>
        s.session_id.toLowerCase().includes(search.toLowerCase()) ||
        s.industry.toLowerCase().includes(search.toLowerCase()) ||
        (s.dropoff_step || '').toLowerCase().includes(search.toLowerCase())
      )
    : sessions;

  return (
    <div>
      <Header title="Sessions" subtitle="User session event timelines" onRefresh={refetch} />
      <div className={styles.content}>
        <div className={styles.toolbar}>
          <div className={styles.searchWrap}>
            <Search size={15} className={styles.searchIcon} />
            <input className={styles.searchInput} placeholder="Search sessions…" value={search} onChange={e => setSearch(e.target.value)} aria-label="Search sessions" />
          </div>
          <p className={styles.count}>{total} sessions total</p>
        </div>

        {loading ? <PageSpinner /> : (
          <Card>
            <div className={styles.tableWrap}>
              <table className={styles.table}>
                <thead><tr><th>Session ID</th><th>User ID</th><th>Industry</th><th>Started</th><th>Duration</th><th>Progress</th><th>Completed</th><th>Drop-off Step</th><th>Risk</th></tr></thead>
                <tbody>
                  {filtered.map(s => (
                    <tr key={s.session_id} className={styles.row} onClick={() => navigate(`/sessions/${s.session_id}`)} tabIndex={0} onKeyDown={e => e.key === 'Enter' && navigate(`/sessions/${s.session_id}`)}>
                      <td><div className={styles.sessionId}><Activity size={13} />{s.session_id}</div></td>
                      <td className={styles.mono}>{s.user_id}</td>
                      <td>{s.industry}</td>
                      <td className={styles.muted}>{new Date(s.started_at).toLocaleDateString()}</td>
                      <td className={styles.muted}>{Math.round(s.duration_seconds / 60)}m</td>
                      <td><ProgressBar completed={s.steps_completed} total={s.total_steps} /></td>
                      <td><span className={s.completed ? styles.yes : styles.no}>{s.completed ? '✓' : '✗'}</span></td>
                      <td className={styles.muted}>{s.dropoff_step || '—'}</td>
                      <td><RiskBadge level={s.risk_level} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className={styles.pagination}>
              <button className={styles.pageBtn} onClick={() => setPage(p => Math.max(1, p - 1))} disabled={page === 1}><ChevronLeft size={16} /></button>
              <span className={styles.pageInfo}>Page {page} of {totalPages}</span>
              <button className={styles.pageBtn} onClick={() => setPage(p => Math.min(totalPages, p + 1))} disabled={page === totalPages}><ChevronRight size={16} /></button>
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
