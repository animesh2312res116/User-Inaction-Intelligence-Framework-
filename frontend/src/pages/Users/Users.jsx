import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Users as UsersIcon, Search, ChevronLeft, ChevronRight } from 'lucide-react';
import { Header } from '../../components/layout/Header';
import { Card } from '../../components/ui/Card';
import { RiskBadge } from '../../components/ui/Badge';
import { PageSpinner } from '../../components/ui/Spinner';
import { useApi } from '../../hooks/useApi';
import { fetchUsers } from '../../api/client';
import styles from './Users.module.css';

function ScoreBar({ score }) {
  const pct = Math.round(score * 100);
  const color = score >= 0.7 ? '#ef4444' : score >= 0.4 ? '#f59e0b' : '#10b981';
  return (
    <div className={styles.scoreBar}>
      <div className={styles.scoreTrack}>
        <div className={styles.scoreFill} style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className={styles.scoreNum} style={{ color }}>{score.toFixed(2)}</span>
    </div>
  );
}

export function Users() {
  const navigate = useNavigate();
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const PER_PAGE = 20;

  const { data, loading, error, refetch } = useApi(() => fetchUsers(page, PER_PAGE), [page]);

  if (loading) return <PageSpinner />;
  if (error) return (
    <div className={styles.error}>
      <p>Failed to load users: {error}</p>
      <button onClick={refetch} className={styles.retryBtn}>Retry</button>
    </div>
  );

  const users = data?.users || [];
  const total = data?.total || 0;
  const totalPages = Math.ceil(total / PER_PAGE);

  const filtered = search
    ? users.filter(u =>
        u.user_id.toLowerCase().includes(search.toLowerCase()) ||
        u.industry.toLowerCase().includes(search.toLowerCase()) ||
        u.risk_level.toLowerCase().includes(search.toLowerCase())
      )
    : users;

  return (
    <div>
      <Header title="Users" subtitle="Inaction risk scores per user" onRefresh={refetch} />
      <div className={styles.content}>
        <div className={styles.toolbar}>
          <div className={styles.searchWrap}>
            <Search size={15} className={styles.searchIcon} />
            <input className={styles.searchInput} placeholder="Search by ID, industry, or risk level…" value={search} onChange={e => setSearch(e.target.value)} aria-label="Search users" />
          </div>
          <p className={styles.count}>{total} users total</p>
        </div>

        {loading ? <PageSpinner /> : (
          <Card>
            <div className={styles.tableWrap}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>User ID</th><th>Industry</th><th>Sessions</th><th>Last Active</th><th>Inaction Score</th><th>Risk Level</th><th>Drop-off Area</th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map(user => (
                    <tr key={user.user_id} className={styles.row} onClick={() => navigate(`/users/${user.user_id}`)} tabIndex={0} onKeyDown={e => e.key === 'Enter' && navigate(`/users/${user.user_id}`)}>
                      <td><div className={styles.userId}><UsersIcon size={14} />{user.user_id}</div></td>
                      <td><span className={styles.industry}>{user.industry}</span></td>
                      <td>{user.sessions_count}</td>
                      <td className={styles.muted}>{new Date(user.last_active).toLocaleDateString()}</td>
                      <td><ScoreBar score={user.inaction_score} /></td>
                      <td><RiskBadge level={user.risk_level} /></td>
                      <td className={styles.muted}>{user.primary_dropoff}</td>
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
