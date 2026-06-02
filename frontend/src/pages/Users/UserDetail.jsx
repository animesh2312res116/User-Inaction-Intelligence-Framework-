import React from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { ArrowLeft, User, AlertTriangle } from 'lucide-react';
import { RadialBarChart, RadialBar, ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell } from 'recharts';
import { Header } from '../../components/layout/Header';
import { Card, CardHeader } from '../../components/ui/Card';
import { RiskBadge } from '../../components/ui/Badge';
import { PageSpinner } from '../../components/ui/Spinner';
import { useApi } from '../../hooks/useApi';
import { fetchUserScore } from '../../api/client';
import styles from './UserDetail.module.css';

const EXPLANATION_COLORS = { 'UI Friction': '#4f8ef7', 'Cognitive Overload': '#8b5cf6', 'Confusion': '#f59e0b', 'Trust Issues': '#ef4444', 'Lack of Intent': '#06b6d4' };

export function UserDetail() {
  const { userId } = useParams();
  const navigate = useNavigate();
  const { data, loading } = useApi(() => fetchUserScore(userId), [userId]);

  if (loading) return <PageSpinner />;
  if (!data) return null;

  const score = data.inaction_score;
  const color = score >= 0.7 ? '#ef4444' : score >= 0.4 ? '#f59e0b' : '#10b981';
  const radialData = [{ name: 'Inaction', value: Math.round(score * 100), fill: color }];
  const sessionSteps = data.recent_sessions.map((s, i) => ({ name: `Session ${i + 1}`, completed: s.steps_completed, total: s.total_steps }));

  return (
    <div>
      <Header title="User Detail" subtitle={userId} />
      <div className={styles.content}>
        <button className={styles.back} onClick={() => navigate('/users')}><ArrowLeft size={16} /> Back to Users</button>

        <div className={styles.topGrid}>
          <Card>
            <CardHeader title="Inaction Score" subtitle="Probability of user inaction" />
            <div className={styles.gaugeWrap}>
              <ResponsiveContainer width="100%" height={180}>
                <RadialBarChart cx="50%" cy="100%" innerRadius="60%" outerRadius="100%" startAngle={180} endAngle={0} data={radialData}>
                  <RadialBar dataKey="value" cornerRadius={6} background={{ fill: 'var(--border)' }} />
                </RadialBarChart>
              </ResponsiveContainer>
              <div className={styles.gaugeCenter}>
                <p className={styles.gaugeValue} style={{ color }}>{score.toFixed(2)}</p>
                <RiskBadge level={data.risk_level} />
              </div>
            </div>
          </Card>

          <Card>
            <CardHeader title="User Profile" />
            <div className={styles.infoList}>
              <div className={styles.infoRow}><User size={15} /><span className={styles.infoLabel}>User ID</span><span className={styles.infoValue}>{data.user_id}</span></div>
              <div className={styles.infoRow}><AlertTriangle size={15} /><span className={styles.infoLabel}>Risk Level</span><RiskBadge level={data.risk_level} /></div>
              <div className={styles.infoRow}><span className={styles.infoLabel}>Sessions Analyzed</span><span className={styles.infoValue}>{data.sessions_analyzed}</span></div>
              <div className={styles.infoRow}><span className={styles.infoLabel}>Avg Steps Completed</span><span className={styles.infoValue}>{data.avg_steps_completed}</span></div>
              <div className={styles.infoRow}><span className={styles.infoLabel}>Primary Explanation</span><span className={styles.infoValue} style={{ color: EXPLANATION_COLORS[data.primary_explanation] }}>{data.primary_explanation}</span></div>
            </div>
          </Card>

          <Card>
            <CardHeader title="Recent Session Progress" subtitle="Steps completed per session" />
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={sessionSteps} barSize={28}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: 'var(--text-secondary)', fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: 'var(--text-secondary)', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, fontSize: 13 }} />
                <Bar dataKey="completed" name="Completed" radius={[4, 4, 0, 0]}>
                  {sessionSteps.map((_, i) => <Cell key={i} fill={i % 2 === 0 ? '#4f8ef7' : '#8b5cf6'} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </Card>
        </div>

        <Card>
          <CardHeader title="Recent Sessions" />
          <div className={styles.tableWrap}>
            <table className={styles.table}>
              <thead><tr><th>Session ID</th><th>Industry</th><th>Steps</th><th>Completed</th><th>Drop-off Step</th><th>Inaction Score</th><th>Risk</th></tr></thead>
              <tbody>
                {data.recent_sessions.map(s => (
                  <tr key={s.session_id}>
                    <td className={styles.mono}>{s.session_id}</td>
                    <td>{s.industry}</td>
                    <td>{s.steps_completed} / {s.total_steps}</td>
                    <td><span className={s.completed ? styles.yes : styles.no}>{s.completed ? '✓ Yes' : '✗ No'}</span></td>
                    <td className={styles.muted}>{s.dropoff_step || '—'}</td>
                    <td>{s.inaction_score?.toFixed(2)}</td>
                    <td><RiskBadge level={s.risk_level} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
}
