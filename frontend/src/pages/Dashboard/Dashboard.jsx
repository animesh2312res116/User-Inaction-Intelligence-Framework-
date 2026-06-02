import React from 'react';
import { Users, Activity, TrendingDown, CheckCircle, AlertTriangle, BarChart3, RefreshCw } from 'lucide-react';
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Legend } from 'recharts';
import { Header } from '../../components/layout/Header';
import { StatCard } from '../../components/ui/StatCard';
import { Card, CardHeader } from '../../components/ui/Card';
import { PageSpinner } from '../../components/ui/Spinner';
import { useApi } from '../../hooks/useApi';
import { fetchSummary } from '../../api/client';
import styles from './Dashboard.module.css';

const RISK_COLORS = { High: '#ef4444', Medium: '#f59e0b', Low: '#10b981' };
const INDUSTRY_COLORS = ['#4f8ef7', '#8b5cf6', '#06b6d4', '#10b981', '#f59e0b'];

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className={styles.tooltip}>
      {label && <p className={styles.tooltipLabel}>{label}</p>}
      {payload.map((p, i) => (
        <p key={i} style={{ color: p.color || p.fill }}>{p.name}: <strong>{p.value}</strong></p>
      ))}
    </div>
  );
};

export function Dashboard() {
  const { data, loading, error, refetch } = useApi(fetchSummary);

  if (loading) return <PageSpinner />;
  if (error) return (
    <div className={styles.error}>
      <AlertTriangle size={32} />
      <p>Failed to load dashboard: {error}</p>
      <button onClick={refetch} className={styles.retryBtn}><RefreshCw size={14} /> Retry</button>
    </div>
  );

  const riskData = Object.entries(data.risk_distribution).map(([name, value]) => ({ name, value }));
  const industryData = Object.entries(data.industry_breakdown).map(([name, value]) => ({ name, users: value }));
  const sessionData = [
    { name: 'Completed', value: data.completed_sessions, fill: '#10b981' },
    { name: 'Dropped', value: data.dropped_sessions, fill: '#ef4444' },
  ];

  return (
    <div>
      <Header title="Dashboard" subtitle="Action–Inaction Intelligence Overview" onRefresh={refetch} />
      <div className={styles.content}>
        <div className={styles.kpiGrid}>
          <StatCard icon={<Users size={20} />} label="Total Users" value={data.total_users.toLocaleString()} color="blue" />
          <StatCard icon={<Activity size={20} />} label="Total Sessions" value={data.total_sessions.toLocaleString()} color="purple" />
          <StatCard icon={<CheckCircle size={20} />} label="Completion Rate" value={`${data.completion_rate}%`} sub={`${data.completed_sessions} completed`} color="green" />
          <StatCard icon={<TrendingDown size={20} />} label="Drop-off Sessions" value={data.dropped_sessions.toLocaleString()} sub="Inaction detected" color="red" />
          <StatCard icon={<AlertTriangle size={20} />} label="Avg Inaction Score" value={data.avg_inaction_score} sub="0 = active, 1 = inactive" color="yellow" />
          <StatCard icon={<BarChart3 size={20} />} label="High Risk Users" value={data.risk_distribution.High} sub="Require immediate attention" color="red" />
        </div>

        <div className={styles.chartsGrid}>
          <Card>
            <CardHeader title="Risk Distribution" subtitle="Users by inaction risk level" />
            <ResponsiveContainer width="100%" height={220}>
              <PieChart>
                <Pie data={riskData} cx="50%" cy="50%" innerRadius={55} outerRadius={85} paddingAngle={4} dataKey="value">
                  {riskData.map((entry) => <Cell key={entry.name} fill={RISK_COLORS[entry.name]} />)}
                </Pie>
                <Tooltip content={<CustomTooltip />} />
                <Legend formatter={(v) => <span style={{ color: 'var(--text-secondary)', fontSize: 13 }}>{v}</span>} />
              </PieChart>
            </ResponsiveContainer>
          </Card>

          <Card>
            <CardHeader title="Session Outcomes" subtitle="Completed vs dropped sessions" />
            <ResponsiveContainer width="100%" height={220}>
              <PieChart>
                <Pie data={sessionData} cx="50%" cy="50%" innerRadius={55} outerRadius={85} paddingAngle={4} dataKey="value">
                  {sessionData.map((entry) => <Cell key={entry.name} fill={entry.fill} />)}
                </Pie>
                <Tooltip content={<CustomTooltip />} />
                <Legend formatter={(v) => <span style={{ color: 'var(--text-secondary)', fontSize: 13 }}>{v}</span>} />
              </PieChart>
            </ResponsiveContainer>
          </Card>

          <Card>
            <CardHeader title="Users by Industry" subtitle="Distribution across verticals" />
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={industryData} barSize={32}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: 'var(--text-secondary)', fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: 'var(--text-secondary)', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                <Bar dataKey="users" radius={[4, 4, 0, 0]}>
                  {industryData.map((_, i) => <Cell key={i} fill={INDUSTRY_COLORS[i % INDUSTRY_COLORS.length]} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </Card>
        </div>

        <div className={styles.noveltyBanner}>
          <div className={styles.noveltyIcon}>💡</div>
          <div>
            <p className={styles.noveltyTitle}>System Novelty</p>
            <p className={styles.noveltyText}>"This system treats user inaction as meaningful data rather than missing data."</p>
          </div>
        </div>
      </div>
    </div>
  );
}
