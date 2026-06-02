import React, { useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, PieChart, Pie, Legend, FunnelChart, Funnel, LabelList } from 'recharts';
import { Header } from '../../components/layout/Header';
import { Card, CardHeader } from '../../components/ui/Card';
import { PageSpinner } from '../../components/ui/Spinner';
import { useApi } from '../../hooks/useApi';
import { fetchFunnel, fetchDropoffPoints, fetchExplanations, fetchHeatmap } from '../../api/client';
import styles from './Analytics.module.css';

const INDUSTRIES = ['SaaS', 'FinTech', 'EdTech', 'E-commerce', 'GovTech'];
const EXPLANATION_COLORS = { 'UI Friction': '#4f8ef7', 'Cognitive Overload': '#8b5cf6', 'Confusion': '#f59e0b', 'Trust Issues': '#ef4444', 'Lack of Intent': '#06b6d4' };

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className={styles.tooltip}>
      {label && <p className={styles.tooltipLabel}>{label}</p>}
      {payload.map((p, i) => <p key={i} style={{ color: p.color || p.fill || 'var(--text-primary)' }}>{p.name}: <strong>{p.value}</strong></p>)}
    </div>
  );
};

function FunnelView({ industry }) {
  const { data, loading } = useApi(() => fetchFunnel(industry), [industry]);
  if (loading) return <PageSpinner />;
  if (!data) return null;

  const funnelData = data.funnel.map((step, i) => ({
    name: step.step.replace(/_/g, ' '),
    value: step.users_reached,
    dropped: step.users_dropped,
    dropRate: step.drop_rate,
    fill: `hsl(${220 - i * 20}, 70%, ${55 - i * 3}%)`,
  }));

  return (
    <div>
      <p className={styles.funnelTotal}>{data.total_sessions} sessions analyzed for <strong>{industry}</strong></p>
      <ResponsiveContainer width="100%" height={300}>
        <FunnelChart>
          <Tooltip content={<CustomTooltip />} />
          <Funnel dataKey="value" data={funnelData} isAnimationActive>
            <LabelList position="right" fill="var(--text-secondary)" stroke="none" dataKey="name" style={{ fontSize: 12 }} />
          </Funnel>
        </FunnelChart>
      </ResponsiveContainer>
      <div className={styles.funnelTable}>
        <table className={styles.table}>
          <thead><tr><th>Step</th><th>Users Reached</th><th>Dropped</th><th>Drop Rate</th></tr></thead>
          <tbody>
            {data.funnel.map(step => (
              <tr key={step.step}>
                <td className={styles.stepName}>{step.step.replace(/_/g, ' ')}</td>
                <td>{step.users_reached}</td>
                <td className={step.users_dropped > 0 ? styles.dropped : ''}>{step.users_dropped}</td>
                <td><span className={styles.dropRate} style={{ color: step.drop_rate > 20 ? '#ef4444' : step.drop_rate > 10 ? '#f59e0b' : '#10b981' }}>{step.drop_rate}%</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function Analytics() {
  const [industry, setIndustry] = useState('SaaS');
  const { data: dropoffs, loading: loadingDropoffs, refetch } = useApi(fetchDropoffPoints);
  const { data: explanations, loading: loadingExplanations } = useApi(fetchExplanations);
  const { data: heatmap, loading: loadingHeatmap } = useApi(fetchHeatmap);

  const explanationData = explanations?.distribution || [];
  const heatmapData = heatmap || [];

  return (
    <div>
      <Header title="Analytics" subtitle="Funnel analysis, drop-off points & inaction explanations" onRefresh={refetch} />
      <div className={styles.content}>
        <Card>
          <CardHeader title="Conversion Funnel" subtitle="Step-by-step drop-off analysis"
            action={
              <select className={styles.select} value={industry} onChange={e => setIndustry(e.target.value)} aria-label="Select industry">
                {INDUSTRIES.map(i => <option key={i} value={i}>{i}</option>)}
              </select>
            }
          />
          <FunnelView industry={industry} />
        </Card>

        <div className={styles.twoCol}>
          <Card>
            <CardHeader title="Inaction Explanations" subtitle="Why users stopped acting" />
            {loadingExplanations ? <PageSpinner /> : (
              <>
                <ResponsiveContainer width="100%" height={220}>
                  <PieChart>
                    <Pie data={explanationData} dataKey="count" nameKey="explanation" cx="50%" cy="50%" innerRadius={50} outerRadius={80} paddingAngle={3}>
                      {explanationData.map(entry => <Cell key={entry.explanation} fill={EXPLANATION_COLORS[entry.explanation] || '#8b8fa8'} />)}
                    </Pie>
                    <Tooltip content={<CustomTooltip />} />
                    <Legend formatter={v => <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>{v}</span>} />
                  </PieChart>
                </ResponsiveContainer>
                <div className={styles.explanationList}>
                  {explanationData.map(e => (
                    <div key={e.explanation} className={styles.explanationRow}>
                      <span className={styles.explanationDot} style={{ background: EXPLANATION_COLORS[e.explanation] }} />
                      <span className={styles.explanationName}>{e.explanation}</span>
                      <span className={styles.explanationPct}>{e.percentage}%</span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </Card>

          <Card>
            <CardHeader title="Top Drop-off Points" subtitle="Most common inaction locations" />
            {loadingDropoffs ? <PageSpinner /> : (
              <ResponsiveContainer width="100%" height={300}>
                <BarChart data={(dropoffs || []).slice(0, 8)} layout="vertical" barSize={16}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" horizontal={false} />
                  <XAxis type="number" tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="dropoff_point" width={160} tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,0.04)' }} />
                  <Bar dataKey="count" name="Sessions" radius={[0, 4, 4, 0]}>
                    {(dropoffs || []).slice(0, 8).map((_, i) => <Cell key={i} fill={i < 3 ? '#ef4444' : i < 6 ? '#f59e0b' : '#4f8ef7'} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </Card>
        </div>

        <Card>
          <CardHeader title="UI Zone Interaction Heatmap" subtitle="Click intensity and inaction rate per UI zone" />
          {loadingHeatmap ? <PageSpinner /> : (
            <div className={styles.heatmapGrid}>
              {heatmapData.map(zone => {
                const intensity = zone.inaction_rate;
                const bg = intensity > 0.7 ? 'rgba(239,68,68,0.15)' : intensity > 0.4 ? 'rgba(245,158,11,0.12)' : 'rgba(16,185,129,0.12)';
                const border = intensity > 0.7 ? 'rgba(239,68,68,0.3)' : intensity > 0.4 ? 'rgba(245,158,11,0.3)' : 'rgba(16,185,129,0.3)';
                const textColor = intensity > 0.7 ? '#ef4444' : intensity > 0.4 ? '#f59e0b' : '#10b981';
                return (
                  <div key={zone.zone} className={styles.heatmapCell} style={{ background: bg, borderColor: border }}>
                    <p className={styles.heatmapZone}>{zone.zone.replace(/_/g, ' ')}</p>
                    <p className={styles.heatmapClicks}>{zone.clicks} clicks</p>
                    <p className={styles.heatmapInaction} style={{ color: textColor }}>{Math.round(zone.inaction_rate * 100)}% inaction</p>
                    <p className={styles.heatmapTime}>{zone.avg_time_spent_seconds}s avg</p>
                  </div>
                );
              })}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
