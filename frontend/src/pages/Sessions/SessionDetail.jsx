import React from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { ArrowLeft, CheckCircle, XCircle, Clock, AlertTriangle } from 'lucide-react';
import { Header } from '../../components/layout/Header';
import { Card, CardHeader } from '../../components/ui/Card';
import { RiskBadge } from '../../components/ui/Badge';
import { PageSpinner } from '../../components/ui/Spinner';
import { useApi } from '../../hooks/useApi';
import { fetchSessionDetail } from '../../api/client';
import styles from './SessionDetail.module.css';

const EXPLANATION_COLORS = { 'UI Friction': '#4f8ef7', 'Cognitive Overload': '#8b5cf6', 'Confusion': '#f59e0b', 'Trust Issues': '#ef4444', 'Lack of Intent': '#06b6d4' };

export function SessionDetail() {
  const { sessionId } = useParams();
  const navigate = useNavigate();
  const { data, loading } = useApi(() => fetchSessionDetail(sessionId), [sessionId]);

  if (loading) return <PageSpinner />;
  if (!data) return null;

  const score = data.inaction_score;
  const color = score >= 0.7 ? '#ef4444' : score >= 0.4 ? '#f59e0b' : '#10b981';

  return (
    <div>
      <Header title="Session Detail" subtitle={sessionId} />
      <div className={styles.content}>
        <button className={styles.back} onClick={() => navigate('/sessions')}><ArrowLeft size={16} /> Back to Sessions</button>

        <div className={styles.summaryGrid}>
          <Card><div className={styles.summaryItem}>{data.completed ? <CheckCircle size={28} color="#10b981" /> : <XCircle size={28} color="#ef4444" />}<div><p className={styles.summaryLabel}>Status</p><p className={styles.summaryValue}>{data.completed ? 'Completed' : 'Dropped'}</p></div></div></Card>
          <Card><div className={styles.summaryItem}><Clock size={28} color="#4f8ef7" /><div><p className={styles.summaryLabel}>Steps</p><p className={styles.summaryValue}>{data.steps_completed} / {data.total_steps}</p></div></div></Card>
          <Card><div className={styles.summaryItem}><AlertTriangle size={28} style={{ color }} /><div><p className={styles.summaryLabel}>Inaction Score</p><p className={styles.summaryValue} style={{ color }}>{score.toFixed(3)}</p></div></div></Card>
          <Card><div className={styles.summaryItem}><div><p className={styles.summaryLabel}>Risk Level</p><RiskBadge level={data.risk_level} /></div></div></Card>
        </div>

        {data.explanation && (
          <div className={styles.explanationBanner} style={{ borderColor: (EXPLANATION_COLORS[data.explanation] || '#8b8fa8') + '55' }}>
            <span className={styles.explanationDot} style={{ background: EXPLANATION_COLORS[data.explanation] || '#8b8fa8' }} />
            <div>
              <p className={styles.explanationLabel}>Predicted Inaction Cause</p>
              <p className={styles.explanationValue} style={{ color: EXPLANATION_COLORS[data.explanation] }}>{data.explanation}</p>
            </div>
          </div>
        )}

        <Card>
          <CardHeader title="Event Timeline" subtitle={`${data.events.length} events recorded`} />
          <div className={styles.timeline}>
            {data.events.map((event, i) => (
              <div key={event.event_id} className={styles.timelineItem}>
                <div className={styles.timelineLeft}>
                  <div className={`${styles.timelineDot} ${event.is_dropoff ? styles.dropoffDot : ''}`} />
                  {i < data.events.length - 1 && <div className={styles.timelineLine} />}
                </div>
                <div className={`${styles.timelineCard} ${event.is_dropoff ? styles.dropoffCard : ''}`}>
                  <div className={styles.timelineHeader}>
                    <span className={styles.timelineAction}>{event.action}</span>
                    {event.is_dropoff && <span className={styles.dropoffTag}>⚠ Drop-off</span>}
                  </div>
                  <div className={styles.timelineMeta}>
                    <span>{new Date(event.timestamp).toLocaleTimeString()}</span>
                    <span>Gap: {event.time_gap_seconds}s</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
