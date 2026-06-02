import React, { useState } from 'react';
import { Zap, Plus, Trash2, AlertTriangle, CheckCircle } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { Header } from '../../components/layout/Header';
import { Card, CardHeader } from '../../components/ui/Card';
import { RiskBadge } from '../../components/ui/Badge';
import { Spinner } from '../../components/ui/Spinner';
import { predictInaction } from '../../api/client';
import styles from './Predict.module.css';

const SAMPLE_ACTIONS = ['landing_page','signup_start','email_entered','password_set','onboarding_step1','onboarding_step2','pricing_view','checkout_start','payment_entry','form_fill','document_upload','review_screen'];
const EXPLANATION_COLORS = { 'UI Friction': '#4f8ef7', 'Cognitive Overload': '#8b5cf6', 'Confusion': '#f59e0b', 'Trust Issues': '#ef4444', 'Lack of Intent': '#06b6d4' };

export function Predict() {
  const [userId, setUserId] = useState('USR-DEMO01');
  const [actions, setActions] = useState(['landing_page', 'signup_start', 'email_entered']);
  const [timeGaps, setTimeGaps] = useState([5, 30, 120]);
  const [newAction, setNewAction] = useState('');
  const [newGap, setNewGap] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const addAction = () => {
    const action = newAction.trim();
    if (!action) return;
    setActions(prev => [...prev, action]);
    setTimeGaps(prev => [...prev, parseInt(newGap) || 30]);
    setNewAction('');
    setNewGap('');
  };

  const removeAction = (i) => {
    setActions(prev => prev.filter((_, idx) => idx !== i));
    setTimeGaps(prev => prev.filter((_, idx) => idx !== i));
  };

  const handlePreset = (preset) => {
    setActions(preset);
    setTimeGaps(preset.map(() => Math.floor(Math.random() * 120) + 5));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await predictInaction({ user_id: userId, actions, time_gaps: timeGaps });
      setResult(data);
    } catch (err) {
      setError(err?.response?.data?.error || err.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  const nextActionData = result
    ? Object.entries(result.next_action_probabilities).map(([name, value]) => ({ name, value: Math.round(value * 100) }))
    : [];

  return (
    <div>
      <Header title="Predict Inaction" subtitle="Submit a user action sequence to get inaction probability" />
      <div className={styles.content}>
        <div className={styles.grid}>
          <div className={styles.formCol}>
            <Card>
              <CardHeader title="Action Sequence Input" subtitle="Build the user's action history" />
              <form onSubmit={handleSubmit} className={styles.form}>
                <div className={styles.field}>
                  <label className={styles.label} htmlFor="userId">User ID</label>
                  <input id="userId" className={styles.input} value={userId} onChange={e => setUserId(e.target.value)} placeholder="e.g. USR-ABC123" />
                </div>

                <div className={styles.field}>
                  <p className={styles.label}>Quick Presets</p>
                  <div className={styles.presets}>
                    {[
                      { label: 'SaaS Onboarding', actions: ['landing_page','signup_start','email_entered','password_set'] },
                      { label: 'Checkout Drop', actions: ['product_view','add_to_cart','checkout_start','payment_entry'] },
                      { label: 'KYC Abandon', actions: ['app_open','kyc_start','id_upload','selfie_capture'] },
                    ].map(p => (
                      <button key={p.label} type="button" className={styles.presetBtn} onClick={() => handlePreset(p.actions)}>{p.label}</button>
                    ))}
                  </div>
                </div>

                <div className={styles.field}>
                  <p className={styles.label}>Actions ({actions.length})</p>
                  <div className={styles.actionList}>
                    {actions.map((action, i) => (
                      <div key={i} className={styles.actionItem}>
                        <span className={styles.actionIndex}>{i + 1}</span>
                        <span className={styles.actionName}>{action}</span>
                        <span className={styles.actionGap}>{timeGaps[i]}s</span>
                        <button type="button" className={styles.removeBtn} onClick={() => removeAction(i)} aria-label={`Remove ${action}`}><Trash2 size={13} /></button>
                      </div>
                    ))}
                  </div>
                </div>

                <div className={styles.addRow}>
                  <select className={styles.select} value={newAction} onChange={e => setNewAction(e.target.value)} aria-label="Select action">
                    <option value="">Select action…</option>
                    {SAMPLE_ACTIONS.map(a => <option key={a} value={a}>{a}</option>)}
                  </select>
                  <input className={styles.gapInput} type="number" placeholder="Gap (s)" value={newGap} onChange={e => setNewGap(e.target.value)} min={0} aria-label="Time gap in seconds" />
                  <button type="button" className={styles.addBtn} onClick={addAction} disabled={!newAction} aria-label="Add action"><Plus size={16} /></button>
                </div>

                {error && <div className={styles.errorMsg}><AlertTriangle size={14} /> {error}</div>}

                <button type="submit" className={styles.submitBtn} disabled={loading || actions.length === 0}>
                  {loading ? <Spinner size="sm" label="" /> : <Zap size={16} />}
                  {loading ? 'Predicting…' : 'Predict Inaction'}
                </button>
              </form>
            </Card>
          </div>

          <div className={styles.resultCol}>
            {!result && !loading && (
              <div className={styles.emptyResult}>
                <Zap size={40} className={styles.emptyIcon} />
                <p>Submit an action sequence to see the inaction prediction</p>
              </div>
            )}

            {result && (
              <>
                <Card>
                  <CardHeader title="Prediction Result" subtitle={`User: ${result.user_id}`} />
                  <div className={styles.scoreDisplay}>
                    <div className={styles.scoreBig} style={{ color: result.inaction_probability >= 0.7 ? '#ef4444' : result.inaction_probability >= 0.4 ? '#f59e0b' : '#10b981' }}>
                      {(result.inaction_probability * 100).toFixed(1)}%
                    </div>
                    <p className={styles.scoreLabel}>Inaction Probability</p>
                    <RiskBadge level={result.risk_level} />
                  </div>
                  <div className={styles.resultMeta}>
                    <div><p className={styles.metaLabel}>Predicted Cause</p><p className={styles.metaValue} style={{ color: EXPLANATION_COLORS[result.predicted_explanation] }}>{result.predicted_explanation}</p></div>
                    <div><p className={styles.metaLabel}>Actions Analyzed</p><p className={styles.metaValue}>{result.actions_analyzed}</p></div>
                  </div>
                  {result.risk_level === 'High' && <div className={styles.alertBanner}><AlertTriangle size={16} /> High inaction risk — intervention recommended</div>}
                  {result.risk_level === 'Low' && <div className={styles.successBanner}><CheckCircle size={16} /> Low inaction risk — user is progressing normally</div>}
                </Card>

                <Card>
                  <CardHeader title="Next Action Probabilities" subtitle="Expected next user actions" />
                  <ResponsiveContainer width="100%" height={200}>
                    <BarChart data={nextActionData} barSize={28}>
                      <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                      <XAxis dataKey="name" tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} axisLine={false} tickLine={false} unit="%" />
                      <Tooltip contentStyle={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, fontSize: 13 }} formatter={v => [`${v}%`, 'Probability']} />
                      <Bar dataKey="value" name="Probability" radius={[4, 4, 0, 0]}>
                        {nextActionData.map((_, i) => <Cell key={i} fill={['#4f8ef7','#8b5cf6','#06b6d4','#10b981'][i % 4]} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </Card>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
