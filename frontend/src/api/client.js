import axios from 'axios';

const BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

const client = axios.create({
  baseURL: BASE_URL,
  timeout: 10000,
  headers: { 'Content-Type': 'application/json' },
});

export const fetchSummary = () => client.get('/dashboard/summary').then(r => r.data);

export const fetchUsers = (page = 1, perPage = 20) =>
  client.get('/users', { params: { page, per_page: perPage } }).then(r => r.data);

export const fetchUserScore = (userId) =>
  client.get(`/users/${userId}/inaction-score`).then(r => r.data);

export const fetchSessions = (page = 1, perPage = 20, userId = null) =>
  client.get('/sessions', { params: { page, per_page: perPage, user_id: userId } }).then(r => r.data);

export const fetchSessionDetail = (sessionId) =>
  client.get(`/sessions/${sessionId}`).then(r => r.data);

export const fetchFunnel = (industry = 'SaaS') =>
  client.get('/analytics/funnel', { params: { industry } }).then(r => r.data);

export const fetchHeatmap = () =>
  client.get('/analytics/heatmap').then(r => r.data);

export const fetchDropoffPoints = () =>
  client.get('/analytics/dropoff-points').then(r => r.data);

export const fetchExplanations = () =>
  client.get('/analytics/explanations').then(r => r.data);

export const predictInaction = (payload) =>
  client.post('/predict/inaction', payload).then(r => r.data);
