import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { Layout } from './components/layout/Layout';
import { Dashboard } from './pages/Dashboard/Dashboard';
import { Users } from './pages/Users/Users';
import { UserDetail } from './pages/Users/UserDetail';
import { Sessions } from './pages/Sessions/Sessions';
import { SessionDetail } from './pages/Sessions/SessionDetail';
import { Analytics } from './pages/Analytics/Analytics';
import { Predict } from './pages/Predict/Predict';

function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/"                    element={<Dashboard />} />
          <Route path="/users"               element={<Users />} />
          <Route path="/users/:userId"       element={<UserDetail />} />
          <Route path="/sessions"            element={<Sessions />} />
          <Route path="/sessions/:sessionId" element={<SessionDetail />} />
          <Route path="/analytics"           element={<Analytics />} />
          <Route path="/predict"             element={<Predict />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
