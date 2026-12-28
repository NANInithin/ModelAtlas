import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@xyflow/react/dist/style.css';
import './index.css';
import { App } from './App';
import { SignInPage } from './components/SignInPage';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {window.location.pathname === '/sign-in' ? <SignInPage /> : <App />}
  </StrictMode>,
);
