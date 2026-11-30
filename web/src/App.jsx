import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Database,
  FileText,
  Table2,
} from 'lucide-react';
import PredictorPage from './pages/PredictorPage';
import PerformancePage from './pages/PerformancePage';
import RecordsPage from './pages/RecordsPage';
import DataInsightsPage from './pages/DataInsightsPage';
import MethodologyPage from './pages/MethodologyPage';

const ROUTES = [
  { id: 'predict', label: 'Test New Data', icon: Activity },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'records', label: 'Testing Records', icon: Table2 },
  { id: 'explorer', label: 'Data Explorer', icon: Database },
  { id: 'model-card', label: 'Model Card', icon: FileText },
];

function getRouteFromHash() {
  const hash = window.location.hash.replace(/^#\/?/, '');
  return ROUTES.some((r) => r.id === hash) ? hash : 'predict';
}

export default function App() {
  const [route, setRoute] = useState(getRouteFromHash);
  const [prefillRecord, setPrefillRecord] = useState(null);

  useEffect(() => {
    const onHashChange = () => setRoute(getRouteFromHash());
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const navigate = (id) => {
    window.location.hash = `#/${id}`;
    setRoute(id);
  };

  const handleInspectInPredictor = (features) => {
    setPrefillRecord({ ...features });
    navigate('predict');
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-teal-600 text-white flex items-center justify-center font-bold text-sm">
              DR
            </div>
            <div>
              <div className="text-sm font-bold leading-tight">Diabetes Risk Prediction</div>
              <div className="text-[11px] text-slate-500 leading-tight">
                Client-Side ONNX WASM Clinical Decision Support
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 overflow-x-auto">
            {ROUTES.map((r) => {
              const Icon = r.icon;
              const active = route === r.id;
              return (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => navigate(r.id)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition cursor-pointer ${
                    active
                      ? 'bg-teal-50 text-teal-700 border border-teal-200'
                      : 'text-slate-600 hover:bg-slate-100'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {r.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {route === 'predict' && (
          <PredictorPage
            prefillRecord={prefillRecord}
            onClearPrefill={() => setPrefillRecord(null)}
          />
        )}
        {route === 'performance' && <PerformancePage />}
        {route === 'records' && (
          <RecordsPage onInspectInPredictor={handleInspectInPredictor} />
        )}
        {route === 'explorer' && <DataInsightsPage />}
        {route === 'model-card' && <MethodologyPage />}
      </main>
    </div>
  );
}
