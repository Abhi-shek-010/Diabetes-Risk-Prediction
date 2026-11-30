import React from 'react';
import { AlertCircle, ArrowRight, FileText, GitCommit, Layers, ShieldAlert } from 'lucide-react';
import { useArtifacts } from '../hooks/useArtifacts';

const PIPELINE_STEPS = [
  {
    step: '1. Validation & Profiling',
    detail: 'Schema checks, duplicate scan, BP anomaly flagging, and eda_summary.json export.',
  },
  {
    step: '2. Stratified 80/20 Split',
    detail: '12,000 train / 3,000 untouched holdout test rows (random_state=42).',
  },
  {
    step: '3. ColumnTransformer',
    detail: 'Median imputation + StandardScaler (num); Mode imputation + OneHotEncoder (cat).',
  },
  {
    step: '4. XGBoost + Thresholding',
    detail: '5-fold CV winner tuned via RandomizedSearchCV; F2 screening threshold 0.19.',
  },
  {
    step: '5. ONNX WASM Inference',
    detail: '214 KB model.onnx (zipmap=False) running 100% client-side in-browser.',
  },
];

export default function MethodologyPage() {
  const { data, loading, error } = useArtifacts(['metrics.json']);
  const metrics = data['metrics.json'];

  if (loading) {
    return <div className="h-64 bg-white rounded-xl border border-slate-200 animate-pulse" />;
  }

  if (error) {
    return (
      <div className="bg-rose-50 border border-rose-200 text-rose-800 p-4 rounded-xl text-sm">
        Failed to load model card metadata: {error}
      </div>
    );
  }

  const meta = metrics.metadata;

  return (
    <div className="space-y-6">
      {/* Medical Disclaimer Banner */}
      <div className="bg-amber-50 border border-amber-300 rounded-xl p-5 flex gap-3 items-start">
        <ShieldAlert className="w-6 h-6 text-amber-700 shrink-0 mt-0.5" />
        <div>
          <h2 className="text-sm font-bold text-amber-900">
            Medical & Clinical Research Disclaimer
          </h2>
          <p className="text-xs text-amber-800 mt-1 leading-relaxed">
            This application is an educational and research screening demonstration only. It is{' '}
            <strong>not</strong> a certified medical device and must <strong>not</strong> be used for
            clinical diagnosis, treatment decisions, or emergency triage. Always consult a qualified
            healthcare professional for diabetes screening and interpretation of fasting blood sugar or
            HbA1c laboratory results.
          </p>
        </div>
      </div>

      {/* Header */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
        <h1 className="text-xl font-bold text-slate-900 flex items-center gap-2">
          <FileText className="w-5 h-5 text-teal-600" />
          Model Card & End-to-End Methodology
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">
          Architecture, build provenance, limitations, and clinical governance.
        </p>
      </div>

      {/* Pipeline Overview */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-4">
        <h2 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
          <Layers className="w-4 h-4 text-teal-600" />
          Leakage-Free ML & Deployment Pipeline
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {PIPELINE_STEPS.map((s, idx) => (
            <div key={s.step} className="relative bg-slate-50 p-3.5 rounded-lg border border-slate-200">
              <div className="text-xs font-bold text-teal-700">{s.step}</div>
              <p className="text-[11px] text-slate-600 mt-1 leading-relaxed">{s.detail}</p>
              {idx < PIPELINE_STEPS.length - 1 && (
                <ArrowRight className="hidden md:block w-4 h-4 text-slate-300 absolute -right-2.5 top-1/2 -translate-y-1/2 z-10 bg-white rounded-full" />
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Build Provenance */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-3">
        <h2 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
          <GitCommit className="w-4 h-4 text-teal-600" />
          Build Provenance (`metrics.json`)
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          {[
            ['Model Name', meta.model_name],
            ['Model Family', meta.model_family],
            ['Calibration', meta.calibration_method],
            ['Git Commit', meta.git_commit],
            ['Train / Test Rows', `${meta.train_rows.toLocaleString()} / ${meta.test_rows.toLocaleString()}`],
            ['Optimal Screening Threshold', meta.optimal_threshold],
            ['Risk Tier Cutoffs', `Low < ${meta.risk_tier_thresholds.low_max} | High ≥ ${meta.risk_tier_thresholds.moderate_max}`],
            ['Trained At (UTC)', new Date(meta.trained_at_utc).toLocaleString()],
          ].map(([k, v]) => (
            <div key={k} className="bg-slate-50 p-3 rounded-lg border border-slate-100">
              <div className="text-slate-400">{k}</div>
              <div className="font-mono font-semibold text-slate-800 mt-0.5 break-all">{String(v)}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Limitations & Fairness */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs space-y-3">
        <h2 className="text-sm font-semibold text-slate-800 flex items-center gap-1.5">
          <AlertCircle className="w-4 h-4 text-teal-600" />
          Dataset Limitations & Fairness Considerations
        </h2>
        <ul className="list-disc pl-5 space-y-1.5 text-xs text-slate-600 leading-relaxed">
          <li>
            <strong>Geographic & Demographic Scope:</strong> Categorical <code>city</code> values reflect
            18 Indian urban centers; generalizability to rural populations or other countries is not
            guaranteed without external validation.
          </li>
          <li>
            <strong>Missingness in Self-Reported Lifestyle Fields:</strong>{' '}
            <code>alcohol_consumption</code> has 25.25% missingness and <code>smoking_status</code> /{' '}
            <code>income_bracket</code> have ~3.1% missingness, imputed via training-set mode.
          </li>
          <li>
            <strong>Glycemic Dominance:</strong> SHAP attribution shows{' '}
            <code>fasting_blood_sugar</code> (42.5%) and <code>hba1c_level</code> (30.5%) dominate risk
            scoring; predictions without lab values rely on median imputation and carry higher uncertainty.
          </li>
          <li>
            <strong>Threshold Trade-off:</strong> The default screening threshold (<code>0.19</code>)
            prioritizes sensitivity (Recall = 94.1% on elevated risk) over specificity (67.5%) to
            minimize missed elevated-risk cases.
          </li>
        </ul>
      </div>
    </div>
  );
}
