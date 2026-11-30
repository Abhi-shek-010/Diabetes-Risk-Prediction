import React from 'react';

const TIER_STYLES = {
  Low: {
    stroke: '#10b981',
    badge: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    text: 'text-emerald-600',
  },
  Moderate: {
    stroke: '#f59e0b',
    badge: 'bg-amber-50 text-amber-700 border-amber-200',
    text: 'text-amber-600',
  },
  High: {
    stroke: '#ef4444',
    badge: 'bg-rose-50 text-rose-700 border-rose-200',
    text: 'text-rose-600',
  },
};

export default function RiskGauge({ probability, riskTier, classProbs }) {
  const pct = Math.round(Math.min(100, Math.max(0, (probability || 0) * 100)) * 10) / 10;
  const style = TIER_STYLES[riskTier] || TIER_STYLES.Low;

  const radius = 64;
  const circumference = Math.PI * radius;
  const offset = circumference - (pct / 100) * circumference;

  return (
    <div className="flex flex-col items-center">
      <div className="relative w-48 h-28 flex items-end justify-center">
        <svg viewBox="0 0 160 95" className="w-48 h-28 overflow-visible">
          <path
            d="M 16 80 A 64 64 0 0 1 144 80"
            fill="none"
            stroke="#e2e8f0"
            strokeWidth="14"
            strokeLinecap="round"
          />
          <path
            d="M 16 80 A 64 64 0 0 1 144 80"
            fill="none"
            stroke={style.stroke}
            strokeWidth="14"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            style={{ transition: 'stroke-dashoffset 600ms ease-out, stroke 300ms ease' }}
          />
        </svg>
        <div className="absolute bottom-1 text-center">
          <div className={`text-3xl font-bold tracking-tight ${style.text}`}>{pct.toFixed(1)}%</div>
          <div className="text-[11px] uppercase tracking-wider text-slate-500 font-medium">
            Elevated Risk
          </div>
        </div>
      </div>

      <span
        className={`mt-2 inline-flex items-center px-3 py-1 rounded-full text-xs font-semibold border ${style.badge}`}
      >
        {riskTier} Risk Tier
      </span>

      {classProbs && (
        <div className="w-full mt-4 space-y-2">
          {['Low', 'Moderate', 'High'].map((cls) => {
            const val = (classProbs[cls] || 0) * 100;
            const barColor =
              cls === 'Low' ? 'bg-emerald-500' : cls === 'Moderate' ? 'bg-amber-500' : 'bg-rose-500';
            return (
              <div key={cls} className="text-xs">
                <div className="flex justify-between text-slate-600 mb-0.5">
                  <span>{cls}</span>
                  <span className="font-mono font-medium">{val.toFixed(1)}%</span>
                </div>
                <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className={`h-full ${barColor} transition-all duration-500`}
                    style={{ width: `${Math.min(100, val)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
