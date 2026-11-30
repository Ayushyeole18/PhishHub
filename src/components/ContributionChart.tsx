import type { ContributionItem } from '../lib/phishguardCore';

interface ContributionChartProps {
  items: ContributionItem[];
  title: string;
}

export function ContributionChart({ items, title }: ContributionChartProps) {
  if (items.length === 0) {
    return (
      <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
        <h3 className="text-sm font-semibold text-[#E6EDF3]">{title}</h3>
        <p className="mt-3 text-sm text-[#94A3B8]">
          No strong feature signals triggered for this input.
        </p>
      </div>
    );
  }

  const maxAbs = Math.max(...items.map((item) => Math.abs(item.impact)), 0.1);

  return (
    <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
      <div className="flex items-baseline justify-between gap-4">
        <h3 className="text-sm font-semibold text-[#E6EDF3]">{title}</h3>
        <span className="text-xs text-[#94A3B8]">+ pushes phishing · - pushes safe</span>
      </div>

      <div className="mt-4 space-y-3" role="img" aria-label={title}>
        {items.map((item) => {
          const isRisk = item.impact >= 0;
          const pct = Math.max(4, Math.min(100, (Math.abs(item.impact) / maxAbs) * 100));
          return (
            <div key={item.label} className="grid grid-cols-[minmax(120px,175px)_1fr_64px] items-center gap-3">
              <span className="truncate font-mono text-xs text-[#E6EDF3]" title={item.label}>
                {item.label}
              </span>
              <div className="relative h-2.5 w-full overflow-hidden rounded bg-[#0E1117]">
                <div
                  className={`h-full rounded transition-opacity duration-150 ${
                    isRisk ? 'bg-[#F87171]' : 'bg-[#34D399]'
                  }`}
                  style={{ width: `${pct}%` }}
                />
              </div>
              <span
                className={`text-right font-mono text-xs tabular-nums ${
                  isRisk ? 'text-[#F87171]' : 'text-[#34D399]'
                }`}
              >
                {item.impact >= 0 ? `+${item.impact.toFixed(2)}` : item.impact.toFixed(2)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
