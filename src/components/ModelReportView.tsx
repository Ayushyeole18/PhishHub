import { useRef } from 'react';
import { AlertTriangle, FileJson, Trash2, Upload } from 'lucide-react';
import type { LoadedReports } from '../lib/phishguardCore';

interface ModelReportViewProps {
  reports: LoadedReports;
  uploadError: string | null;
  onUploadFiles: (files: FileList) => void;
  onClear: () => void;
}

function fmtPct(val: unknown): string {
  return typeof val === 'number' && Number.isFinite(val) ? `${(val * 100).toFixed(2)}%` : 'NOT AVAILABLE';
}

function fmtVal(val: unknown): string {
  if (val === null || val === undefined || val === '') return 'NOT AVAILABLE';
  if (typeof val === 'number') return Number.isFinite(val) ? val.toLocaleString() : 'NOT AVAILABLE';
  return String(val);
}

function fmtDrop(val: unknown): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return 'NOT AVAILABLE';
  const pp = val * 100;
  return `${pp >= 0 ? '+' : ''}${pp.toFixed(2)} pp`;
}

export function ModelReportView({
  reports,
  uploadError,
  onUploadFiles,
  onClear,
}: ModelReportViewProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);

  const loadedKeys = (Object.keys(reports) as Array<keyof LoadedReports>).filter((k) => Boolean(reports[k]));
  const hasAnyReport = loadedKeys.length > 0;
  const isDemo = Object.values(reports).some((r) => Boolean(r && r.demo === true));

  const dataSum = reports.data_summary;
  const gen = reports.generalization;
  const evasion = reports.evasion;
  const thresh = reports.thresholds;
  const explain = reports.explainability;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#E6EDF3]">Model Evaluation Report</h1>
          <p className="mt-1 text-sm text-[#94A3B8]">
            Displays real metrics directly from JSON files produced by{' '}
            <code className="font-mono text-xs text-[#E6EDF3]">notebooks/phishguard_colab.ipynb</code>. No numbers are
            pre-filled or invented.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <input
            ref={inputRef}
            type="file"
            accept=".json,application/json"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onUploadFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="inline-flex items-center gap-2 rounded-lg bg-[#22D3EE] px-4 py-2 text-sm font-medium text-[#0B1117] transition-colors hover:bg-[#06B6D4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22D3EE] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="h-4 w-4" aria-hidden="true" />
            Load reports/*.json
          </button>
          {hasAnyReport && (
            <button
              type="button"
              onClick={onClear}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#263042] bg-[#161B26] px-3.5 py-2 text-sm font-medium text-[#E6EDF3] transition-colors hover:border-[#38465E] hover:bg-[#1E2534] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22D3EE] whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Trash2 className="h-4 w-4 text-[#94A3B8]" aria-hidden="true" />
              Clear
            </button>
          )}
        </div>
      </div>

      {uploadError && (
        <div
          role="alert"
          className="rounded-xl border border-[#F87171]/40 bg-[#F87171]/10 px-4 py-3 text-sm text-[#FCA5A5]"
        >
          {uploadError}
        </div>
      )}

      {isDemo && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-[#FBBF24]/50 bg-[#FBBF24]/10 p-4 text-sm text-[#FDE68A]"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#FBBF24]" aria-hidden="true" />
          <div>
            <p className="font-semibold text-[#FBBF24]">DEMO ONLY — NOT REAL RESULTS</p>
            <p className="mt-0.5 text-[#FDE68A]/90">
              One or more loaded reports have <code className="font-mono text-xs">demo: true</code>. They were
              generated using the built-in fallback sample dataset because external datasets could not be fetched. Do
              not cite these numbers as real benchmark performance.
            </p>
          </div>
        </div>
      )}

      {!hasAnyReport ? (
        <div className="rounded-xl border border-[#263042] bg-[#161B26] p-8">
          <div className="flex items-start gap-4">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-[#263042] bg-[#0E1117]">
              <FileJson className="h-5 w-5 text-[#22D3EE]" aria-hidden="true" />
            </div>
            <div className="max-w-2xl">
              <h2 className="text-base font-semibold text-[#E6EDF3]">No evaluation reports loaded yet</h2>
              <p className="mt-1.5 text-sm leading-relaxed text-[#94A3B8]">
                PhishGuard never displays fabricated accuracy, F1, or evasion numbers. Run the Colab training notebook
                to generate your real artifacts, then select the resulting JSON files from your computer to inspect them
                here.
              </p>

              <ol className="mt-5 space-y-2.5 text-sm text-[#E6EDF3]">
                <li className="flex gap-3">
                  <span className="font-mono text-xs text-[#22D3EE]">01</span>
                  <span>
                    Open <code className="font-mono text-xs text-[#22D3EE]">notebooks/phishguard_colab.ipynb</code> in
                    Google Colab and run all cells (typically under 30 minutes on free Colab).
                  </span>
                </li>
                <li className="flex gap-3">
                  <span className="font-mono text-xs text-[#22D3EE]">02</span>
                  <span>
                    Download and extract <code className="font-mono text-xs text-[#22D3EE]">phishguard_artifacts.zip</code>{' '}
                    containing <code className="font-mono text-xs">models/</code> and{' '}
                    <code className="font-mono text-xs">reports/</code>.
                  </span>
                </li>
                <li className="flex gap-3">
                  <span className="font-mono text-xs text-[#22D3EE]">03</span>
                  <span>
                    Click <strong className="font-medium text-[#E6EDF3]">Load reports/*.json</strong> above and select{' '}
                    <code className="font-mono text-xs">data_summary.json</code>,{' '}
                    <code className="font-mono text-xs">generalization.json</code>,{' '}
                    <code className="font-mono text-xs">evasion.json</code>,{' '}
                    <code className="font-mono text-xs">thresholds.json</code>, or{' '}
                    <code className="font-mono text-xs">explainability.json</code>.
                  </span>
                </li>
              </ol>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          <div className="text-xs text-[#94A3B8]">
            Loaded files:{' '}
            <span className="font-mono text-[#E6EDF3]">
              {loadedKeys.map((k) => `${k}.json`).join(' · ')}
            </span>
          </div>

          {/* 1. Dataset Summary */}
          {dataSum && (
            <section className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
              <h2 className="text-base font-semibold text-[#E6EDF3]">1. Dataset Summary</h2>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-[#263042] text-xs font-medium text-[#94A3B8]">
                      <th className="py-2.5 pr-4">Task</th>
                      <th className="py-2.5 pr-4">Training Source</th>
                      <th className="py-2.5 pr-4 text-right">Cleaned Rows</th>
                      <th className="py-2.5 pr-4 text-right">Phishing</th>
                      <th className="py-2.5 pr-4 text-right">Benign</th>
                      <th className="py-2.5 text-right">OOD Test Rows</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#263042]/70">
                    {[
                      { label: 'URLs', sec: dataSum.url_data ?? {} },
                      { label: 'Emails', sec: dataSum.email_data ?? {} },
                    ].map(({ label, sec }) => (
                      <tr key={label} className="hover:bg-[#1E2534]/50">
                        <td className="py-3 pr-4 font-medium text-[#E6EDF3]">{label}</td>
                        <td className="py-3 pr-4 font-mono text-xs text-[#94A3B8]">{fmtVal(sec.train_source)}</td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                          {fmtVal(sec.cleaned_rows)}
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#F87171]">
                          {fmtVal(sec.phishing_count)}
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#34D399]">
                          {fmtVal(sec.benign_count)}
                        </td>
                        <td className="py-3 text-right font-mono tabular-nums text-[#E6EDF3]">
                          {fmtVal(sec.ood_rows)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* 2. Generalization */}
          {gen && (
            <section className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
              <h2 className="text-base font-semibold text-[#E6EDF3]">
                2. Generalization: In-Distribution vs Different Source (OOD)
              </h2>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-[#263042] text-xs font-medium text-[#94A3B8]">
                      <th className="py-2.5 pr-4">Model</th>
                      <th className="py-2.5 pr-4 text-right">In-Dist Acc</th>
                      <th className="py-2.5 pr-4 text-right">In-Dist F1</th>
                      <th className="py-2.5 pr-4 text-right">In-Dist AUC</th>
                      <th className="py-2.5 pr-4 text-right">OOD Acc</th>
                      <th className="py-2.5 pr-4 text-right">OOD F1</th>
                      <th className="py-2.5 pr-4 text-right">OOD AUC</th>
                      <th className="py-2.5 text-right">F1 Change</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#263042]/70">
                    {[
                      { label: 'URL Classifier', sec: gen.url ?? {} },
                      { label: 'Email Classifier', sec: gen.email ?? {} },
                    ].map(({ label, sec }) => {
                      const inD = sec.in_dist ?? {};
                      const ood = sec.ood ?? {};
                      return (
                        <tr key={label} className="hover:bg-[#1E2534]/50">
                          <td className="py-3 pr-4 font-medium text-[#E6EDF3]">
                            {label}{' '}
                            <span className="font-mono text-xs font-normal text-[#94A3B8]">
                              ({sec.selected_model ?? 'N/A'})
                            </span>
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                            {fmtPct(inD.accuracy)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                            {fmtPct(inD.f1)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                            {fmtPct(inD.roc_auc)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                            {fmtPct(ood.accuracy)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                            {fmtPct(ood.f1)}
                          </td>
                          <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                            {fmtPct(ood.roc_auc)}
                          </td>
                          <td className="py-3 text-right font-mono tabular-nums text-[#22D3EE]">
                            {fmtDrop(sec.f1_drop)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {(['url', 'email'] as const).map((key) => {
                const warnings: string[] = Array.isArray(gen[key]?.leakage_warnings)
                  ? gen[key].leakage_warnings
                  : [];
                if (warnings.length === 0) return null;
                return (
                  <div
                    key={key}
                    className="mt-4 rounded-lg border border-[#FBBF24]/40 bg-[#FBBF24]/10 p-3.5 text-sm text-[#FDE68A]"
                  >
                    <p className="font-medium text-[#FBBF24]">{key.toUpperCase()} Leakage Warnings</p>
                    <ul className="mt-1.5 list-disc space-y-1 pl-5 text-xs">
                      {warnings.map((w, idx) => (
                        <li key={idx}>{w}</li>
                      ))}
                    </ul>
                  </div>
                );
              })}
            </section>
          )}

          {/* 3. Evasion & Adversarial Training */}
          {evasion && (
            <section className="rounded-xl border border-[#263042] bg-[#161B26] p-5 space-y-5">
              <h2 className="text-base font-semibold text-[#E6EDF3]">3. Evasion &amp; Adversarial Training Results</h2>
              {[
                { label: 'URL Evasion', sec: evasion.url ?? {} },
                { label: 'Email Evasion', sec: evasion.email ?? {} },
              ].map(({ label, sec }) => {
                const muts: Record<string, any> = sec.mutations ?? {};
                const entries = Object.entries(muts);
                const adv = sec.adversarial_training;
                return (
                  <div key={label} className="space-y-3">
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <h3 className="text-sm font-medium text-[#E6EDF3]">{label}</h3>
                      <span className="font-mono text-xs text-[#94A3B8]">
                        Tested on {fmtVal(sec.sample_size)} phishing items
                      </span>
                    </div>
                    {entries.length > 0 && (
                      <div className="overflow-x-auto">
                        <table className="w-full border-collapse text-left text-sm">
                          <thead>
                            <tr className="border-b border-[#263042] text-xs font-medium text-[#94A3B8]">
                              <th className="py-2 pr-4">Mutation</th>
                              <th className="py-2 pr-4 text-right">Detection Before</th>
                              <th className="py-2 pr-4 text-right">Detection After</th>
                              <th className="py-2 text-right">Evasion Rate</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#263042]/70">
                            {entries.map(([mname, mdata]) => (
                              <tr key={mname} className="hover:bg-[#1E2534]/50">
                                <td className="py-2.5 pr-4 font-mono text-xs text-[#E6EDF3]">{mname}</td>
                                <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                                  {fmtPct(mdata?.before_rate)}
                                </td>
                                <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                                  {fmtPct(mdata?.after_rate)}
                                </td>
                                <td className="py-2.5 text-right font-mono tabular-nums text-[#FBBF24]">
                                  {fmtPct(mdata?.evasion_rate)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    {adv && (
                      <p className="text-xs text-[#94A3B8]">
                        Adversarial training: Combined-mutation recall{' '}
                        <span className="font-mono text-[#E6EDF3]">
                          {fmtPct(adv.combined_mutation_recall_before)} → {fmtPct(adv.combined_mutation_recall_after)}
                        </span>{' '}
                        · Clean F1{' '}
                        <span className="font-mono text-[#E6EDF3]">
                          {fmtPct(adv.clean_f1_before)} → {fmtPct(adv.clean_f1_after)}
                        </span>
                      </p>
                    )}
                  </div>
                );
              })}
            </section>
          )}

          {/* 4. Threshold Tuning */}
          {thresh && (
            <section className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
              <h2 className="text-base font-semibold text-[#E6EDF3]">4. Threshold Tuning &amp; False Alarm Trade-Off</h2>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-[#263042] text-xs font-medium text-[#94A3B8]">
                      <th className="py-2.5 pr-4">Task</th>
                      <th className="py-2.5 pr-4 text-right">Default Thresh</th>
                      <th className="py-2.5 pr-4 text-right">Default Recall</th>
                      <th className="py-2.5 pr-4 text-right">Default FP / 1k</th>
                      <th className="py-2.5 pr-4 text-right">Rec. Thresh</th>
                      <th className="py-2.5 pr-4 text-right">Rec. Recall</th>
                      <th className="py-2.5 text-right">Rec. FP / 1k</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#263042]/70">
                    {[
                      { label: 'URL', sec: thresh.url ?? {} },
                      { label: 'Email', sec: thresh.email ?? {} },
                    ].map(({ label, sec }) => (
                      <tr key={label} className="hover:bg-[#1E2534]/50">
                        <td className="py-3 pr-4 font-medium text-[#E6EDF3]">{label}</td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                          {fmtVal(sec.default_threshold ?? 0.5)}
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                          {fmtPct(sec.default_recall)}
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#E6EDF3]">
                          {fmtVal(sec.default_fp_per_1000)}
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#22D3EE]">
                          {fmtVal(sec.recommended_threshold)}
                        </td>
                        <td className="py-3 pr-4 text-right font-mono tabular-nums text-[#34D399]">
                          {fmtPct(sec.recommended_recall)}
                        </td>
                        <td className="py-3 text-right font-mono tabular-nums text-[#E6EDF3]">
                          {fmtVal(sec.recommended_fp_per_1000)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* 5. Global Explainability */}
          {explain && (
            <section className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
              <h2 className="text-base font-semibold text-[#E6EDF3]">5. Global Explainability Summary</h2>
              <div className="mt-4 grid gap-6 md:grid-cols-2">
                <div>
                  <h3 className="text-xs font-medium uppercase tracking-wider text-[#94A3B8]">
                    URL Top Features ({fmtVal(explain.url?.method)})
                  </h3>
                  {Array.isArray(explain.url?.top_features) && explain.url.top_features.length > 0 ? (
                    <ul className="mt-3 divide-y divide-[#263042]/60 text-sm">
                      {explain.url.top_features.slice(0, 10).map((f: any, idx: number) => (
                        <li key={idx} className="flex items-center justify-between py-1.5">
                          <span className="font-mono text-xs text-[#E6EDF3]">{fmtVal(f.feature ?? f.name ?? f[0])}</span>
                          <span className="font-mono text-xs tabular-nums text-[#22D3EE]">
                            {typeof (f.importance ?? f.value ?? f[1]) === 'number'
                              ? Number(f.importance ?? f.value ?? f[1]).toFixed(4)
                              : fmtVal(f.importance ?? f.value ?? f[1])}
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-[#94A3B8]">NOT AVAILABLE</p>
                  )}
                </div>

                <div>
                  <h3 className="text-xs font-medium uppercase tracking-wider text-[#94A3B8]">
                    Email Top Phishing Terms ({fmtVal(explain.email?.method)})
                  </h3>
                  {Array.isArray(explain.email?.top_phishing_terms) && explain.email.top_phishing_terms.length > 0 ? (
                    <ul className="mt-3 divide-y divide-[#263042]/60 text-sm">
                      {explain.email.top_phishing_terms.slice(0, 10).map((t: any, idx: number) => (
                        <li key={idx} className="flex items-center justify-between py-1.5">
                          <span className="font-mono text-xs text-[#E6EDF3]">{fmtVal(t.term ?? t.feature ?? t[0])}</span>
                          <span className="font-mono text-xs tabular-nums text-[#F87171]">
                            {typeof (t.weight ?? t.importance ?? t[1]) === 'number'
                              ? Number(t.weight ?? t.importance ?? t[1]).toFixed(4)
                              : fmtVal(t.weight ?? t.importance ?? t[1])}
                          </span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-2 text-xs text-[#94A3B8]">NOT AVAILABLE</p>
                  )}
                </div>
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
