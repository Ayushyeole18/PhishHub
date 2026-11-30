import { useMemo, useState } from 'react';
import {
  BarChart3,
  ChevronDown,
  FlaskConical,
  Info,
  Mail,
  Menu,
  ShieldAlert,
  ShieldCheck,
  X,
} from 'lucide-react';
import { ContributionChart } from './components/ContributionChart';
import { ModelReportView } from './components/ModelReportView';
import {
  EMAIL_MUTATIONS,
  FEATURE_NAMES,
  MAX_EMAIL_LENGTH,
  MAX_URL_LENGTH,
  URL_MUTATIONS,
  defangUrl,
  predictEmailPreview,
  predictUrlPreview,
  type LoadedReports,
  type VerdictLabel,
} from './lib/phishguardCore';

type PageId = 'detector' | 'robustness' | 'report' | 'about';
type DetectorTab = 'url' | 'email';

const SAMPLE_PHISHING_URL =
  'http://paypal-secure-login.verify-account.xyz/update/confirm?session=89231&user=member';
const SAMPLE_BENIGN_URL = 'https://docs.python.org/3/library/urllib.parse.html';

const SAMPLE_PHISHING_EMAIL =
  'URGENT: Your bank account has been suspended due to unauthorized login attempts. ' +
  'Click http://secure-bank-auth.xyz/verify immediately to confirm your password within 24 hours ' +
  'or access will be permanently locked. Final notice.';

const SAMPLE_BENIGN_EMAIL =
  'Hi team,\n\nSharing the agenda notes ahead of tomorrow morning sprint planning meeting. ' +
  'Please review the updated slides and calendar invite before lunch. Thanks!';

const PAGE_LABELS: Record<PageId, string> = {
  detector: 'Detector',
  robustness: 'Robustness Lab',
  report: 'Model Report',
  about: 'About',
};

function verdictColorClass(verdict: VerdictLabel): string {
  if (verdict === 'PHISHING') return 'text-[#F87171]';
  if (verdict === 'SUSPICIOUS') return 'text-[#FBBF24]';
  return 'text-[#34D399]';
}

function verdictBarClass(verdict: VerdictLabel): string {
  if (verdict === 'PHISHING') return 'bg-[#F87171]';
  if (verdict === 'SUSPICIOUS') return 'bg-[#FBBF24]';
  return 'bg-[#34D399]';
}

export default function App() {
  const [page, setPage] = useState<PageId>('detector');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // Detector state
  const [detectorTab, setDetectorTab] = useState<DetectorTab>('url');
  const [urlInput, setUrlInput] = useState(SAMPLE_PHISHING_URL);
  const [analyzedUrl, setAnalyzedUrl] = useState(SAMPLE_PHISHING_URL);
  const [urlError, setUrlError] = useState<string | null>(null);
  const [urlThreshold, setUrlThreshold] = useState(0.5);

  const [emailInput, setEmailInput] = useState(SAMPLE_PHISHING_EMAIL);
  const [analyzedEmail, setAnalyzedEmail] = useState(SAMPLE_PHISHING_EMAIL);
  const [emailError, setEmailError] = useState<string | null>(null);
  const [emailThreshold, setEmailThreshold] = useState(0.5);

  // Robustness Lab state
  const [labMode, setLabMode] = useState<DetectorTab>('url');
  const [labUrl, setLabUrl] = useState(SAMPLE_PHISHING_URL);
  const [labUrlThreshold, setLabUrlThreshold] = useState(0.5);
  const [selectedUrlMuts, setSelectedUrlMuts] = useState<string[]>([
    'http_to_https',
    'remove_keywords',
    'swap_tld_to_com',
    'combined',
  ]);
  const [labEmail, setLabEmail] = useState(SAMPLE_PHISHING_EMAIL);
  const [labEmailThreshold, setLabEmailThreshold] = useState(0.5);
  const [selectedEmailMuts, setSelectedEmailMuts] = useState<string[]>([
    'remove_urgent_words',
    'synonym_swap',
    'add_benign_filler',
    'combined',
  ]);

  // Model Report uploaded JSON state
  const [reports, setReports] = useState<LoadedReports>({});
  const [uploadError, setUploadError] = useState<string | null>(null);

  const urlResult = useMemo(
    () => (analyzedUrl ? predictUrlPreview(analyzedUrl, urlThreshold) : null),
    [analyzedUrl, urlThreshold]
  );

  const emailResult = useMemo(
    () => (analyzedEmail ? predictEmailPreview(analyzedEmail, emailThreshold) : null),
    [analyzedEmail, emailThreshold]
  );

  const handleAnalyzeUrl = (candidate?: string) => {
    const raw = (candidate ?? urlInput).trim();
    if (!raw) {
      setUrlError('Enter a URL to inspect.');
      return;
    }
    if (/\s/.test(raw) || raw.length < 3) {
      setUrlError('Enter a single valid URL without spaces (minimum 3 characters).');
      return;
    }
    setUrlError(null);
    setAnalyzedUrl(raw);
  };

  const handleAnalyzeEmail = (candidate?: string) => {
    const raw = (candidate ?? emailInput).trim();
    if (!raw) {
      setEmailError('Paste email subject or body text to inspect.');
      return;
    }
    setEmailError(null);
    setAnalyzedEmail(raw);
  };

  // Robustness computations
  const urlLabResults = useMemo(() => {
    const trimmed = labUrl.trim();
    if (!trimmed || /\s/.test(trimmed) || trimmed.length < 3) return null;
    const base = predictUrlPreview(trimmed, labUrlThreshold);
    const rows = selectedUrlMuts
      .filter((key) => key in URL_MUTATIONS)
      .map((key) => {
        const mutated = URL_MUTATIONS[key].fn(trimmed);
        const res = predictUrlPreview(mutated, labUrlThreshold);
        return {
          key,
          label: URL_MUTATIONS[key].label,
          defangedMutated: res.defangedUrl,
          beforeProb: base.probability,
          afterProb: res.probability,
          deltaPp: (res.probability - base.probability) * 100,
          afterVerdict: res.verdict,
          flipped: res.verdict !== base.verdict,
        };
      });
    return { base, rows };
  }, [labUrl, labUrlThreshold, selectedUrlMuts]);

  const emailLabResults = useMemo(() => {
    const trimmed = labEmail.trim();
    if (!trimmed) return null;
    const base = predictEmailPreview(trimmed, labEmailThreshold);
    const rows = selectedEmailMuts
      .filter((key) => key in EMAIL_MUTATIONS)
      .map((key) => {
        const mutated = EMAIL_MUTATIONS[key].fn(trimmed);
        const res = predictEmailPreview(mutated, labEmailThreshold);
        return {
          key,
          label: EMAIL_MUTATIONS[key].label,
          mutatedText: mutated,
          beforeProb: base.probability,
          afterProb: res.probability,
          deltaPp: (res.probability - base.probability) * 100,
          afterVerdict: res.verdict,
          flipped: res.verdict !== base.verdict,
        };
      });
    return { base, rows };
  }, [labEmail, labEmailThreshold, selectedEmailMuts]);

  const handleUploadReports = async (files: FileList) => {
    setUploadError(null);
    const next: LoadedReports = { ...reports };
    const unrecognized: string[] = [];

    for (const file of Array.from(files)) {
      try {
        const text = await file.text();
        const parsed = JSON.parse(text) as Record<string, unknown>;
        const name = file.name.toLowerCase();

        if (name.includes('data_summary') || ('url_data' in parsed && 'email_data' in parsed)) {
          next.data_summary = parsed;
        } else if (
          name.includes('generalization') ||
          (typeof parsed.url === 'object' && parsed.url !== null && 'in_dist' in (parsed.url as object))
        ) {
          next.generalization = parsed;
        } else if (
          name.includes('evasion') ||
          (typeof parsed.url === 'object' && parsed.url !== null && 'mutations' in (parsed.url as object))
        ) {
          next.evasion = parsed;
        } else if (
          name.includes('threshold') ||
          (typeof parsed.url === 'object' &&
            parsed.url !== null &&
            'recommended_threshold' in (parsed.url as object))
        ) {
          next.thresholds = parsed;
        } else if (
          name.includes('explain') ||
          (typeof parsed.url === 'object' && parsed.url !== null && 'top_features' in (parsed.url as object))
        ) {
          next.explainability = parsed;
        } else {
          unrecognized.push(file.name);
        }
      } catch {
        unrecognized.push(file.name);
      }
    }

    setReports(next);
    if (unrecognized.length > 0) {
      setUploadError(
        `Could not parse or match report schema for: ${unrecognized.join(', ')}. Expected data_summary.json, generalization.json, evasion.json, thresholds.json, or explainability.json.`
      );
    }
  };

  const toggleMutation = (
    key: string,
    selected: string[],
    setter: (next: string[]) => void
  ) => {
    if (selected.includes(key)) {
      setter(selected.filter((k) => k !== key));
    } else {
      setter([...selected, key]);
    }
  };

  const navItems: Array<{ id: PageId; label: string; icon: typeof ShieldAlert }> = [
    { id: 'detector', label: 'Detector', icon: ShieldAlert },
    { id: 'robustness', label: 'Robustness Lab', icon: FlaskConical },
    { id: 'report', label: 'Model Report', icon: BarChart3 },
    { id: 'about', label: 'About', icon: Info },
  ];

  const selectPage = (id: PageId) => {
    setPage(id);
    setMobileNavOpen(false);
  };

  return (
    <div className="min-h-screen bg-[#0E1117] text-[#E6EDF3] flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 border-r border-[#263042] bg-[#0B0E14]">
        <div className="flex items-center gap-3 px-5 h-16 border-b border-[#263042]">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#22D3EE]/30 bg-[#22D3EE]/10">
            <ShieldCheck className="h-4.5 w-4.5 text-[#22D3EE]" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="text-sm font-semibold tracking-tight text-[#E6EDF3]">PhishGuard</div>
            <div className="text-xs text-[#94A3B8] truncate">Self-Questioning Detector</div>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1" aria-label="Primary navigation">
          {navItems.map(({ id, label, icon: Icon }) => {
            const active = page === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => selectPage(id)}
                className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22D3EE] ${
                  active
                    ? 'bg-[#161B26] text-[#22D3EE] border border-[#263042]'
                    : 'text-[#94A3B8] hover:bg-[#161B26]/60 hover:text-[#E6EDF3] border border-transparent'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-[#263042] text-xs leading-relaxed text-[#94A3B8]">
          Educational project. Not a replacement for production email security.
        </div>
      </aside>

      {/* Mobile Nav Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/60"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-64 max-w-[80vw] bg-[#0B0E14] border-r border-[#263042] flex flex-col">
            <div className="flex items-center justify-between px-4 h-14 border-b border-[#263042]">
              <div className="flex items-center gap-2.5">
                <ShieldCheck className="h-5 w-5 text-[#22D3EE]" aria-hidden="true" />
                <span className="text-sm font-semibold text-[#E6EDF3]">PhishGuard</span>
              </div>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="rounded-md p-1.5 text-[#94A3B8] hover:text-[#E6EDF3] cursor-pointer"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <nav className="flex-1 p-3 space-y-1" aria-label="Mobile navigation">
              {navItems.map(({ id, label, icon: Icon }) => {
                const active = page === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => selectPage(id)}
                    className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium cursor-pointer ${
                      active
                        ? 'bg-[#161B26] text-[#22D3EE] border border-[#263042]'
                        : 'text-[#94A3B8] hover:bg-[#161B26]/60 hover:text-[#E6EDF3] border border-transparent'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{label}</span>
                  </button>
                );
              })}
            </nav>

            <div className="p-4 border-t border-[#263042] text-xs leading-relaxed text-[#94A3B8]">
              Educational project. Not a replacement for production email security.
            </div>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        {/* Top Header */}
        <header className="sticky top-0 z-30 h-14 border-b border-[#263042] bg-[#0E1117]/95 backdrop-blur px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden rounded-md p-1.5 text-[#94A3B8] hover:bg-[#161B26] hover:text-[#E6EDF3] cursor-pointer"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-[#94A3B8]">PhishGuard</span>
              <span className="text-[#475569]">/</span>
              <span className="font-medium text-[#E6EDF3] truncate">{PAGE_LABELS[page]}</span>
            </div>
          </div>

          <div className="text-xs text-[#94A3B8] truncate hidden sm:block">
            {page === 'detector' || page === 'robustness'
              ? 'Browser Preview Scorer · Offline lexical analysis'
              : 'Offline text inspection · Zero external URL fetches'}
          </div>
        </header>

        {/* Page Container */}
        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-7 max-w-6xl w-full mx-auto">
          {/* ==================== PAGE 1: DETECTOR ==================== */}
          {page === 'detector' && (
            <div className="space-y-6">
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <h1 className="text-2xl font-semibold tracking-tight text-[#E6EDF3]">Phishing Detector</h1>
                  <p className="mt-1 text-sm text-[#94A3B8]">
                    Inspect URLs using 29 offline lexical features or email text via normalized token signals.
                    Suspicious links are always defanged and never fetched.
                  </p>
                </div>

                {/* Mode Tabs */}
                <div
                  role="tablist"
                  aria-label="Detector mode"
                  className="inline-flex rounded-lg border border-[#263042] bg-[#161B26] p-1"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={detectorTab === 'url'}
                    onClick={() => setDetectorTab('url')}
                    className={`inline-flex items-center gap-2 rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      detectorTab === 'url'
                        ? 'bg-[#22D3EE] text-[#0B1117]'
                        : 'text-[#94A3B8] hover:text-[#E6EDF3]'
                    }`}
                  >
                    <ShieldAlert className="h-4 w-4" aria-hidden="true" />
                    URL Detector
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={detectorTab === 'email'}
                    onClick={() => setDetectorTab('email')}
                    className={`inline-flex items-center gap-2 rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      detectorTab === 'email'
                        ? 'bg-[#22D3EE] text-[#0B1117]'
                        : 'text-[#94A3B8] hover:text-[#E6EDF3]'
                    }`}
                  >
                    <Mail className="h-4 w-4" aria-hidden="true" />
                    Email Detector
                  </button>
                </div>
              </div>

              <div className="rounded-lg border border-[#263042] bg-[#161B26]/60 px-4 py-2.5 text-xs text-[#94A3B8]">
                <strong className="font-medium text-[#E6EDF3]">Browser Preview Mode:</strong> Uses transparent linear
                weights over the exact 29 lexical features and email tokens from{' '}
                <code className="font-mono text-[#E6EDF3]">phishguard_core.py</code>. Run{' '}
                <code className="font-mono text-[#E6EDF3]">notebooks/phishguard_colab.ipynb</code> and{' '}
                <code className="font-mono text-[#E6EDF3]">streamlit run app/app.py</code> to score with your trained
                Random Forest and TF-IDF models.
              </div>

              {/* URL TAB */}
              {detectorTab === 'url' && (
                <div className="space-y-6">
                  <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <label htmlFor="url-input" className="text-sm font-medium text-[#E6EDF3]">
                        URL to inspect (text only — never visited)
                      </label>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => {
                            setUrlInput(SAMPLE_PHISHING_URL);
                            handleAnalyzeUrl(SAMPLE_PHISHING_URL);
                          }}
                          className="text-xs font-medium text-[#22D3EE] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
                        >
                          Load Suspicious Sample
                        </button>
                        <span className="text-[#475569]">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            setUrlInput(SAMPLE_BENIGN_URL);
                            handleAnalyzeUrl(SAMPLE_BENIGN_URL);
                          }}
                          className="text-xs font-medium text-[#94A3B8] hover:text-[#E6EDF3] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
                        >
                          Load Benign Sample
                        </button>
                      </div>
                    </div>

                    <div className="flex flex-col sm:flex-row gap-3">
                      <input
                        id="url-input"
                        type="text"
                        value={urlInput}
                        onChange={(e) => setUrlInput(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') handleAnalyzeUrl();
                        }}
                        placeholder="e.g. http://example-verify.xyz/login"
                        spellCheck={false}
                        className="flex-1 rounded-lg border border-[#263042] bg-[#0E1117] px-3.5 py-2.5 font-mono text-sm text-[#E6EDF3] placeholder:text-[#64748B] focus:border-[#22D3EE] focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => handleAnalyzeUrl()}
                        className="rounded-lg bg-[#22D3EE] px-5 py-2.5 text-sm font-medium text-[#0B1117] transition-colors hover:bg-[#06B6D4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22D3EE] whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        Analyze URL
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-4 pt-1">
                      <label htmlFor="url-threshold" className="text-xs text-[#94A3B8] whitespace-nowrap">
                        Decision Threshold:{' '}
                        <span className="font-mono tabular-nums font-semibold text-[#E6EDF3]">
                          {urlThreshold.toFixed(2)}
                        </span>
                      </label>
                      <input
                        id="url-threshold"
                        type="range"
                        min={0.1}
                        max={0.9}
                        step={0.05}
                        value={urlThreshold}
                        onChange={(e) => setUrlThreshold(Number(e.target.value))}
                        className="w-48 accent-[#22D3EE] cursor-pointer"
                      />
                      <span className="text-xs text-[#64748B]">
                        Lower threshold catches more phishing (higher recall) with more false alarms.
                      </span>
                    </div>

                    {urlError && (
                      <p role="alert" className="text-sm text-[#F87171]">
                        {urlError}
                      </p>
                    )}
                    {urlResult?.rawInputTruncated && (
                      <p className="text-xs text-[#FBBF24]">
                        Input exceeded {MAX_URL_LENGTH.toLocaleString()} characters and was truncated for safety.
                      </p>
                    )}
                  </div>

                  {urlResult && !urlError && (
                    <>
                      {/* KPI Summary Strip */}
                      <div className="grid gap-4 sm:grid-cols-3">
                        <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                          <div className="text-xs font-medium text-[#94A3B8]">Verdict</div>
                          <div className={`mt-2 text-2xl font-semibold tracking-tight ${verdictColorClass(urlResult.verdict)}`}>
                            {urlResult.verdict}
                          </div>
                          <div className="mt-1.5 text-xs text-[#94A3B8] font-mono tabular-nums">
                            Threshold ≥ {urlResult.threshold.toFixed(2)}
                          </div>
                        </div>

                        <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                          <div className="text-xs font-medium text-[#94A3B8]">Phishing Probability</div>
                          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#E6EDF3]">
                            {(urlResult.probability * 100).toFixed(1)}%
                          </div>
                          <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-[#0E1117]">
                            <div
                              className={`h-full rounded-full ${verdictBarClass(urlResult.verdict)}`}
                              style={{ width: `${Math.round(urlResult.probability * 100)}%` }}
                            />
                          </div>
                        </div>

                        <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                          <div className="text-xs font-medium text-[#94A3B8]">Registered Domain (Defanged)</div>
                          <div className="mt-2 font-mono text-base font-medium text-[#22D3EE] break-all">
                            {defangUrl(urlResult.registeredDomain)}
                          </div>
                          <div className="mt-1.5 text-xs text-[#94A3B8]">
                            HTTPS flag: {urlResult.features.is_https ? 'Yes (not proof of safety)' : 'No'}
                          </div>
                        </div>
                      </div>

                      {/* Defanged URL Box */}
                      <div className="rounded-xl border border-[#263042] bg-[#161B26] px-5 py-4">
                        <div className="text-xs font-medium text-[#94A3B8]">
                          Defanged URL (non-clickable plain text)
                        </div>
                        <div className="mt-1.5 rounded-lg border border-[#263042] bg-[#0E1117] px-3.5 py-2.5 font-mono text-xs text-[#E6EDF3] break-all select-all">
                          {urlResult.defangedUrl}
                        </div>
                      </div>

                      {/* Explainability Split */}
                      <div className="grid gap-6 lg:grid-cols-12">
                        <div className="lg:col-span-7">
                          <ContributionChart
                            items={urlResult.contributions}
                            title="Top Contributing Lexical Features"
                          />
                        </div>

                        <div className="lg:col-span-5 rounded-xl border border-[#263042] bg-[#161B26] p-5">
                          <h3 className="text-sm font-semibold text-[#E6EDF3]">Plain-English Reasons</h3>
                          <ul className="mt-4 space-y-3 text-sm leading-relaxed">
                            {urlResult.reasons.map((item) => (
                              <li key={item.key} className="flex items-start gap-2.5">
                                <span
                                  className={`mt-0.5 font-mono text-[11px] font-semibold shrink-0 ${
                                    item.direction === 'risk' ? 'text-[#F87171]' : 'text-[#34D399]'
                                  }`}
                                >
                                  {item.direction === 'risk' ? '[RISK]' : '[SAFE]'}
                                </span>
                                <span className="text-[#CBD5E1]">{item.reason}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>

                      {/* All 29 Features */}
                      <details className="group rounded-xl border border-[#263042] bg-[#161B26]">
                        <summary className="flex items-center justify-between px-5 py-3.5 text-sm font-medium text-[#E6EDF3] cursor-pointer list-none">
                          <span>Inspect all {FEATURE_NAMES.length} extracted lexical features</span>
                          <ChevronDown className="h-4 w-4 text-[#94A3B8] transition-transform group-open:rotate-180" />
                        </summary>
                        <div className="border-t border-[#263042] p-5 grid gap-x-6 gap-y-2 sm:grid-cols-2 lg:grid-cols-3">
                          {FEATURE_NAMES.map((fname) => (
                            <div
                              key={fname}
                              className="flex items-center justify-between border-b border-[#263042]/50 py-1.5 text-xs"
                            >
                              <span className="font-mono text-[#94A3B8]">{fname}</span>
                              <span className="font-mono tabular-nums text-[#E6EDF3]">
                                {urlResult.features[fname]}
                              </span>
                            </div>
                          ))}
                        </div>
                      </details>
                    </>
                  )}
                </div>
              )}

              {/* EMAIL TAB */}
              {detectorTab === 'email' && (
                <div className="space-y-6">
                  <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <label htmlFor="email-input" className="text-sm font-medium text-[#E6EDF3]">
                        Email subject &amp; body text
                      </label>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => {
                            setEmailInput(SAMPLE_PHISHING_EMAIL);
                            handleAnalyzeEmail(SAMPLE_PHISHING_EMAIL);
                          }}
                          className="text-xs font-medium text-[#22D3EE] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
                        >
                          Load Suspicious Sample
                        </button>
                        <span className="text-[#475569]">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            setEmailInput(SAMPLE_BENIGN_EMAIL);
                            handleAnalyzeEmail(SAMPLE_BENIGN_EMAIL);
                          }}
                          className="text-xs font-medium text-[#94A3B8] hover:text-[#E6EDF3] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
                        >
                          Load Benign Sample
                        </button>
                      </div>
                    </div>

                    <textarea
                      id="email-input"
                      rows={5}
                      value={emailInput}
                      onChange={(e) => setEmailInput(e.target.value)}
                      placeholder="Paste suspicious email text here..."
                      className="w-full rounded-lg border border-[#263042] bg-[#0E1117] px-3.5 py-2.5 text-sm leading-relaxed text-[#E6EDF3] placeholder:text-[#64748B] focus:border-[#22D3EE] focus:outline-none"
                    />

                    <div className="flex flex-wrap items-center justify-between gap-4">
                      <div className="flex flex-wrap items-center gap-4">
                        <label htmlFor="email-threshold" className="text-xs text-[#94A3B8] whitespace-nowrap">
                          Decision Threshold:{' '}
                          <span className="font-mono tabular-nums font-semibold text-[#E6EDF3]">
                            {emailThreshold.toFixed(2)}
                          </span>
                        </label>
                        <input
                          id="email-threshold"
                          type="range"
                          min={0.1}
                          max={0.9}
                          step={0.05}
                          value={emailThreshold}
                          onChange={(e) => setEmailThreshold(Number(e.target.value))}
                          className="w-48 accent-[#22D3EE] cursor-pointer"
                        />
                      </div>

                      <button
                        type="button"
                        onClick={() => handleAnalyzeEmail()}
                        className="rounded-lg bg-[#22D3EE] px-5 py-2.5 text-sm font-medium text-[#0B1117] transition-colors hover:bg-[#06B6D4] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22D3EE] whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        Analyze Email
                      </button>
                    </div>

                    {emailError && (
                      <p role="alert" className="text-sm text-[#F87171]">
                        {emailError}
                      </p>
                    )}
                    {emailResult?.rawInputTruncated && (
                      <p className="text-xs text-[#FBBF24]">
                        Email exceeded {MAX_EMAIL_LENGTH.toLocaleString()} characters and was truncated for safety.
                      </p>
                    )}
                  </div>

                  {emailResult && !emailError && (
                    <>
                      <div className="grid gap-4 sm:grid-cols-2">
                        <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                          <div className="text-xs font-medium text-[#94A3B8]">Verdict</div>
                          <div className={`mt-2 text-2xl font-semibold tracking-tight ${verdictColorClass(emailResult.verdict)}`}>
                            {emailResult.verdict}
                          </div>
                          <div className="mt-1.5 text-xs text-[#94A3B8] font-mono tabular-nums">
                            Threshold ≥ {emailResult.threshold.toFixed(2)}
                          </div>
                        </div>

                        <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                          <div className="text-xs font-medium text-[#94A3B8]">Phishing Probability</div>
                          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#E6EDF3]">
                            {(emailResult.probability * 100).toFixed(1)}%
                          </div>
                          <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-[#0E1117]">
                            <div
                              className={`h-full rounded-full ${verdictBarClass(emailResult.verdict)}`}
                              style={{ width: `${Math.round(emailResult.probability * 100)}%` }}
                            />
                          </div>
                        </div>
                      </div>

                      <div className="grid gap-6 lg:grid-cols-12">
                        <div className="lg:col-span-7">
                          <ContributionChart
                            items={emailResult.contributions}
                            title="Top Contributing Email Terms"
                          />
                        </div>

                        <div className="lg:col-span-5 rounded-xl border border-[#263042] bg-[#161B26] p-5">
                          <h3 className="text-sm font-semibold text-[#E6EDF3]">Plain-English Reasons</h3>
                          <ul className="mt-4 space-y-3 text-sm leading-relaxed">
                            {emailResult.reasons.map((item) => (
                              <li key={item.key} className="flex items-start gap-2.5">
                                <span
                                  className={`mt-0.5 font-mono text-[11px] font-semibold shrink-0 ${
                                    item.direction === 'risk' ? 'text-[#F87171]' : 'text-[#34D399]'
                                  }`}
                                >
                                  {item.direction === 'risk' ? '[RISK]' : '[SAFE]'}
                                </span>
                                <span className="text-[#CBD5E1]">{item.reason}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      </div>

                      <details className="group rounded-xl border border-[#263042] bg-[#161B26]">
                        <summary className="flex items-center justify-between px-5 py-3.5 text-sm font-medium text-[#E6EDF3] cursor-pointer list-none">
                          <span>Inspect cleaned text sent to tokenizer (&lt;URL&gt; and &lt;NUM&gt; normalized)</span>
                          <ChevronDown className="h-4 w-4 text-[#94A3B8] transition-transform group-open:rotate-180" />
                        </summary>
                        <div className="border-t border-[#263042] p-5">
                          <pre className="whitespace-pre-wrap break-words rounded-lg border border-[#263042] bg-[#0E1117] p-3.5 font-mono text-xs text-[#CBD5E1]">
                            {emailResult.cleanedPreview || '(empty after cleaning)'}
                          </pre>
                        </div>
                      </details>
                    </>
                  )}
                </div>
              )}
            </div>
          )}

          {/* ==================== PAGE 2: ROBUSTNESS LAB ==================== */}
          {page === 'robustness' && (
            <div className="space-y-6">
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <h1 className="text-2xl font-semibold tracking-tight text-[#E6EDF3]">Robustness Lab</h1>
                  <p className="mt-1 text-sm text-[#94A3B8]">
                    Stress-test PhishGuard with realistic attacker edits (evasion mutations) and observe how much the
                    probability drops or whether the verdict flips.
                  </p>
                </div>

                <div
                  role="tablist"
                  aria-label="Robustness lab mode"
                  className="inline-flex rounded-lg border border-[#263042] bg-[#161B26] p-1"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={labMode === 'url'}
                    onClick={() => setLabMode('url')}
                    className={`rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      labMode === 'url' ? 'bg-[#22D3EE] text-[#0B1117]' : 'text-[#94A3B8] hover:text-[#E6EDF3]'
                    }`}
                  >
                    URL Evasion
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={labMode === 'email'}
                    onClick={() => setLabMode('email')}
                    className={`rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      labMode === 'email' ? 'bg-[#22D3EE] text-[#0B1117]' : 'text-[#94A3B8] hover:text-[#E6EDF3]'
                    }`}
                  >
                    Email Evasion
                  </button>
                </div>
              </div>

              {labMode === 'url' ? (
                <div className="space-y-6">
                  <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 space-y-4">
                    <div>
                      <label htmlFor="lab-url-input" className="text-sm font-medium text-[#E6EDF3]">
                        Base URL to mutate
                      </label>
                      <input
                        id="lab-url-input"
                        type="text"
                        value={labUrl}
                        onChange={(e) => setLabUrl(e.target.value)}
                        spellCheck={false}
                        className="mt-2 w-full rounded-lg border border-[#263042] bg-[#0E1117] px-3.5 py-2.5 font-mono text-sm text-[#E6EDF3] focus:border-[#22D3EE] focus:outline-none"
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-4">
                      <label htmlFor="lab-url-thresh" className="text-xs text-[#94A3B8]">
                        Threshold:{' '}
                        <span className="font-mono tabular-nums font-semibold text-[#E6EDF3]">
                          {labUrlThreshold.toFixed(2)}
                        </span>
                      </label>
                      <input
                        id="lab-url-thresh"
                        type="range"
                        min={0.1}
                        max={0.9}
                        step={0.05}
                        value={labUrlThreshold}
                        onChange={(e) => setLabUrlThreshold(Number(e.target.value))}
                        className="w-44 accent-[#22D3EE] cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex items-center justify-between gap-2 mb-2.5">
                        <span className="text-xs font-medium uppercase tracking-wider text-[#94A3B8]">
                          URL Evasion Mutations ({selectedUrlMuts.length} / {Object.keys(URL_MUTATIONS).length})
                        </span>
                        <div className="flex items-center gap-2 text-xs">
                          <button
                            type="button"
                            onClick={() => setSelectedUrlMuts(Object.keys(URL_MUTATIONS))}
                            className="text-[#22D3EE] hover:underline cursor-pointer"
                          >
                            Select all
                          </button>
                          <span className="text-[#475569]">·</span>
                          <button
                            type="button"
                            onClick={() =>
                              setSelectedUrlMuts([
                                'http_to_https',
                                'remove_keywords',
                                'swap_tld_to_com',
                                'combined',
                              ])
                            }
                            className="text-[#94A3B8] hover:text-[#E6EDF3] hover:underline cursor-pointer"
                          >
                            Reset defaults
                          </button>
                        </div>
                      </div>

                      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                        {Object.entries(URL_MUTATIONS).map(([key, meta]) => {
                          const checked = selectedUrlMuts.includes(key);
                          return (
                            <label
                              key={key}
                              className={`flex items-start gap-2.5 rounded-lg border px-3 py-2 text-xs cursor-pointer transition-colors ${
                                checked
                                  ? 'border-[#22D3EE]/60 bg-[#22D3EE]/10 text-[#E6EDF3]'
                                  : 'border-[#263042] bg-[#0E1117] text-[#94A3B8] hover:border-[#38465E]'
                              }`}
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => toggleMutation(key, selectedUrlMuts, setSelectedUrlMuts)}
                                className="mt-0.5 accent-[#22D3EE]"
                              />
                              <span className="leading-snug">{meta.label}</span>
                            </label>
                          );
                        })}
                      </div>
                    </div>
                  </div>

                  {!urlLabResults ? (
                    <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 text-sm text-[#F87171]">
                      Enter a valid URL without spaces to run evasion mutations.
                    </div>
                  ) : (
                    <>
                      <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 flex flex-wrap items-center justify-between gap-4">
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-medium text-[#94A3B8]">Baseline URL (Defanged)</div>
                          <div className="mt-1 font-mono text-xs text-[#E6EDF3] break-all">
                            {urlLabResults.base.defangedUrl}
                          </div>
                        </div>
                        <div className="flex items-center gap-6 shrink-0">
                          <div>
                            <div className="text-xs text-[#94A3B8]">Before Prob</div>
                            <div className="font-mono text-lg font-semibold tabular-nums text-[#E6EDF3]">
                              {(urlLabResults.base.probability * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div>
                            <div className="text-xs text-[#94A3B8]">Before Verdict</div>
                            <div className={`text-sm font-semibold ${verdictColorClass(urlLabResults.base.verdict)}`}>
                              {urlLabResults.base.verdict}
                            </div>
                          </div>
                        </div>
                      </div>

                      <div className="rounded-xl border border-[#263042] bg-[#161B26] overflow-hidden">
                        <div className="overflow-x-auto">
                          <table className="w-full border-collapse text-left text-sm">
                            <thead>
                              <tr className="border-b border-[#263042] bg-[#0E1117]/60 text-xs font-medium text-[#94A3B8]">
                                <th className="py-3 px-4">Mutation</th>
                                <th className="py-3 px-4">Mutated URL (Defanged)</th>
                                <th className="py-3 px-4 text-right">Before</th>
                                <th className="py-3 px-4 text-right">After</th>
                                <th className="py-3 px-4 text-right">Delta</th>
                                <th className="py-3 px-4">After Verdict</th>
                                <th className="py-3 px-4 text-right">Flipped?</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[#263042]/70">
                              {urlLabResults.rows.length === 0 ? (
                                <tr>
                                  <td colSpan={7} className="py-6 px-4 text-center text-sm text-[#94A3B8]">
                                    Select at least one mutation above to inspect results.
                                  </td>
                                </tr>
                              ) : (
                                urlLabResults.rows.map((row) => (
                                  <tr key={row.key} className="hover:bg-[#1E2534]/50">
                                    <td className="py-3 px-4 font-medium text-[#E6EDF3] whitespace-nowrap">
                                      <div>{row.label}</div>
                                      <div className="font-mono text-[11px] font-normal text-[#64748B]">
                                        {row.key}
                                      </div>
                                    </td>
                                    <td className="py-3 px-4 font-mono text-xs text-[#CBD5E1] max-w-xs break-all">
                                      {row.defangedMutated}
                                    </td>
                                    <td className="py-3 px-4 text-right font-mono text-xs tabular-nums text-[#94A3B8]">
                                      {(row.beforeProb * 100).toFixed(1)}%
                                    </td>
                                    <td className="py-3 px-4 text-right font-mono text-xs tabular-nums text-[#E6EDF3]">
                                      {(row.afterProb * 100).toFixed(1)}%
                                    </td>
                                    <td
                                      className={`py-3 px-4 text-right font-mono text-xs tabular-nums ${
                                        row.deltaPp < -0.1
                                          ? 'text-[#FBBF24]'
                                          : row.deltaPp > 0.1
                                            ? 'text-[#F87171]'
                                            : 'text-[#94A3B8]'
                                      }`}
                                    >
                                      {row.deltaPp >= 0 ? '+' : ''}
                                      {row.deltaPp.toFixed(1)} pp
                                    </td>
                                    <td className={`py-3 px-4 text-xs font-semibold whitespace-nowrap ${verdictColorClass(row.afterVerdict)}`}>
                                      {row.afterVerdict}
                                    </td>
                                    <td className="py-3 px-4 text-right font-mono text-xs font-semibold">
                                      <span className={row.flipped ? 'text-[#FBBF24]' : 'text-[#64748B]'}>
                                        {row.flipped ? 'YES' : 'No'}
                                      </span>
                                    </td>
                                  </tr>
                                ))
                              )}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </>
                  )}
                </div>
              ) : (
                <div className="space-y-6">
                  <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 space-y-4">
                    <div>
                      <label htmlFor="lab-email-input" className="text-sm font-medium text-[#E6EDF3]">
                        Base email text to mutate
                      </label>
                      <textarea
                        id="lab-email-input"
                        rows={4}
                        value={labEmail}
                        onChange={(e) => setLabEmail(e.target.value)}
                        className="mt-2 w-full rounded-lg border border-[#263042] bg-[#0E1117] px-3.5 py-2.5 text-sm leading-relaxed text-[#E6EDF3] focus:border-[#22D3EE] focus:outline-none"
                      />
                    </div>

                    <div className="flex flex-wrap items-center gap-4">
                      <label htmlFor="lab-email-thresh" className="text-xs text-[#94A3B8]">
                        Threshold:{' '}
                        <span className="font-mono tabular-nums font-semibold text-[#E6EDF3]">
                          {labEmailThreshold.toFixed(2)}
                        </span>
                      </label>
                      <input
                        id="lab-email-thresh"
                        type="range"
                        min={0.1}
                        max={0.9}
                        step={0.05}
                        value={labEmailThreshold}
                        onChange={(e) => setLabEmailThreshold(Number(e.target.value))}
                        className="w-44 accent-[#22D3EE] cursor-pointer"
                      />
                    </div>

                    <div>
                      <div className="flex items-center justify-between gap-2 mb-2.5">
                        <span className="text-xs font-medium uppercase tracking-wider text-[#94A3B8]">
                          Email Evasion Mutations ({selectedEmailMuts.length} / {Object.keys(EMAIL_MUTATIONS).length})
                        </span>
                        <button
                          type="button"
                          onClick={() => setSelectedEmailMuts(Object.keys(EMAIL_MUTATIONS))}
                          className="text-xs text-[#22D3EE] hover:underline cursor-pointer"
                        >
                          Select all
                        </button>
                      </div>

                      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                        {Object.entries(EMAIL_MUTATIONS).map(([key, meta]) => {
                          const checked = selectedEmailMuts.includes(key);
                          return (
                            <label
                              key={key}
                              className={`flex items-start gap-2.5 rounded-lg border px-3 py-2 text-xs cursor-pointer transition-colors ${
                                checked
                                  ? 'border-[#22D3EE]/60 bg-[#22D3EE]/10 text-[#E6EDF3]'
                                  : 'border-[#263042] bg-[#0E1117] text-[#94A3B8] hover:border-[#38465E]'
                              }`}
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                onChange={() => toggleMutation(key, selectedEmailMuts, setSelectedEmailMuts)}
                                className="mt-0.5 accent-[#22D3EE]"
                              />
                              <span className="leading-snug">{meta.label}</span>
                            </label>
                          );
                        })}
                      </div>
                    </div>
                  </div>

                  {!emailLabResults ? (
                    <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 text-sm text-[#F87171]">
                      Enter email text above to run evasion mutations.
                    </div>
                  ) : (
                    <>
                      <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5 flex flex-wrap items-center justify-between gap-4">
                        <div>
                          <div className="text-xs font-medium text-[#94A3B8]">Baseline Email Score</div>
                          <div className="mt-1 text-xs text-[#CBD5E1] max-w-xl truncate">{labEmail}</div>
                        </div>
                        <div className="flex items-center gap-6 shrink-0">
                          <div>
                            <div className="text-xs text-[#94A3B8]">Before Prob</div>
                            <div className="font-mono text-lg font-semibold tabular-nums text-[#E6EDF3]">
                              {(emailLabResults.base.probability * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div>
                            <div className="text-xs text-[#94A3B8]">Before Verdict</div>
                            <div className={`text-sm font-semibold ${verdictColorClass(emailLabResults.base.verdict)}`}>
                              {emailLabResults.base.verdict}
                            </div>
                          </div>
                        </div>
                      </div>

                      <div className="rounded-xl border border-[#263042] bg-[#161B26] overflow-hidden">
                        <div className="overflow-x-auto">
                          <table className="w-full border-collapse text-left text-sm">
                            <thead>
                              <tr className="border-b border-[#263042] bg-[#0E1117]/60 text-xs font-medium text-[#94A3B8]">
                                <th className="py-3 px-4">Mutation</th>
                                <th className="py-3 px-4 text-right">Before</th>
                                <th className="py-3 px-4 text-right">After</th>
                                <th className="py-3 px-4 text-right">Delta</th>
                                <th className="py-3 px-4">After Verdict</th>
                                <th className="py-3 px-4 text-right">Flipped?</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-[#263042]/70">
                              {emailLabResults.rows.length === 0 ? (
                                <tr>
                                  <td colSpan={6} className="py-6 px-4 text-center text-sm text-[#94A3B8]">
                                    Select at least one mutation above to inspect results.
                                  </td>
                                </tr>
                              ) : (
                                emailLabResults.rows.map((row) => (
                                  <tr key={row.key} className="hover:bg-[#1E2534]/50">
                                    <td className="py-3 px-4 font-medium text-[#E6EDF3]">
                                      <div>{row.label}</div>
                                      <div className="font-mono text-[11px] font-normal text-[#64748B]">
                                        {row.key}
                                      </div>
                                    </td>
                                    <td className="py-3 px-4 text-right font-mono text-xs tabular-nums text-[#94A3B8]">
                                      {(row.beforeProb * 100).toFixed(1)}%
                                    </td>
                                    <td className="py-3 px-4 text-right font-mono text-xs tabular-nums text-[#E6EDF3]">
                                      {(row.afterProb * 100).toFixed(1)}%
                                    </td>
                                    <td
                                      className={`py-3 px-4 text-right font-mono text-xs tabular-nums ${
                                        row.deltaPp < -0.1
                                          ? 'text-[#FBBF24]'
                                          : row.deltaPp > 0.1
                                            ? 'text-[#F87171]'
                                            : 'text-[#94A3B8]'
                                      }`}
                                    >
                                      {row.deltaPp >= 0 ? '+' : ''}
                                      {row.deltaPp.toFixed(1)} pp
                                    </td>
                                    <td className={`py-3 px-4 text-xs font-semibold ${verdictColorClass(row.afterVerdict)}`}>
                                      {row.afterVerdict}
                                    </td>
                                    <td className="py-3 px-4 text-right font-mono text-xs font-semibold">
                                      <span className={row.flipped ? 'text-[#FBBF24]' : 'text-[#64748B]'}>
                                        {row.flipped ? 'YES' : 'No'}
                                      </span>
                                    </td>
                                  </tr>
                                ))
                              )}
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {emailLabResults.rows.length > 0 && (
                        <details className="group rounded-xl border border-[#263042] bg-[#161B26]">
                          <summary className="flex items-center justify-between px-5 py-3.5 text-sm font-medium text-[#E6EDF3] cursor-pointer list-none">
                            <span>Inspect mutated email texts</span>
                            <ChevronDown className="h-4 w-4 text-[#94A3B8] transition-transform group-open:rotate-180" />
                          </summary>
                          <div className="border-t border-[#263042] p-5 space-y-4">
                            {emailLabResults.rows.map((row) => (
                              <div key={row.key}>
                                <div className="font-mono text-xs text-[#22D3EE] mb-1.5">{row.key}</div>
                                <pre className="whitespace-pre-wrap break-words rounded-lg border border-[#263042] bg-[#0E1117] p-3 font-mono text-xs text-[#CBD5E1]">
                                  {row.mutatedText}
                                </pre>
                              </div>
                            ))}
                          </div>
                        </details>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          )}

          {/* ==================== PAGE 3: MODEL REPORT ==================== */}
          {page === 'report' && (
            <ModelReportView
              reports={reports}
              uploadError={uploadError}
              onUploadFiles={handleUploadReports}
              onClear={() => {
                setReports({});
                setUploadError(null);
              }}
            />
          )}

          {/* ==================== PAGE 4: ABOUT ==================== */}
          {page === 'about' && (
            <div className="space-y-6">
              <div>
                <h1 className="text-2xl font-semibold tracking-tight text-[#E6EDF3]">About PhishGuard</h1>
                <p className="mt-1 text-sm text-[#94A3B8]">
                  A dual-channel phishing detector built around self-questioning evaluation rather than chasing
                  inflated benchmark accuracy.
                </p>
              </div>

              <div className="grid gap-4 md:grid-cols-3">
                <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                  <div className="font-mono text-xs text-[#22D3EE]">Layer 1</div>
                  <h2 className="mt-1.5 text-base font-semibold text-[#E6EDF3]">Explainability</h2>
                  <p className="mt-2 text-sm leading-relaxed text-[#94A3B8]">
                    Every prediction exposes its top contributing URL features or email tokens in plain English. The
                    Colab notebook computes SHAP explanations with safe fallbacks to permutation importance or linear
                    coefficients.
                  </p>
                </div>

                <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                  <div className="font-mono text-xs text-[#22D3EE]">Layer 2</div>
                  <h2 className="mt-1.5 text-base font-semibold text-[#E6EDF3]">Generalization (OOD)</h2>
                  <p className="mt-2 text-sm leading-relaxed text-[#94A3B8]">
                    URLs are split by registered domain (GroupShuffleSplit) so the same domain never leaks across
                    train/test, then evaluated on independent feeds (OpenPhish &amp; Tranco) with automatic leakage
                    warnings.
                  </p>
                </div>

                <div className="rounded-xl border border-[#263042] bg-[#161B26] p-5">
                  <div className="font-mono text-xs text-[#22D3EE]">Layer 3</div>
                  <h2 className="mt-1.5 text-base font-semibold text-[#E6EDF3]">Adversarial Robustness</h2>
                  <p className="mt-2 text-sm leading-relaxed text-[#94A3B8]">
                    Measures how easily 8 URL mutations and 5 email mutations evade detection, then retrains with
                    mutated examples (adversarial training) and logs both robustness gain and clean-accuracy cost.
                  </p>
                </div>
              </div>

              <div className="grid gap-6 md:grid-cols-2">
                <section className="rounded-xl border border-[#263042] bg-[#161B26] p-5 space-y-3">
                  <h2 className="text-base font-semibold text-[#E6EDF3]">Honest Limitations</h2>
                  <ul className="space-y-2 text-sm text-[#94A3B8] list-disc pl-5">
                    <li>
                      <strong className="text-[#E6EDF3]">Lexical-only URL inspection:</strong> Never fetches pages,
                      screenshots, TLS certificates, or WHOIS age. Compromised legitimate sites and opaque URL
                      shorteners can look lexically benign.
                    </li>
                    <li>
                      <strong className="text-[#E6EDF3]">No email header/auth checks:</strong> Inspects body text
                      only, without SPF, DKIM, or DMARC verification.
                    </li>
                    <li>
                      <strong className="text-[#E6EDF3]">Static snapshot:</strong> Phishing campaigns shift quickly;
                      offline models require periodic retraining and threshold recalibration.
                    </li>
                  </ul>
                </section>

                <section className="rounded-xl border border-[#263042] bg-[#161B26] p-5 space-y-3">
                  <h2 className="text-base font-semibold text-[#E6EDF3]">Safety Policy &amp; Repository Map</h2>
                  <p className="text-sm leading-relaxed text-[#94A3B8]">
                    All suspicious URLs are displayed defanged (<code className="font-mono text-xs text-[#E6EDF3]">hxxp://</code>,{' '}
                    <code className="font-mono text-xs text-[#E6EDF3]">[.]</code>,{' '}
                    <code className="font-mono text-xs text-[#E6EDF3]">[@]</code>) and are never rendered as clickable
                    links.
                  </p>
                  <div className="space-y-1.5 pt-1 font-mono text-xs text-[#CBD5E1]">
                    <div>phishguard_core.py · Shared Python features, mutations &amp; scoring</div>
                    <div>notebooks/phishguard_colab.ipynb · End-to-end Colab training</div>
                    <div>app/app.py · Streamlit Community Cloud deployment UI</div>
                    <div>generate_docs.py · Fills docs/ templates from reports/*.json</div>
                    <div>RUN_ME_FIRST.md · Step-by-step student execution guide</div>
                  </div>
                </section>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
