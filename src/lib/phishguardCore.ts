/**
 * Client-side TypeScript mirror of phishguard_core.py for the browser Preview UI.
 * Extracts all 29 lexical URL features offline (zero network fetches), cleans email text,
 * defangs URLs, runs all 8 URL mutations and 5 email mutations, and computes a transparent
 * preview triage score.
 *
 * NOTE: Trained RandomForest / TF-IDF models run in Python via notebooks/phishguard_colab.ipynb
 * and app/app.py. This browser preview uses deterministic weights over the exact same features
 * so users can interactively test the UI right in the browser.
 */

export const MAX_URL_LENGTH = 4096;
export const MAX_EMAIL_LENGTH = 20000;

export const SUSPICIOUS_TLDS = new Set([
  'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'work', 'click', 'link',
  'zip', 'mov', 'country', 'stream', 'download', 'racing', 'win', 'bid',
  'loan', 'men', 'date', 'review', 'party', 'trade', 'accountant',
  'science', 'buzz', 'icu', 'cam', 'rest', 'cfd', 'sbs', 'ru', 'cn',
  'su', 'cc', 'pw', 'ws', 'info', 'biz',
]);

export const SUSPICIOUS_KEYWORDS = [
  'login', 'verify', 'secure', 'account', 'update',
  'bank', 'confirm', 'signin', 'password', 'wallet',
] as const;

export const TARGET_BRANDS = [
  'paypal', 'apple', 'microsoft', 'google', 'amazon', 'netflix',
  'facebook', 'instagram', 'chase', 'wellsfargo', 'bankofamerica',
  'citibank', 'dhl', 'fedex', 'usps', 'dropbox', 'linkedin', 'adobe',
  'icloud', 'outlook', 'office365', 'coinbase', 'binance', 'steam',
  'whatsapp', 'ebay', 'americanexpress', 'hsbc', 'barclays', 'santander',
] as const;

export const URL_SHORTENERS = new Set([
  'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd',
  'buff.ly', 'adf.ly', 'bit.do', 'mcaf.ee', 'rebrand.ly', 'cutt.ly',
  'shorturl.at', 'rb.gy', 'tiny.cc', 'lnkd.in', 'db.tt', 'qr.ae',
  'v.gd', 'soo.gd', 's.id', 'x.co',
]);

export const FEATURE_NAMES = [
  'url_length',
  'hostname_length',
  'path_length',
  'query_length',
  'count_dot',
  'count_hyphen',
  'count_underscore',
  'count_slash',
  'count_digit',
  'count_at',
  'count_question',
  'count_equal',
  'count_ampersand',
  'count_percent',
  'count_hash',
  'digit_to_letter_ratio',
  'is_ip_host',
  'has_at_symbol',
  'num_subdomains',
  'is_suspicious_tld',
  'is_https',
  'suspicious_keyword_count',
  'brand_in_subdomain_or_path',
  'is_shortener',
  'hostname_entropy',
  'path_entropy',
  'has_punycode',
  'has_double_slash_in_path',
  'has_port',
] as const;

export type FeatureName = (typeof FEATURE_NAMES)[number];
export type VerdictLabel = 'PHISHING' | 'SUSPICIOUS' | 'LIKELY SAFE';

export interface ContributionItem {
  label: string;
  impact: number;
}

export interface ReasonItem {
  key: string;
  direction: 'risk' | 'safe';
  reason: string;
}

export interface UrlPredictionResult {
  rawInputTruncated: boolean;
  defangedUrl: string;
  registeredDomain: string;
  probability: number;
  threshold: number;
  verdict: VerdictLabel;
  features: Record<FeatureName, number>;
  contributions: ContributionItem[];
  reasons: ReasonItem[];
}

export interface EmailPredictionResult {
  rawInputTruncated: boolean;
  cleanedPreview: string;
  emptyAfterCleaning: boolean;
  probability: number;
  threshold: number;
  verdict: VerdictLabel;
  contributions: ContributionItem[];
  reasons: ReasonItem[];
}

const TWO_PART_SUFFIXES = new Set([
  'co.uk', 'org.uk', 'gov.uk', 'ac.uk', 'com.au', 'net.au',
  'co.nz', 'co.jp', 'com.br', 'com.cn', 'co.in', 'com.mx',
]);

export function shannonEntropy(text: string): number {
  if (!text) return 0;
  const counts = new Map<string, number>();
  for (const ch of text) {
    counts.set(ch, (counts.get(ch) ?? 0) + 1);
  }
  let entropy = 0;
  for (const count of counts.values()) {
    const p = count / text.length;
    entropy -= p * Math.log2(p);
  }
  return Number.isFinite(entropy) ? entropy : 0;
}

function isIpAddress(hostname: string): boolean {
  if (!hostname) return false;
  const clean = hostname.replace(/^\[|\]$/g, '');
  const ipv4 = /^(25[0-5]|2[0-4]\d|1?\d?\d)(\.(25[0-5]|2[0-4]\d|1?\d?\d)){3}$/;
  return ipv4.test(clean) || (clean.includes(':') && /^[0-9a-fA-F:.]+$/.test(clean));
}

function parseDomainParts(hostname: string): { subdomain: string; domain: string; suffix: string } {
  const host = hostname.toLowerCase().replace(/^\.+|\.+$/g, '');
  if (!host || isIpAddress(host)) {
    return { subdomain: '', domain: host, suffix: '' };
  }
  const labels = host.split('.').filter(Boolean);
  if (labels.length >= 3) {
    const lastTwo = `${labels[labels.length - 2]}.${labels[labels.length - 1]}`;
    if (TWO_PART_SUFFIXES.has(lastTwo)) {
      return {
        subdomain: labels.slice(0, -3).join('.'),
        domain: labels[labels.length - 3],
        suffix: lastTwo,
      };
    }
  }
  if (labels.length >= 2) {
    return {
      subdomain: labels.slice(0, -2).join('.'),
      domain: labels[labels.length - 2],
      suffix: labels[labels.length - 1],
    };
  }
  return { subdomain: '', domain: host, suffix: '' };
}

interface ParsedUrl {
  raw: string;
  truncated: boolean;
  scheme: string;
  explicitHttps: boolean;
  netloc: string;
  hostname: string;
  path: string;
  query: string;
  fragment: string;
  hasPort: boolean;
}

function safeParseUrl(rawInput: string): ParsedUrl {
  let text = (rawInput ?? '').trim();
  const truncated = text.length > MAX_URL_LENGTH;
  if (truncated) text = text.slice(0, MAX_URL_LENGTH);

  const lower = text.toLowerCase();
  const explicitHttps = lower.startsWith('https://');
  const hasScheme = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(text);
  const parseTarget = hasScheme || !text ? text : `http://${text}`;

  let scheme = explicitHttps ? 'https' : lower.startsWith('http://') ? 'http' : '';
  let netloc = '';
  let path = '';
  let query = '';
  let fragment = '';

  if (parseTarget) {
    try {
      const u = new URL(parseTarget);
      scheme = u.protocol.replace(/:$/, '').toLowerCase();
      netloc = u.username
        ? `${u.username}${u.password ? `:${u.password}` : ''}@${u.host}`
        : u.host;
      path = u.pathname || '';
      query = u.search.replace(/^\?/, '');
      fragment = u.hash.replace(/^#/, '');
    } catch {
      const stripped = text.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//, '');
      const slashIdx = stripped.indexOf('/');
      if (slashIdx === -1) {
        netloc = stripped;
      } else {
        netloc = stripped.slice(0, slashIdx);
        path = stripped.slice(slashIdx);
      }
    }
  }

  const hostPort = netloc.includes('@') ? netloc.slice(netloc.lastIndexOf('@') + 1) : netloc;
  let hostname = hostPort;
  let hasPort = false;
  if (hostPort.startsWith('[')) {
    const endIdx = hostPort.indexOf(']');
    if (endIdx !== -1) {
      hostname = hostPort.slice(1, endIdx);
      if (hostPort.slice(endIdx + 1).startsWith(':')) hasPort = true;
    }
  } else if (hostPort.includes(':')) {
    const idx = hostPort.lastIndexOf(':');
    hostname = hostPort.slice(0, idx);
    if (hostPort.slice(idx + 1).length > 0) hasPort = true;
  }

  hostname = hostname.toLowerCase().replace(/^\.+|\.+$/g, '');

  return { raw: text, truncated, scheme, explicitHttps, netloc, hostname, path, query, fragment, hasPort };
}

export function getRegisteredDomain(url: string): string {
  const parsed = safeParseUrl(url);
  if (!parsed.hostname) return 'unknown';
  if (isIpAddress(parsed.hostname)) return parsed.hostname;
  const { domain, suffix } = parseDomainParts(parsed.hostname);
  return domain && suffix ? `${domain}.${suffix}` : parsed.hostname;
}

export function defangUrl(url: string): string {
  const text = (url ?? '').trim();
  if (!text) return '';
  return text
    .replace(/^https:\/\//i, 'hxxps://')
    .replace(/^http:\/\//i, 'hxxp://')
    .replace(/^ftp:\/\//i, 'fxp://')
    .replace(/\./g, '[.]')
    .replace(/@/g, '[@]');
}

export function getVerdict(prob: number, threshold = 0.5): VerdictLabel {
  const p = Math.min(Math.max(prob, 0), 1);
  const t = Math.min(Math.max(threshold, 0.05), 0.99);
  const suspiciousFloor = Math.max(0.05, t * 0.6);
  if (p >= t) return 'PHISHING';
  if (p >= suspiciousFloor) return 'SUSPICIOUS';
  return 'LIKELY SAFE';
}

export function extractUrlFeatures(url: string): Record<FeatureName, number> {
  const parsed = safeParseUrl(url);
  const raw = parsed.raw;
  const lower = raw.toLowerCase();
  const { subdomain, domain, suffix } = parseDomainParts(parsed.hostname);
  const registeredDomain = domain && suffix ? `${domain}.${suffix}` : parsed.hostname;

  const countChar = (ch: string) => raw.split(ch).length - 1;
  const digits = (raw.match(/\d/g) ?? []).length;
  const letters = (raw.match(/[a-zA-Z]/g) ?? []).length;
  const digitToLetterRatio = letters > 0 ? digits / letters : digits;

  const subLabels = subdomain ? subdomain.split('.').filter(Boolean) : [];
  const finalTld = suffix.includes('.') ? suffix.split('.').pop() ?? '' : suffix;
  const isSuspiciousTld = SUSPICIOUS_TLDS.has(suffix) || SUSPICIOUS_TLDS.has(finalTld) ? 1 : 0;

  let keywordCount = 0;
  for (const kw of SUSPICIOUS_KEYWORDS) {
    if (lower.includes(kw)) keywordCount += 1;
  }

  const subAndPath = `${subdomain} ${parsed.path}`.toLowerCase();
  const brandMismatch = TARGET_BRANDS.some((b) => subAndPath.includes(b) && !domain.includes(b)) ? 1 : 0;

  return {
    url_length: raw.length,
    hostname_length: parsed.hostname.length,
    path_length: parsed.path.length,
    query_length: parsed.query.length,
    count_dot: countChar('.'),
    count_hyphen: countChar('-'),
    count_underscore: countChar('_'),
    count_slash: countChar('/'),
    count_digit: digits,
    count_at: countChar('@'),
    count_question: countChar('?'),
    count_equal: countChar('='),
    count_ampersand: countChar('&'),
    count_percent: countChar('%'),
    count_hash: countChar('#'),
    digit_to_letter_ratio: Number(digitToLetterRatio.toFixed(4)),
    is_ip_host: isIpAddress(parsed.hostname) ? 1 : 0,
    has_at_symbol: raw.includes('@') ? 1 : 0,
    num_subdomains: subLabels.length,
    is_suspicious_tld: isSuspiciousTld,
    is_https: parsed.explicitHttps ? 1 : 0,
    suspicious_keyword_count: keywordCount,
    brand_in_subdomain_or_path: brandMismatch,
    is_shortener: URL_SHORTENERS.has(registeredDomain) || URL_SHORTENERS.has(parsed.hostname) ? 1 : 0,
    hostname_entropy: Number(shannonEntropy(parsed.hostname).toFixed(4)),
    path_entropy: Number(shannonEntropy(parsed.path).toFixed(4)),
    has_punycode: parsed.hostname.includes('xn--') ? 1 : 0,
    has_double_slash_in_path: parsed.path.includes('//') ? 1 : 0,
    has_port: parsed.hasPort ? 1 : 0,
  };
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export function predictUrlPreview(url: string, threshold = 0.5): UrlPredictionResult {
  const parsed = safeParseUrl(url);
  const f = extractUrlFeatures(parsed.raw);

  // Transparent linear log-odds preview scorer over the exact 29 lexical features.
  const terms: Array<{ key: FeatureName; contrib: number; reason: string }> = [
    {
      key: 'brand_in_subdomain_or_path',
      contrib: f.brand_in_subdomain_or_path ? 1.85 : -0.1,
      reason: f.brand_in_subdomain_or_path
        ? 'Mentions a known brand in the subdomain or path outside the actual registered domain.'
        : 'No brand-vs-registered-domain mismatch detected.',
    },
    {
      key: 'is_ip_host',
      contrib: f.is_ip_host ? 2.1 : 0,
      reason: 'Uses a raw IP address instead of a registered domain name.',
    },
    {
      key: 'has_punycode',
      contrib: f.has_punycode ? 1.9 : 0,
      reason: 'Uses punycode (xn--), which can hide lookalike Unicode characters.',
    },
    {
      key: 'has_at_symbol',
      contrib: f.has_at_symbol ? 1.7 : 0,
      reason: "Contains '@' which browsers treat as userinfo before the true destination host.",
    },
    {
      key: 'is_suspicious_tld',
      contrib: f.is_suspicious_tld ? 1.35 : -0.25,
      reason: f.is_suspicious_tld
        ? 'Uses a top-level domain frequently abused in phishing campaigns.'
        : 'Uses a mainstream top-level domain.',
    },
    {
      key: 'suspicious_keyword_count',
      contrib: f.suspicious_keyword_count > 0 ? Math.min(f.suspicious_keyword_count, 5) * 0.58 : -0.35,
      reason:
        f.suspicious_keyword_count > 0
          ? `Contains ${f.suspicious_keyword_count} credential-harvesting keyword(s) (login, verify, secure, etc.).`
          : 'No common credential-harvesting keywords in URL.',
    },
    {
      key: 'is_shortener',
      contrib: f.is_shortener ? 1.15 : 0,
      reason: 'Uses a URL shortener that conceals the true landing destination.',
    },
    {
      key: 'has_double_slash_in_path',
      contrib: f.has_double_slash_in_path ? 0.95 : 0,
      reason: "Contains '//' inside the URL path, often used in redirect obfuscation.",
    },
    {
      key: 'has_port',
      contrib: f.has_port ? 0.9 : 0,
      reason: 'Specifies an explicit port number uncommon on consumer login pages.',
    },
    {
      key: 'is_https',
      contrib: f.is_https ? -0.55 : 0.75,
      reason: f.is_https
        ? 'Uses HTTPS (note: HTTPS alone never proves a website is legitimate).'
        : 'Does not use HTTPS encryption (http:// or no scheme).',
    },
    {
      key: 'num_subdomains',
      contrib: f.num_subdomains >= 2 ? (f.num_subdomains - 1) * 0.45 : -0.15,
      reason: `Has ${f.num_subdomains} subdomain level(s) (${f.num_subdomains >= 2 ? 'stacked subdomains' : 'typical structure'}).`,
    },
    {
      key: 'url_length',
      contrib: f.url_length > 75 ? Math.min((f.url_length - 75) * 0.015, 0.9) : -0.2,
      reason: `Total URL length is ${f.url_length} characters (${f.url_length > 75 ? 'unusually long' : 'typical length'}).`,
    },
    {
      key: 'count_hyphen',
      contrib: f.count_hyphen >= 2 ? Math.min(f.count_hyphen * 0.22, 0.9) : -0.1,
      reason: `Contains ${f.count_hyphen} hyphen(s) in the URL.`,
    },
    {
      key: 'hostname_entropy',
      contrib: f.hostname_entropy > 3.6 ? (f.hostname_entropy - 3.4) * 0.65 : -0.1,
      reason: `Hostname Shannon entropy is ${f.hostname_entropy.toFixed(2)} bits.`,
    },
    {
      key: 'digit_to_letter_ratio',
      contrib: f.digit_to_letter_ratio > 0.25 ? Math.min(f.digit_to_letter_ratio * 1.1, 0.9) : -0.05,
      reason: `Digit-to-letter ratio is ${f.digit_to_letter_ratio.toFixed(2)}.`,
    },
  ];

  const bias = -1.15;
  const logit = bias + terms.reduce((acc, item) => acc + item.contrib, 0);
  const probability = Math.min(Math.max(sigmoid(logit), 0.001), 0.999);

  const nonZero = terms
    .filter((t) => Math.abs(t.contrib) > 0.01)
    .sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));

  return {
    rawInputTruncated: parsed.truncated,
    defangedUrl: defangUrl(parsed.raw),
    registeredDomain: getRegisteredDomain(parsed.raw),
    probability,
    threshold,
    verdict: getVerdict(probability, threshold),
    features: f,
    contributions: nonZero.slice(0, 8).map((t) => ({ label: t.key, impact: Number(t.contrib.toFixed(3)) })),
    reasons: nonZero.slice(0, 5).map((t) => ({
      key: t.key,
      direction: t.contrib > 0 ? 'risk' : 'safe',
      reason: t.reason,
    })),
  };
}

// ---------------------------------------------------------------------------
// Email Cleaning & Preview Scorer
// ---------------------------------------------------------------------------

export function cleanEmailText(rawInput: string, maxChars = MAX_EMAIL_LENGTH): string {
  if (!rawInput) return '';
  let text = rawInput.slice(0, maxChars);
  text = text.replace(/<(script|style)[^>]*>[\s\S]*?<\/\1>/gi, ' ');
  text = text.replace(/<[^>]+>/g, ' ');
  text = text.replace(
    /^\s*(?:x-from|x-to|x-cc|x-bcc|x-folder|x-origin|x-filename|message-id|return-path|received|mime-version|content-type|content-transfer-encoding|delivered-to|dkim-signature|authentication-results|x-mailer|x-spam-[a-z-]+)\s*:.*$/gim,
    ' '
  );
  text = text.replace(
    /(?:^[-_=]{3,}\s*(?:original message|forwarded message)\s*[-_=]{3,}$|^\s*sent from my (?:iphone|ipad|android|mobile device).*$|^\s*forwarded by .*$|^\s*click here to unsubscribe.*$)/gim,
    ' '
  );
  text = text.toLowerCase();
  text = text.replace(/(?:https?:\/\/|www\.)[^\s<>"')]+/gi, ' <URL> ');
  text = text.replace(/\b\d+(?:[.,:/-]\d+)*\b/g, ' <NUM> ');
  return text.replace(/\s+/g, ' ').trim();
}

const EMAIL_TOKEN_WEIGHTS: Record<string, number> = {
  urgent: 1.35,
  immediately: 1.1,
  suspended: 1.45,
  verify: 1.2,
  password: 1.25,
  account: 0.75,
  locked: 1.2,
  unauthorized: 1.25,
  expire: 1.05,
  expires: 1.05,
  'final notice': 1.4,
  'act now': 1.25,
  '24 hours': 1.1,
  '<url>': 0.9,
  click: 0.85,
  confirm: 0.7,
  bank: 0.85,
  billing: 0.75,
  wallet: 0.9,
  login: 0.95,
  signin: 0.95,
  security: 0.6,
  warning: 0.85,
  alert: 0.7,
  asap: 0.9,
  invoice: 0.55,
  // Benign cues
  meeting: -0.7,
  sprint: -0.85,
  agenda: -0.75,
  notes: -0.65,
  team: -0.45,
  lunch: -0.7,
  newsletter: -0.65,
  calendar: -0.6,
  conference: -0.65,
  retrospective: -0.8,
  lecture: -0.8,
  slides: -0.75,
  planning: -0.6,
  standup: -0.75,
  pull: -0.5,
  digest: -0.55,
  thanks: -0.4,
};

export function predictEmailPreview(rawText: string, threshold = 0.5): EmailPredictionResult {
  const truncated = rawText.length > MAX_EMAIL_LENGTH;
  const cleaned = cleanEmailText(rawText);

  if (!cleaned) {
    return {
      rawInputTruncated: truncated,
      cleanedPreview: '',
      emptyAfterCleaning: true,
      probability: 0,
      threshold,
      verdict: 'LIKELY SAFE',
      contributions: [],
      reasons: [
        {
          key: 'empty',
          direction: 'safe',
          reason: 'No analyzable text remained after stripping HTML and boilerplate.',
        },
      ],
    };
  }

  const lowerCleaned = cleaned.toLowerCase();
  const tokens = lowerCleaned.match(/<url>|<num>|\b[a-z][a-z0-9_]+\b/g) ?? [];
  const counts = new Map<string, number>();
  for (const tok of tokens) {
    counts.set(tok, (counts.get(tok) ?? 0) + 1);
  }
  for (let i = 0; i < tokens.length - 1; i += 1) {
    const bigram = `${tokens[i]} ${tokens[i + 1]}`;
    counts.set(bigram, (counts.get(bigram) ?? 0) + 1);
  }

  const contributions: ContributionItem[] = [];
  let sumWeight = 0;
  const lengthNorm = Math.max(1, Math.sqrt(tokens.length / 22));

  for (const [term, weight] of Object.entries(EMAIL_TOKEN_WEIGHTS)) {
    const tf = counts.get(term) ?? 0;
    if (tf > 0) {
      const sublinearTf = 1 + Math.log(tf);
      const impact = (weight * sublinearTf) / lengthNorm;
      sumWeight += impact;
      contributions.push({ label: term, impact: Number(impact.toFixed(3)) });
    }
  }

  contributions.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
  const probability = Math.min(Math.max(sigmoid(-0.85 + sumWeight), 0.001), 0.999);

  const reasons: ReasonItem[] = contributions.slice(0, 6).map((c) => ({
    key: c.label,
    direction: c.impact >= 0 ? 'risk' : 'safe',
    reason:
      c.impact >= 0
        ? `Term '${c.label}' pushed risk UP (commonly associated with phishing urgency or credential lures).`
        : `Term '${c.label}' pushed risk DOWN (typical of routine benign correspondence).`,
  }));

  if (reasons.length === 0) {
    reasons.push({
      key: 'neutral',
      direction: 'safe',
      reason: 'No strong phishing or benign trigger vocabulary matched in this short text.',
    });
  }

  return {
    rawInputTruncated: truncated,
    cleanedPreview: cleaned.slice(0, 500),
    emptyAfterCleaning: false,
    probability,
    threshold,
    verdict: getVerdict(probability, threshold),
    contributions: contributions.slice(0, 8),
    reasons,
  };
}

// ---------------------------------------------------------------------------
// Adversarial Mutations (Exact Mirror of phishguard_core.py)
// ---------------------------------------------------------------------------

function rebuildUrl(scheme: string, netloc: string, path: string, query: string, fragment: string): string {
  const s = scheme || 'http';
  const q = query ? `?${query}` : '';
  const fr = fragment ? `#${fragment}` : '';
  return `${s}://${netloc}${path}${q}${fr}`;
}

export const URL_MUTATIONS: Record<string, { label: string; fn: (url: string) => string }> = {
  remove_keywords: {
    label: 'Remove suspicious keywords',
    fn: (url) => {
      const original = url.trim();
      const parsed = safeParseUrl(original);
      const scheme = parsed.scheme || 'http';
      const hasPref = original.toLowerCase().startsWith(`${scheme}://`);
      let body = hasPref ? original.slice(scheme.length + 3) : original;
      for (const kw of SUSPICIOUS_KEYWORDS) {
        body = body.replace(new RegExp(kw, 'gi'), '');
      }
      body = body.replace(/[-_]{2,}/g, '-').replace(/\/{2,}/g, '/').replace(/^[-_.]+/, '');
      const result = hasPref ? `${scheme}://${body}` : body;
      return result === original ? `${original}${original.endsWith('/') ? '' : '/'}portal` : result;
    },
  },
  http_to_https: {
    label: 'Upgrade HTTP to HTTPS',
    fn: (url) => {
      const original = url.trim();
      if (/^http:\/\//i.test(original)) return original.replace(/^http:\/\//i, 'https://');
      if (/^https:\/\//i.test(original)) {
        if (/^https:\/\/www\./i.test(original)) return original.replace(/^https:\/\/www\./i, 'https://');
        return original.replace(/^https:\/\//i, 'https://www.');
      }
      return `https://${original}`;
    },
  },
  add_trusted_brand: {
    label: 'Add trusted brand/word',
    fn: (url) => {
      const parsed = safeParseUrl(url);
      const token = url.toLowerCase().includes('google') ? 'wikipedia-reference' : 'google-docs-help';
      const basePath = parsed.path.replace(/\/+$/, '');
      return rebuildUrl(parsed.scheme || 'http', parsed.netloc, `${basePath}/${token}`, parsed.query, parsed.fragment);
    },
  },
  strip_query_shorten_path: {
    label: 'Strip query & shorten path',
    fn: (url) => {
      const original = url.trim();
      const parsed = safeParseUrl(original);
      const segments = parsed.path.split('/').filter(Boolean);
      const shortPath = segments.length > 0 ? `/${segments[0].slice(0, 8)}` : '';
      const res = rebuildUrl(parsed.scheme || 'http', parsed.netloc, shortPath, '', '');
      return res === original ? rebuildUrl(parsed.scheme || 'http', parsed.netloc, '/go', '', '') : res;
    },
  },
  swap_tld_to_com: {
    label: 'Swap TLD to .com',
    fn: (url) => {
      const original = url.trim();
      const parsed = safeParseUrl(original);
      const scheme = parsed.scheme || 'http';
      if (!parsed.hostname || isIpAddress(parsed.hostname)) {
        return `${scheme}://portal-access.com${parsed.path || '/home'}`;
      }
      const { subdomain, domain, suffix } = parseDomainParts(parsed.hostname);
      const targetTld = suffix === 'com' ? 'org' : 'com';
      const newHost = domain
        ? subdomain
          ? `${subdomain}.${domain}.${targetTld}`
          : `${domain}.${targetTld}`
        : `${parsed.hostname}.${targetTld}`;
      const newNetloc = parsed.netloc.includes(parsed.hostname)
        ? parsed.netloc.replace(parsed.hostname, newHost)
        : newHost;
      const res = rebuildUrl(scheme, newNetloc, parsed.path, parsed.query, parsed.fragment);
      return res === original ? `${scheme}://alt-${newHost}${parsed.path}` : res;
    },
  },
  append_benign_path: {
    label: 'Append /blog or /images',
    fn: (url) => {
      const parsed = safeParseUrl(url);
      const basePath = parsed.path.replace(/\/+$/, '');
      const addition = basePath.endsWith('/blog') ? '/images' : '/blog';
      return rebuildUrl(parsed.scheme || 'http', parsed.netloc, `${basePath}${addition}`, parsed.query, parsed.fragment);
    },
  },
  char_tricks: {
    label: 'Character substitution (o -> 0)',
    fn: (url) => {
      const original = url.trim();
      const m = original.match(/^([a-zA-Z][a-zA-Z0-9+.-]*:\/\/)(.*)$/);
      const prefix = m ? m[1] : '';
      let body = m ? m[2] : original;
      const pairs: Array<[string, string]> = [['o', '0'], ['O', '0'], ['e', '3'], ['i', '1'], ['a', '4']];
      let changed = false;
      for (const [src, dst] of pairs) {
        if (body.includes(src)) {
          body = body.split(src).join(dst);
          changed = true;
          break;
        }
      }
      if (!changed) body = `${body}-0`;
      return `${prefix}${body}`;
    },
  },
  combined: {
    label: 'Combined evasion chain',
    fn: (url) => {
      let step = URL_MUTATIONS.http_to_https.fn(url);
      step = URL_MUTATIONS.swap_tld_to_com.fn(step);
      step = URL_MUTATIONS.remove_keywords.fn(step);
      step = URL_MUTATIONS.strip_query_shorten_path.fn(step);
      step = URL_MUTATIONS.append_benign_path.fn(step);
      return step;
    },
  },
};

const URGENT_PATTERNS = [
  /\burgent(?:ly)?\b/gi,
  /\bimmediately\b/gi,
  /\basap\b/gi,
  /\bact now\b/gi,
  /\bfinal notice\b/gi,
  /\blimited time\b/gi,
  /\b24 hours\b/gi,
  /\b48 hours\b/gi,
  /\bsuspended\b/gi,
  /\blocked\b/gi,
  /\bexpire[sd]?\b/gi,
  /\bwarning\b/gi,
  /\balert\b/gi,
  /\bunauthorized\b/gi,
];

const SYNONYM_MAP: Record<string, string> = {
  verify: 'check',
  account: 'profile',
  password: 'passphrase',
  suspended: 'paused',
  urgent: 'timely',
  click: 'open',
  bank: 'institution',
  confirm: 'review',
  login: 'access',
  security: 'safety',
};

const BENIGN_FILLER =
  '\n\nBest regards,\nWeekly Operations Digest\n' +
  'Reminder: Our quarterly team lunch is scheduled for Thursday at noon in the main ' +
  "conference room. Please share your agenda notes for Friday's project planning meeting " +
  'and review the updated office holiday calendar when you have a moment.';

export const EMAIL_MUTATIONS: Record<string, { label: string; fn: (text: string) => string }> = {
  remove_urgent_words: {
    label: 'Remove urgent words',
    fn: (text) => {
      let mutated = text;
      for (const pat of URGENT_PATTERNS) {
        mutated = mutated.replace(pat, '');
      }
      mutated = mutated.replace(/!+/g, '.').replace(/[ \t]{2,}/g, ' ').trim();
      return mutated === text.trim() ? `For your convenience, please note: ${text.trim()}` : mutated;
    },
  },
  add_benign_filler: {
    label: 'Add benign filler (good-word attack)',
    fn: (text) => `${text.trim()}${BENIGN_FILLER}`,
  },
  replace_url_text: {
    label: 'Replace URL with plain text',
    fn: (text) => {
      const replacement = 'visit our official portal by typing our company name into your browser';
      const mutated = text.replace(/(?:https?:\/\/|www\.)[^\s<>"')]+/gi, replacement);
      return mutated === text ? `${text.trim()} Please ${replacement}.` : mutated;
    },
  },
  synonym_swap: {
    label: 'Synonym swap (top phishing words)',
    fn: (text) => {
      let mutated = text;
      for (const [src, dst] of Object.entries(SYNONYM_MAP)) {
        mutated = mutated.replace(new RegExp(`\\b${src}\\b`, 'gi'), dst);
      }
      if (mutated === text) mutated = mutated.replace(/\blink\b/gi, 'page');
      if (mutated === text) mutated = `${text.trim()} Kindly review your profile details.`;
      return mutated;
    },
  },
  combined: {
    label: 'Combined evasion chain',
    fn: (text) => {
      let step = EMAIL_MUTATIONS.remove_urgent_words.fn(text);
      step = EMAIL_MUTATIONS.synonym_swap.fn(step);
      step = EMAIL_MUTATIONS.replace_url_text.fn(step);
      step = EMAIL_MUTATIONS.add_benign_filler.fn(step);
      return step;
    },
  },
};

export interface LoadedReports {
  data_summary?: Record<string, any>;
  generalization?: Record<string, any>;
  evasion?: Record<string, any>;
  thresholds?: Record<string, any>;
  explainability?: Record<string, any>;
}
