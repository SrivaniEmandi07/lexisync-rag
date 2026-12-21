"use client";

import { type SyntheticEvent, useEffect, useRef, useState } from "react";
import AmbientBackdrop from "@/components/AmbientBackdrop";
import ReactMarkdown from "react-markdown";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

type Modality = "slide" | "transcript" | "spec";

type IndexedDocument = {
  source_id: string;
  modality: Modality;
  size_bytes: number;
  modified_at: string;
};

function formatFileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatSubjectLabel(slug: string) {
  return slug
    .split("-")
    .map((word) =>
      word.length <= 3
        ? word.toUpperCase()
        : word.charAt(0).toUpperCase() + word.slice(1)
    )
    .join(" ");
}
interface Citation {
  source_id: string;
  modality: Modality;
  title: string;
  location: string;
  quote: string;
}

interface ConventionConflict {
  topic: string;
  conflict_type: string;
  explanation: string;
  source_a: Citation;
  source_b: Citation;
}

interface PrerequisiteItem {
  concept: string;
  why_needed: string;
  reference: Citation;
}

interface QueryResponse {
  question: string;
  grounded_answer: string;
  citations: Citation[];
  conflicts: ConventionConflict[];
  prerequisites: PrerequisiteItem[];
  retrieval_latency_ms: number;
}

const MODALITY_DOT: Record<Modality, string> = {
  spec: "bg-amber-400",
  transcript: "bg-emerald-400",
  slide: "bg-sky-400",
};

const MODALITY_TEXT: Record<Modality, string> = {
  spec: "text-amber-300",
  transcript: "text-emerald-300",
  slide: "text-sky-300",
};

const SAMPLE_QUESTIONS = [
  "EEG Beta band frequency bounds",
  "How is Welch's PSD normalized and what overlap should I use?",
  "How is the DFT forward transform scaled?",
];

function findCitationIndex(citations: Citation[], token: string): number {
  const inner = token.toLowerCase();
  return citations.findIndex(
    (c) =>
      inner.includes(c.location.toLowerCase()) ||
      inner.includes(c.source_id.toLowerCase()) ||
      c.location.toLowerCase().includes(inner.slice(0, 18))
  );
}

function renderInlineAnswer(answer: string, citations: Citation[]) {
  const parts = answer.split(/(`[^`]+`|\[[^\]]+\])/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length > 1) {
      return (
        <code
          key={idx}
          className="mx-0.5 rounded border border-slate-700/70 bg-slate-800/80 px-1.5 py-0.5 font-mono text-[13px] text-sky-200"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    if (!part.startsWith("[") || !part.endsWith("]")) {
      return <span key={idx}>{renderBoldText(part)}</span>;
    }

    const matchIndex = findCitationIndex(citations, part.slice(1, -1));
    if (matchIndex !== -1) {
      return (
        <a
          key={idx}
          href={`#source-${matchIndex + 1}`}
          title={citations[matchIndex].location}
          className="mx-0.5 font-mono text-xs text-sky-300 transition hover:text-sky-200 hover:underline"
        >
          [{matchIndex + 1}]
        </a>
      );
    }

    const raw = part.slice(1, -1);
    const short = raw.length > 26 ? `${raw.slice(0, 24)}…` : raw;
    return (
      <span
        key={idx}
        title={raw}
        className="mx-0.5 font-mono text-xs text-slate-400"
      >
        [{short}]
      </span>
    );
  });
}

function renderBoldText(text: string) {
  return text.split(/(\*\*.*?\*\*)/g).map((part, idx) =>
    part.startsWith("**") && part.endsWith("**") ? (
      <strong key={idx} className="font-semibold text-white">
        {part.slice(2, -2)}
      </strong>
    ) : (
      <span key={idx}>{part}</span>
    )
  );
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [history, setHistory] = useState<QueryResponse[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [activeSection, setActiveSection] = useState("answer");
  const [connected, setConnected] = useState<boolean | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadModality, setUploadModality] = useState<Modality>("slide");
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [isLibraryOpen, setIsLibraryOpen] = useState(false);
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [subjects, setSubjects] = useState<string[]>(["general"]);
  const [activeSubject, setActiveSubject] = useState<string>("general");
  const [isNewSubjectOpen, setIsNewSubjectOpen] = useState(false);
  const [newSubjectName, setNewSubjectName] = useState("");

  async function fetchSubjects() {
    try {
      const res = await fetch(`${apiUrl}/subjects`);
      if (!res.ok) return;
      const data = await res.json();
      const list: string[] = data.subjects ?? ["general"];
      setSubjects((prev) => Array.from(new Set([...prev, ...list])).sort());
    } catch {
      // ignore silent refresh failure
    }
  }

  useEffect(() => {
    void fetchSubjects();
  }, []);

  useEffect(() => {
    if (isLibraryOpen) void fetchDocuments();
  }, [activeSubject, isLibraryOpen]);

  function handleAddSubject(e: React.FormEvent) {
    e.preventDefault();
    const slug = newSubjectName
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    if (!slug) return;
    setSubjects((prev) => Array.from(new Set([...prev, slug])).sort());
    setActiveSubject(slug);
    setNewSubjectName("");
    setIsNewSubjectOpen(false);
  }

  async function fetchDocuments() {
    setLoadingDocs(true);
    setLibraryError(null);
    try {
      const res = await fetch(
        `${apiUrl}/documents?subject=${encodeURIComponent(activeSubject)}`
      );
      if (!res.ok) throw new Error(`Failed to load documents (${res.status})`);
      const data = await res.json();
      setDocuments(data.documents ?? []);
    } catch (err) {
      setLibraryError(
        err instanceof Error ? err.message : "Could not load library."
      );
    } finally {
      setLoadingDocs(false);
    }
  }

  async function handleDeleteDocument(modality: Modality, sourceId: string) {
    const key = `${modality}:${sourceId}`;
    setDeletingKey(key);
    setLibraryError(null);
    try {
      const res = await fetch(
        `${apiUrl}/documents/${modality}/${encodeURIComponent(sourceId)}`,
        { method: "DELETE" }
      );
      if (!res.ok) {
        const errData = await res.json().catch(() => null);
        throw new Error(errData?.detail || `Delete failed (${res.status})`);
      }
      setDocuments((prev) =>
        prev.filter((d) => !(d.modality === modality && d.source_id === sourceId))
      );
    } catch (err) {
      setLibraryError(
        err instanceof Error ? err.message : "Failed to delete file."
      );
    } finally {
      setDeletingKey(null);
    }
  }

  function openLibrary() {
    setIsLibraryOpen(true);
    void fetchDocuments();
  }

  const acceptByModality: Record<Modality, string> = {
    slide: ".pdf",
    spec: ".pdf",
    transcript: ".mp3,.mp4,.m4a,.srt",
  };
  const inputRef = useRef<HTMLInputElement>(null);
  const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

  useEffect(() => {
    fetch(`${apiUrl}/health`)
      .then((res) => setConnected(res.ok))
      .catch(() => setConnected(false));
  }, [apiUrl]);

  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        inputRef.current?.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  async function runQuery(q: string) {
    const trimmed = q.trim();
    if (!trimmed) return;

    setLoading(true);
    setError(null);
    setHistoryOpen(false);

    try {
      const res = await fetch(`${apiUrl}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: trimmed,
          top_k: 5,
          subject: activeSubject,
        }),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed with status ${res.status}`);
      }

      const data: QueryResponse = await res.json();
      setResult(data);
      setActiveSection("answer");
      setHistory((prev) => {
        const filtered = prev.filter((item) => item.question !== data.question);
        return [data, ...filtered].slice(0, 6);
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reach backend API.");
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e: SyntheticEvent<HTMLFormElement>) {
    e.preventDefault();
    runQuery(question);
  }

  function resetToHome() {
    setResult(null);
    setQuestion("");
    setError(null);
    setHistoryOpen(false);
    setActiveSection("answer");
  }

  async function handleUpload(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!uploadFile) return;

    setUploading(true);
    setUploadMsg(null);
    try {
      const formData = new FormData();
      formData.append("file", uploadFile);
      formData.append("modality", uploadModality);
      formData.append("subject", activeSubject === "all" ? "general" : activeSubject);

      const res = await fetch(`${apiUrl}/ingest`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Upload failed (${res.status})`);
      }

      const data = await res.json();
      setUploadMsg(`Indexed ${data.chunks_indexed} total chunks (added ${data.source_id}).`);
      setUploadFile(null);
      void fetchSubjects();
    } catch (err) {
      setUploadMsg(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }

  const navItems = [
    { id: "answer", label: "Answer" },
    ...(result && result.conflicts.length > 0 ? [{ id: "conflict", label: "Conflict" }] : []),
    { id: "sources", label: "Sources" },
    { id: "prerequisites", label: "Prerequisites" },
  ];

  const uniqueSources = result
    ? Array.from(
      new Map(result.citations.map((c) => [`${c.modality}:${c.source_id}`, c])).values()
    )
    : [];

  return (
    <main className="bg-lexisync-navy relative min-h-screen text-slate-100 antialiased">
      <AmbientBackdrop />

      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#0b1120]/85 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-6">
          <button
            type="button"
            onClick={resetToHome}
            className="flex shrink-0 cursor-pointer items-baseline gap-2.5 text-left transition hover:opacity-80"
          >
            <span className="font-serif text-xl font-semibold tracking-tight text-white">
              LexiSync
            </span>
            <span className="hidden text-xs text-slate-400 sm:inline">
              Study Reconciler
            </span>
          </button>

          <form onSubmit={handleSubmit} className="w-full max-w-lg">
            <div className="flex items-center gap-2 rounded-lg border border-slate-700/70 bg-slate-900/70 px-3 py-1.5 transition focus-within:border-slate-500">
              <svg
                className="h-4 w-4 shrink-0 text-slate-500"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={1.8}
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="m21 21-4.35-4.35m0 0A7.5 7.5 0 1 0 5.64 5.64a7.5 7.5 0 0 0 10.61 10.61Z"
                />
              </svg>
              <input
                ref={inputRef}
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask across slides, transcripts & specs..."
                className="w-full bg-transparent text-sm text-slate-100 placeholder-slate-500 outline-none"
              />
              <kbd className="hidden rounded border border-slate-700/80 px-1.5 py-0.5 font-mono text-[10px] text-slate-400 sm:inline">
                ⌘K
              </kbd>
              <button
                type="submit"
                disabled={loading || !question.trim()}
                className="shrink-0 rounded-md border border-slate-700 bg-slate-800 px-3 py-1 text-xs font-medium text-slate-100 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {loading ? "..." : "Analyze"}
              </button>
            </div>
          </form>

          <div className="relative flex shrink-0 items-center gap-2.5 text-sm">
            <button
              type="button"
              onClick={() => {
                setUploadMsg(null);
                setUploadFile(null);
                setUploadOpen(true);
              }}
              className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-sky-400/40 bg-sky-400/10 px-3 py-1.5 font-medium text-sky-200 transition hover:bg-sky-400/20"
            >
              <span>+</span> Upload
            </button>

            <button
              type="button"
              onClick={openLibrary}
              className="rounded-md border border-slate-700/80 bg-slate-800/60 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:bg-slate-800 hover:text-white"
            >
              Library
            </button>

            <div className="flex items-center gap-1.5">
              <select
                value={activeSubject}
                onChange={(e) => setActiveSubject(e.target.value)}
                className="rounded-md border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
                aria-label="Active subject"
              >
                <option value="all">All Subjects</option>
                {subjects.map((subj) => (
                  <option key={subj} value={subj}>
                    {formatSubjectLabel(subj)}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => {
                  setNewSubjectName("");
                  setIsNewSubjectOpen(true);
                }}
                title="Create new subject"
                className="rounded-md border border-slate-700/80 bg-slate-800/60 px-2 py-1.5 text-xs text-slate-300 transition hover:border-slate-500 hover:text-white"
              >
                +
              </button>
            </div>

            <button
              type="button"
              onClick={() => setHistoryOpen((open) => !open)}
              className="cursor-pointer rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-1.5 font-medium text-slate-200 transition hover:border-slate-500 hover:text-white"
            >
              History
            </button>

            <a
              href={`${apiUrl}/docs`}
              target="_blank"
              rel="noreferrer"
              className="hidden rounded-lg border border-slate-700/80 bg-slate-900/70 px-3 py-1.5 font-medium text-slate-300 transition hover:border-slate-500 hover:text-white sm:inline-block"
            >
              API Docs
            </a>

            <span className="hidden items-center gap-1.5 rounded-full border border-slate-700/70 bg-slate-900/60 px-2.5 py-1 text-xs md:flex">
              <span
                className={`h-2 w-2 rounded-full ${connected === null
                  ? "bg-slate-500"
                  : connected
                    ? "bg-emerald-400"
                    : "bg-rose-400"
                  }`}
              />
              <span className={connected ? "text-emerald-300" : "text-slate-400"}>
                {connected === null ? "Checking" : connected ? "Live" : "Offline"}
              </span>
            </span>

            {historyOpen && (
              <div className="absolute right-0 top-12 w-80 rounded-xl border border-slate-700/80 bg-[#0f172a] p-2.5 shadow-2xl">
                <p className="px-2 py-1 font-mono text-[11px] uppercase tracking-wider text-slate-400">
                  Recent Queries
                </p>
                {history.length === 0 ? (
                  <p className="px-2 py-2.5 text-sm text-slate-500">
                    No queries yet in this session.
                  </p>
                ) : (
                  <ul className="mt-1 space-y-1">
                    {history.map((item) => (
                      <li key={item.question}>
                        <button
                          type="button"
                          onClick={() => {
                            setQuestion(item.question);
                            setResult(item);
                            setHistoryOpen(false);
                          }}
                          className="w-full cursor-pointer truncate rounded-lg px-2.5 py-2 text-left text-sm text-slate-200 transition hover:bg-slate-800 hover:text-white"
                        >
                          {item.question}
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Editorial Layout */}
      <div className="relative z-10 mx-auto max-w-6xl px-6 py-10">
        {error && (
          <div className="mb-6 max-w-3xl rounded-md border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {error}
          </div>
        )}

        {!result ? (
          <div className="mx-auto max-w-2xl py-20 text-center">
            <p className="mb-3 font-mono text-xs uppercase tracking-widest text-slate-400">
              Coursework / Multi-Modal Audit
            </p>
            <h1 className="font-serif text-4xl font-semibold tracking-tight text-white">
              Reconcile conventions across lectures and specs
            </h1>
            <p className="mt-4 text-sm leading-relaxed text-slate-400">
              Query your indexed slides, lecture transcripts, and reference documentation to surface grounded answers and side-by-side convention discrepancies.
            </p>
            <div className="mt-8 flex flex-wrap justify-center gap-2.5">
              {SAMPLE_QUESTIONS.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => {
                    setQuestion(sample);
                    runQuery(sample);
                  }}
                  className="rounded-md border border-slate-700/70 bg-slate-900/60 px-3.5 py-2 text-xs text-slate-300 transition hover:border-slate-500 hover:text-white"
                >
                  {sample}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-12 lg:flex-row">
            {/* Reading Column */}
            <article className="min-w-0 max-w-3xl flex-1">
              <p className="mb-2 text-xs text-slate-400">
                Coursework <span className="mx-1.5 text-slate-600">/</span> Digital Signal Processing
              </p>

              <h1 className="font-serif text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                {result.question}
              </h1>

              {/* Subtle Status Badges */}
              <div className="mt-4 flex flex-wrap items-center gap-2 border-b border-slate-800/80 pb-6 text-xs">
                <span
                  className={`rounded px-2.5 py-1 font-medium ${result.conflicts.length > 0
                    ? "bg-amber-400/15 text-amber-300"
                    : "bg-emerald-400/15 text-emerald-300"
                    }`}
                >
                  {result.conflicts.length > 0
                    ? `${result.conflicts.length} conflict${result.conflicts.length > 1 ? "s" : ""} identified`
                    : "No conflicts identified"}
                </span>
                <span className="rounded bg-slate-800/80 px-2.5 py-1 text-slate-300">
                  {result.citations.length} source{result.citations.length !== 1 ? "s" : ""} cited
                </span>
                <span className="rounded bg-slate-800/80 px-2.5 py-1 text-slate-300">
                  {result.prerequisites.length} prerequisite{result.prerequisites.length !== 1 ? "s" : ""}
                </span>
                <span className="ml-1 font-mono text-[11px] text-slate-400">
                  {result.retrieval_latency_ms} ms latency
                </span>
              </div>

              {/* Grounded Answer */}
              <section id="answer" className="scroll-mt-24 pt-7">
                <section id="answer" className="scroll-mt-24 pt-7">
                  <h2 className="mb-3 font-serif text-lg font-medium text-white">
                    Grounded Answer
                  </h2>
                  <div className="prose prose-invert max-w-none text-[15px] leading-7 text-slate-200">
                    <ReactMarkdown
                      remarkPlugins={[remarkMath]}
                      rehypePlugins={[rehypeKatex]}
                    >
                      {result.grounded_answer}
                    </ReactMarkdown>
                  </div>
                </section>
              </section>

              {/* Convention Conflict Callouts */}
              {result.conflicts.length > 0 && (
                <section id="conflict" className="scroll-mt-24 mt-8 space-y-4">
                  {result.conflicts.map((conflict, idx) => {
                    const idxA = findCitationIndex(result.citations, conflict.source_a.location);
                    const idxB = findCitationIndex(result.citations, conflict.source_b.location);
                    return (
                      <div
                        key={idx}
                        className="rounded-r-lg border-l-2 border-amber-400 bg-amber-500/[0.07] px-5 py-4"
                      >
                        <p className="font-mono text-[11px] uppercase tracking-wider text-amber-300">
                          Convention Conflict · {conflict.topic}
                        </p>
                        <p className="mt-2 text-sm leading-relaxed text-slate-200">
                          {conflict.explanation}
                        </p>
                        <ul className="mt-3.5 space-y-2.5 text-xs">
                          {[
                            { src: conflict.source_a, cIdx: idxA },
                            { src: conflict.source_b, cIdx: idxB },
                          ].map(({ src, cIdx }, sIdx) => (
                            <li key={sIdx} className="space-y-0.5 pl-3">
                              <p className="font-mono text-[11px] text-slate-400">
                                <span className="mr-1.5 text-slate-500">•</span>
                                {cIdx !== -1 ? `[${cIdx + 1}] ` : ""}
                                <span className="uppercase">{src.modality}</span> ({src.source_id})
                              </p>
                              <p className="pl-3.5 font-mono text-xs leading-relaxed text-slate-100">
                                &ldquo;{src.quote}&rdquo;
                              </p>
                            </li>
                          ))}
                        </ul>
                      </div>
                    );
                  })}
                </section>
              )}

              {/* Sources Cited */}
              <section id="sources" className="scroll-mt-24 mt-10 border-t border-slate-800/80 pt-7">
                <h2 className="mb-4 font-serif text-lg font-medium text-white">
                  Sources Cited
                </h2>
                <div className="space-y-4">
                  {result.citations.map((cit, idx) => (
                    <div
                      key={idx}
                      id={`source-${idx + 1}`}
                      className="scroll-mt-24 text-sm"
                    >
                      <p className="font-mono text-[11px] text-slate-400">
                        <span className="mr-2 text-slate-500">[{idx + 1}]</span>
                        <span className={`uppercase ${MODALITY_TEXT[cit.modality]}`}>
                          {cit.modality}
                        </span>
                        <span className="mx-1.5 text-slate-600">·</span>
                        <span>{cit.location}</span>
                      </p>
                      <p className="mt-1 pl-7 text-[13px] leading-relaxed text-slate-200">
                        {cit.quote}
                      </p>
                    </div>
                  ))}
                </div>
              </section>

              {/* Prerequisites */}
              {result.prerequisites.length > 0 && (
                <section
                  id="prerequisites"
                  className="scroll-mt-24 mt-10 border-t border-slate-800/80 pt-7"
                >
                  <h2 className="mb-4 font-serif text-lg font-medium text-white">
                    Prerequisites
                  </h2>
                  <div className="space-y-3">
                    {result.prerequisites.map((pre, idx) => (
                      <div key={idx} className="text-sm">
                        <h3 className="font-medium text-slate-100">{pre.concept}</h3>
                        <p className="mt-0.5 text-[13px] leading-relaxed text-slate-400">
                          {pre.why_needed}
                        </p>
                        <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                          {pre.reference.location}
                        </p>
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </article>

            {/* Right Margin Rail */}
            <aside className="hidden w-64 shrink-0 border-l border-slate-800/70 pl-8 lg:block">
              <div className="sticky top-24 space-y-8">
                <div>
                  <h3 className="mb-3 font-mono text-[10px] font-medium uppercase tracking-widest text-slate-500">
                    Document Map
                  </h3>
                  <ul className="space-y-2 text-xs">
                    {navItems.map((item) => (
                      <li key={item.id}>
                        <a
                          href={`#${item.id}`}
                          onClick={() => setActiveSection(item.id)}
                          className={`flex items-center gap-2 transition ${activeSection === item.id
                            ? "font-medium text-white"
                            : "text-slate-400 hover:text-slate-200"
                            }`}
                        >
                          <span
                            className={`h-1 w-1 rounded-full ${activeSection === item.id ? "bg-slate-200" : "bg-slate-600"
                              }`}
                          />
                          {item.label}
                        </a>
                      </li>
                    ))}
                  </ul>
                </div>

                <div>
                  <h3 className="mb-3 font-mono text-[10px] font-medium uppercase tracking-widest text-slate-500">
                    Indexed Modalities
                  </h3>
                  <ul className="space-y-3 text-xs">
                    {uniqueSources.map((src) => (
                      <li key={`${src.modality}:${src.source_id}`} className="flex items-start gap-2.5">
                        <span
                          className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${MODALITY_DOT[src.modality]}`}
                        />
                        <div className="min-w-0">
                          <p className="font-medium capitalize text-slate-200">
                            {src.modality}
                          </p>
                          <p className="truncate font-mono text-[10px] text-slate-500">
                            {src.source_id}
                          </p>
                        </div>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </aside>
          </div>
        )}
      </div>
      {uploadOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-xl border border-slate-700/80 bg-[#0f172a] p-6 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="font-serif text-xl font-semibold text-white">
                Upload Course Material
              </h2>
              <button
                type="button"
                onClick={() => setUploadOpen(false)}
                className="cursor-pointer text-sm text-slate-400 transition hover:text-white"
              >
                Close
              </button>
            </div>

            <form onSubmit={handleUpload} className="space-y-4 text-sm">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Modality
                </label>
                <select
                  value={uploadModality}
                  onChange={(e) => {
                    setUploadModality(e.target.value as Modality);
                    setUploadFile(null);
                  }}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-slate-100 outline-none focus:border-sky-400"
                >
                  <option value="slide">Lecture Slides (.pdf)</option>
                  <option value="spec">Reference Spec / Lab Manual (.pdf)</option>
                  <option value="transcript">Lecture Recording / Subtitles (.mp3, .mp4, ,.m4a, .srt)</option>
                </select>
                <p className="mt-1.5 text-xs text-slate-400">
                  {uploadModality === "slide" &&
                    "Class presentations and deck exports used for lecture context."}
                  {uploadModality === "spec" &&
                    "Official docs, lab manuals, or guidelines treated as authoritative during conflict checks."}
                  {uploadModality === "transcript" &&
                    "Audio/video clips or .srt captions, automatically converted into timestamped segments."}
                </p>
              </div>

              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  File ({acceptByModality[uploadModality]})
                </label>
                <input
                  key={uploadModality}
                  type="file"
                  accept={acceptByModality[uploadModality]}
                  onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-slate-800 file:px-2.5 file:py-1 file:text-slate-100"
                />
              </div>

              {uploadMsg && (
                <p className="rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-2 text-xs text-slate-200">
                  {uploadMsg}
                </p>
              )}

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setUploadOpen(false)}
                  className="cursor-pointer rounded-lg border border-slate-700 px-4 py-2 text-slate-300 hover:text-white"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={!uploadFile || uploading}
                  className="cursor-pointer rounded-lg bg-sky-400 px-4 py-2 font-semibold text-slate-950 transition hover:bg-sky-300 disabled:opacity-40"
                >
                  {uploading ? "Indexing..." : "Index File"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
      {isLibraryOpen && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/50 backdrop-blur-[1px]">
          <div
            className="flex h-full w-full max-w-md flex-col border-l border-slate-800 bg-slate-950 shadow-2xl"
            role="dialog"
            aria-label="Document Library"
          >
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
              <div>
                <h2 className="text-sm font-semibold text-white">Document Library</h2>
                <p className="text-xs text-slate-400">
                  {documents.length} indexed {documents.length === 1 ? "file" : "files"}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setIsLibraryOpen(false)}
                className="rounded px-2 py-1 text-xs text-slate-400 transition hover:bg-slate-800 hover:text-white"
              >
                Close
              </button>
            </div>

            <div className="flex-1 overflow-y-auto px-5 py-4 space-y-6">
              {libraryError && (
                <div className="rounded-md border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
                  {libraryError}
                </div>
              )}

              {loadingDocs ? (
                <p className="text-xs text-slate-400">Loading indexed files…</p>
              ) : documents.length === 0 ? (
                <p className="text-xs text-slate-400">
                  No files indexed yet. Use <span className="text-slate-200">+ Upload</span> to add slides, specs, or transcripts.
                </p>
              ) : (
                (
                  [
                    { key: "slide", label: "Lecture Slides" },
                    { key: "spec", label: "Reference Specs" },
                    { key: "transcript", label: "Transcripts" },
                  ] as const
                ).map(({ key, label }) => {
                  const group = documents.filter((d) => d.modality === key);
                  return (
                    <div key={key}>
                      <div className="mb-2 flex items-center justify-between">
                        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                          {label}
                        </h3>
                        <span className="font-mono text-[11px] text-slate-500">
                          {group.length}
                        </span>
                      </div>

                      {group.length === 0 ? (
                        <p className="text-xs text-slate-600">None uploaded</p>
                      ) : (
                        <ul className="space-y-2">
                          {group.map((doc) => {
                            const itemKey = `${doc.modality}:${doc.source_id}`;
                            const isDeleting = deletingKey === itemKey;
                            return (
                              <li
                                key={itemKey}
                                className="flex items-center justify-between gap-3 rounded-md border border-slate-800/90 bg-slate-900/70 px-3 py-2.5"
                              >
                                <div className="min-w-0">
                                  <p
                                    className="truncate text-xs font-medium text-slate-200"
                                    title={doc.source_id}
                                  >
                                    {doc.source_id}
                                  </p>
                                  <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                                    {formatFileSize(doc.size_bytes)}
                                  </p>
                                </div>
                                <button
                                  type="button"
                                  disabled={isDeleting}
                                  onClick={() =>
                                    void handleDeleteDocument(doc.modality, doc.source_id)
                                  }
                                  className="shrink-0 rounded border border-slate-700/70 px-2 py-1 text-[11px] text-slate-300 transition hover:border-red-500/60 hover:bg-red-500/10 hover:text-red-300 disabled:opacity-50"
                                >
                                  {isDeleting ? "Removing…" : "Delete"}
                                </button>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}
      {isNewSubjectOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-[1px]"
          onClick={() => setIsNewSubjectOpen(false)}
        >
          <div
            className="w-full max-w-sm rounded-xl border border-slate-800 bg-slate-950 p-5 shadow-2xl"
            role="dialog"
            aria-label="New Subject"
            onClick={(e) => e.stopPropagation()}
          >
            <h2 className="text-sm font-semibold text-white">New Subject</h2>
            <p className="mt-1 text-xs text-slate-400">
              Create a separate workspace to isolate documents and queries.
            </p>

            <form onSubmit={handleAddSubject} className="mt-4 space-y-4">
              <input
                type="text"
                autoFocus
                value={newSubjectName}
                onChange={(e) => setNewSubjectName(e.target.value)}
                placeholder="e.g., DSP, ML, Operating Systems"
                className="w-full rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
              />

              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setIsNewSubjectOpen(false)}
                  className="rounded-lg border border-slate-700/80 px-3 py-1.5 text-xs text-slate-300 transition hover:bg-slate-800 hover:text-white"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={!newSubjectName.trim()}
                  className="rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-medium text-slate-950 transition hover:bg-sky-400 disabled:opacity-50"
                >
                  Create
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </main>
  );
}