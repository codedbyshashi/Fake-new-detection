import React from "react";
import ReactDOM from "react-dom/client";
import { Activity, FileText, Loader2, ShieldCheck, History, MessageSquare } from "lucide-react";
import "./styles.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

function App() {
  const [text, setText] = React.useState("");
  const [sourceUrl, setSourceUrl] = React.useState("");
  const [language, setLanguage] = React.useState("english");
  const [threshold, setThreshold] = React.useState(0.5);
  const [result, setResult] = React.useState(null);
  const [history, setHistory] = React.useState([]);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState("");
  const [feedbackStatus, setFeedbackStatus] = React.useState("");

  const scrollToSection = (id) => {
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const analyzeNews = async () => {
    setError("");
    setFeedbackStatus("");
    setResult(null);

    if (!text.trim() && !sourceUrl.trim()) {
      setError("Paste a news article or enter a Source URL before running analysis.");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: text.trim(),
          source_url: sourceUrl.trim() || null,
          language,
          threshold: Number(threshold),
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "The API could not analyze this article.");
      }
      setResult(data);
      setHistory((items) => [
        {
          id: crypto.randomUUID(),
          preview: data.analyzed_text_preview || text.trim().slice(0, 140) || sourceUrl.trim(),
          prediction: data.prediction,
          confidence: data.confidence,
          language: data.language,
          sourceUrl: data.source_url,
        },
        ...items,
      ].slice(0, 6));
      setTimeout(() => scrollToSection("result"), 100);
    } catch (err) {
      setError(err.message || "Unable to connect to the detection API.");
    } finally {
      setLoading(false);
    }
  };

  const sendFeedback = async (userLabel) => {
    if (!text.trim() && !sourceUrl.trim()) return;
    setFeedbackStatus("");
    try {
      const response = await fetch(`${API_URL}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: text.trim(),
          source_url: sourceUrl.trim() || null,
          user_label: userLabel,
          prediction: result?.prediction,
          confidence: result?.confidence,
          language,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Feedback was not saved.");
      }
      setFeedbackStatus("Feedback saved for retraining.");
    } catch (err) {
      setFeedbackStatus(err.message || "Feedback could not be saved.");
    }
  };

  const resultTone =
    result?.prediction === "FAKE"
      ? "border-red-200 bg-red-50 text-red-700"
      : result?.prediction === "REAL"
        ? "border-emerald-200 bg-emerald-50 text-emerald-700"
        : "border-amber-200 bg-amber-50 text-amber-700";

  return (
    <main className="min-h-screen bg-[#f5f7fb] text-slate-950">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-4">
          <button onClick={() => scrollToSection("home")} className="text-xl font-bold text-blue-900">
            FakeNews AI
          </button>
          <nav className="hidden gap-8 text-sm text-slate-600 md:flex">
            <button className="hover:text-blue-900" onClick={() => scrollToSection("home")}>Home</button>
            <button className="hover:text-blue-900" onClick={() => scrollToSection("detect")}>Detect</button>
            <button className="hover:text-blue-900" onClick={() => scrollToSection("history")}>History</button>
            <button className="hover:text-blue-900" onClick={() => scrollToSection("feedback")}>Feedback</button>
          </nav>
        </div>
      </header>

      <section id="home" className="mx-auto max-w-6xl scroll-mt-24 px-5 py-12 md:py-16">
        <div className="mx-auto max-w-3xl text-center">
          <div className="mb-4 inline-flex items-center gap-2 rounded-md bg-blue-50 px-3 py-1 text-xs font-bold uppercase tracking-wide text-blue-800">
            <ShieldCheck size={14} />
            NLP-powered verification
          </div>
          <h1 className="text-4xl font-bold leading-tight md:text-6xl">Fake News Detection using AI</h1>
          <p className="mt-5 text-lg leading-8 text-slate-600">
            Analyze multilingual news text with model comparison, calibrated confidence, and feedback-ready retraining data.
          </p>
        </div>

        <div className="mx-auto mt-10 grid max-w-5xl gap-6 md:grid-cols-[1fr_420px] md:items-stretch">
          <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="text-2xl font-bold">Verify the source of truth.</h2>
            <p className="mt-4 leading-7 text-slate-600">
              Paste an article, choose the language, set your confidence threshold, and capture user feedback for future retraining.
            </p>
          </div>
          <img
            className="h-64 w-full rounded-lg object-cover shadow-xl shadow-slate-200"
            src="https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=1100&q=80"
            alt="Digital news analysis workspace"
          />
        </div>

        <div id="detect" className="mt-10 scroll-mt-24 rounded-lg border border-slate-200 bg-white shadow-xl shadow-slate-200/70">
          <div className="flex items-center gap-3 border-b border-slate-100 px-5 py-4 text-sm font-bold uppercase tracking-wide text-blue-900">
            <FileText size={20} />
            Paste news article
          </div>
          <textarea
            value={text}
            onChange={(event) => setText(event.target.value)}
            className="min-h-80 w-full resize-y p-5 text-lg leading-8 outline-none placeholder:text-slate-400"
            placeholder="Paste the content of the news article here..."
          />
          <div className="grid gap-4 border-t border-slate-100 bg-slate-50 p-5 md:grid-cols-[1fr_180px_210px_220px]">
            <label className="block">
              <span className="mb-2 block text-xs font-bold uppercase tracking-wide text-slate-500">Source URL</span>
              <input
                value={sourceUrl}
                onChange={(event) => setSourceUrl(event.target.value)}
                className="w-full rounded-md border border-slate-200 bg-white px-4 py-3 outline-none focus:border-blue-600"
                placeholder="https://news-site.com/article"
              />
              <span className="mt-1 block text-xs text-slate-500">Paste a URL to fetch article text automatically.</span>
            </label>
            <label className="block">
              <span className="mb-2 block text-xs font-bold uppercase tracking-wide text-slate-500">Language</span>
              <select
                value={language}
                onChange={(event) => setLanguage(event.target.value)}
                className="w-full rounded-md border border-slate-200 bg-white px-4 py-3 outline-none focus:border-blue-600"
              >
                <option value="english">English</option>
                <option value="hindi">Hindi</option>
                <option value="spanish">Spanish</option>
                <option value="french">French</option>
                <option value="german">German</option>
              </select>
            </label>
            <label className="block">
              <span className="mb-2 block text-xs font-bold uppercase tracking-wide text-slate-500">Confidence Threshold</span>
              <input
                type="number"
                min="0"
                max="1"
                step="0.05"
                value={threshold}
                onChange={(event) => setThreshold(event.target.value)}
                placeholder="0.50 means 50%"
                className="w-full rounded-md border border-slate-200 bg-white px-4 py-3 outline-none focus:border-blue-600"
                aria-label="Confidence threshold"
              />
              <span className="mt-1 block text-xs text-slate-500">Below this, result becomes uncertain.</span>
            </label>
            <button
              onClick={analyzeNews}
              disabled={loading}
              className="mt-6 inline-flex items-center justify-center gap-3 rounded-md bg-blue-800 px-5 py-3 font-bold text-white shadow-lg shadow-blue-900/20 transition hover:bg-blue-900 disabled:cursor-not-allowed disabled:opacity-70 md:mt-6"
            >
              {loading ? <Loader2 className="animate-spin" size={20} /> : <Activity size={20} />}
              Analyze News
            </button>
          </div>
        </div>

        {error && <div className="mt-6 rounded-md border border-red-200 bg-red-50 px-5 py-4 text-red-700">{error}</div>}

        {result && (
          <section id="result" className="mt-8 scroll-mt-24 grid gap-6 md:grid-cols-[1fr_360px]">
            <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
              <p className="text-sm font-semibold uppercase tracking-wide text-slate-500">Analysis Result</p>
              <div className={`mt-4 inline-flex rounded-md border px-4 py-2 text-sm font-bold ${resultTone}`}>
                {result.prediction === "FAKE" ? "Fake News" : result.prediction === "REAL" ? "Real News" : "Uncertain"}
              </div>
              <p className="mt-5 text-slate-600">
                The model returned a calibrated prediction using the selected language and confidence threshold.
              </p>
              {result.source_url && (
                <p className="mt-3 break-words text-sm text-slate-500">
                  Source analyzed: {result.source_url}
                </p>
              )}
              {result.analyzed_text_preview && !text.trim() && (
                <div className="mt-4 rounded-lg border border-slate-200 bg-white p-4 text-sm leading-6 text-slate-600">
                  {result.analyzed_text_preview}...
                </div>
              )}
              {result.reasons?.length > 0 && (
                <div className="mt-6 rounded-lg border border-slate-200 bg-slate-50 p-5">
                  <p className="text-sm font-bold uppercase tracking-wide text-slate-500">Why this result</p>
                  <ul className="mt-3 space-y-3 text-sm leading-6 text-slate-700">
                    {result.reasons.map((reason) => (
                      <li key={reason} className="flex gap-3">
                        <span className="mt-2 h-2 w-2 shrink-0 rounded-full bg-blue-800" />
                        <span>{reason}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <div className="mt-6 flex flex-wrap items-center gap-3">
                <button onClick={() => sendFeedback("REAL")} className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-bold text-white">
                  Mark Real
                </button>
                <button onClick={() => sendFeedback("FAKE")} className="rounded-md bg-red-600 px-4 py-2 text-sm font-bold text-white">
                  Mark Fake
                </button>
                {feedbackStatus && <span className="text-sm text-slate-600">{feedbackStatus}</span>}
              </div>
            </div>
            <div className="rounded-lg bg-blue-800 p-6 text-white shadow-lg shadow-blue-900/20">
              <p className="text-sm font-semibold uppercase tracking-widest text-blue-100">Confidence Score</p>
              <div className="mt-4 text-6xl font-bold">{Math.round(result.confidence * 1000) / 10}%</div>
              <p className="mt-4 leading-7 text-blue-50">
                Threshold: {Math.round(result.threshold * 100)}%. Language: {result.language}.
              </p>
            </div>
          </section>
        )}

        <section id="history" className="mt-12 scroll-mt-24">
          <div className="flex items-center gap-3">
            <History className="text-blue-800" size={24} />
            <div>
              <h2 className="text-2xl font-bold">Verification History</h2>
              <p className="text-slate-600">Recent checks from this browser session.</p>
            </div>
          </div>
          <div className="mt-5 grid gap-4 md:grid-cols-3">
            {history.length === 0 ? (
              <div className="rounded-lg border border-slate-200 bg-white p-5 text-slate-600 md:col-span-3">
                Your analyzed articles will appear here.
              </div>
            ) : (
              history.map((item) => (
                <article key={item.id} className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-xs font-bold uppercase tracking-wide text-slate-500">{item.language}</span>
                    <span className="rounded-md bg-slate-100 px-2 py-1 text-xs font-bold text-slate-700">{item.prediction}</span>
                  </div>
                  {item.sourceUrl && <p className="mt-3 truncate text-xs text-slate-500">{item.sourceUrl}</p>}
                  <p className="mt-4 line-clamp-3 text-sm leading-6 text-slate-700">{item.preview}</p>
                  <p className="mt-4 text-sm font-bold text-blue-900">{Math.round(item.confidence * 1000) / 10}% confidence</p>
                </article>
              ))
            )}
          </div>
        </section>

        <section id="feedback" className="mt-12 scroll-mt-24 rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-3">
            <MessageSquare className="text-blue-800" size={24} />
            <div>
              <h2 className="text-2xl font-bold">Feedback</h2>
              <p className="text-slate-600">After an analysis, mark the result as real or fake to save retraining data.</p>
            </div>
          </div>
          <div className="mt-5 flex flex-wrap gap-3">
            <button
              onClick={() => sendFeedback("REAL")}
              disabled={!text.trim() && !sourceUrl.trim()}
              className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-bold text-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              Mark Current Text Real
            </button>
            <button
              onClick={() => sendFeedback("FAKE")}
              disabled={!text.trim() && !sourceUrl.trim()}
              className="rounded-md bg-red-600 px-4 py-2 text-sm font-bold text-white disabled:cursor-not-allowed disabled:opacity-50"
            >
              Mark Current Text Fake
            </button>
            {feedbackStatus && <span className="self-center text-sm text-slate-600">{feedbackStatus}</span>}
          </div>
        </section>
      </section>

      <footer className="border-t border-slate-200 px-5 py-8 text-sm text-slate-500">
        <div className="mx-auto flex max-w-6xl flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="font-bold text-blue-900">FakeNews AI</div>
            <div>Verifying the digital landscape.</div>
          </div>
          <div className="flex gap-6">
            <span>Privacy</span>
            <span>Terms</span>
            <span>API Docs</span>
            <span>Support</span>
          </div>
        </div>
      </footer>
    </main>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
