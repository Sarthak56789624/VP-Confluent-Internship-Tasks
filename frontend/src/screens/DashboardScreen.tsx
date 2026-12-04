import React, { useEffect, useState } from "react";
import { ArrowRight, Search } from "lucide-react";
import { api } from "../api/client";
import { Button, Card, EmptyState, ErrorBanner, LoadingState, PageHeader, StatTile } from "../components/ui";
import { ScreenId } from "../components/Sidebar";

export function DashboardScreen({
  onQuickSearch,
  onNavigate,
  onOpenConversation,
}: {
  onQuickSearch: (query: string) => void;
  onNavigate: (screen: ScreenId) => void;
  onOpenConversation: (convId: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [summary, setSummary] = useState<any>(null);
  const [sys, setSys] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const [s, p] = await Promise.all([api.dashboardSummary(), api.systemProfile()]);
      setSummary(s);
      setSys(p);
    } catch (err: any) {
      setError(err.message || "Failed to load dashboard");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  function submitSearch(e: React.FormEvent) {
    e.preventDefault();
    if (query.trim()) onQuickSearch(query.trim());
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Recruitment Intelligence Dashboard"
        subtitle="Search-first HR research workspace powered by deterministic filtering, hybrid RAG, and LangGraph."
      />

      {/* Search-first hero */}
      <Card className="border-indigo-200 bg-gradient-to-r from-indigo-50/80 to-white dark:border-indigo-900/60 dark:from-indigo-950/30 dark:to-slate-900">
        <form onSubmit={submitSearch} className="flex flex-wrap gap-3">
          <div className="relative flex-1 min-w-[240px]">
            <Search className="absolute left-3 top-2.5 h-5 w-5 text-slate-400" />
            <input
              type="text"
              aria-label="Ask AI recruitment assistant"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. Find Python developers with 5-9 years in Healthcare and cloud deployment..."
              className="w-full rounded-lg border border-slate-300 bg-white py-2.5 pl-10 pr-4 text-sm focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950"
            />
          </div>
          <Button type="submit">
            Search & Rank <ArrowRight className="h-4 w-4" />
          </Button>
          <Button type="button" variant="secondary" onClick={() => onNavigate("chat")}>
            Open AI Chat
          </Button>
        </form>
      </Card>

      {loading && <LoadingState message="Loading live workspace metrics..." />}
      {error && <ErrorBanner message={error} onRetry={load} />}

      {summary && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatTile label="Indexed Resumes" value={summary.counts.resumes} hint={`${summary.counts.sources} storage source(s)`} />
            <StatTile label="Candidate Profiles" value={summary.counts.candidates} hint={`${summary.counts.chunks} searchable chunks`} />
            <StatTile label="Ingestion Jobs" value={summary.counts.ingestion_jobs} hint="Incremental & deduplicated" />
            <StatTile
              label="Compute Backend"
              value={sys?.resource_plan?.execution_device?.toUpperCase() || "CPU"}
              hint={sys ? `${sys.hardware.os.family} • ${sys.resource_plan.worker_concurrency} worker(s)` : ""}
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <Card>
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Recent Searches</h2>
                <Button variant="ghost" onClick={() => onNavigate("history")}>View all</Button>
              </div>
              {summary.recent_searches.length === 0 ? (
                <EmptyState title="No searches yet" description="Run your first natural-language search above." />
              ) : (
                <ul className="divide-y divide-slate-100 dark:divide-slate-800">
                  {summary.recent_searches.map((s: any) => (
                    <li key={s.conversation_id} className="flex items-center justify-between py-2.5 text-sm">
                      <button
                        onClick={() => onOpenConversation(s.conversation_id)}
                        className="truncate text-left font-medium text-indigo-600 hover:underline dark:text-indigo-400"
                      >
                        {s.title}
                      </button>
                      <span className="ml-3 shrink-0 text-xs text-slate-400">
                        {new Date(s.updated_at).toLocaleString()}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </Card>

            <Card>
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Recent Audit Activity</h2>
                <Button variant="ghost" onClick={() => onNavigate("audit")}>Audit log</Button>
              </div>
              {summary.recent_audits.length === 0 ? (
                <EmptyState title="No activity logged" description="System actions will appear here automatically." />
              ) : (
                <ul className="divide-y divide-slate-100 dark:divide-slate-800">
                  {summary.recent_audits.map((a: any) => (
                    <li key={a.id} className="flex items-center justify-between py-2 text-xs">
                      <span>
                        <strong className="text-slate-800 dark:text-slate-200">{a.actor}</strong>{" "}
                        <span className="text-slate-500">{a.action}</span> ({a.resource_type})
                      </span>
                      <span className="text-slate-400">{new Date(a.created_at).toLocaleTimeString()}</span>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

