import React, { useEffect, useState } from "react";
import { Bot, Check, Send, Sparkles, UserCheck, X } from "lucide-react";
import { api, RankedCandidate, RankingResponse } from "../api/client";
import { CandidateCard } from "../components/CandidateCard";
import { SearchAutocompleteInput } from "../components/SearchAutocompleteInput";
import { Badge, Button, Card, EmptyState, ErrorBanner, LoadingState, PageHeader } from "../components/ui";

export function AIConversationalSearchScreen({
  conversationId,
  onConversationIdChange,
  onResultsReady,
  onViewProfile,
}: {
  conversationId: string | undefined;
  onConversationIdChange: (id: string) => void;
  onResultsReady: (query: string, matches: any[]) => void;
  onViewProfile: (candidateId: string) => void;
}) {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Array<{ role: "user" | "assistant"; text: string; data?: any }>>([]);
  const [pendingConfirm, setPendingConfirm] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!conversationId) return;
    api
      .getConversation(conversationId)
      .then((conv) => {
        setMessages(
          (conv.messages || []).map((m: any) => ({
            role: m.role,
            text: m.content,
            data: m.data || undefined,
          }))
        );
        setPendingConfirm(conv.pending_confirmation || null);
      })
      .catch(() => {});
  }, [conversationId]);

  async function submitText(rawText: string) {
    const text = rawText.trim();
    if (!text) return;
    setError("");
    setMessages((prev) => [...prev, { role: "user", text }]);
    setLoading(true);
    try {
      const resp = await api.runAutonomousAgent({ query: text, conversation_id: conversationId });
      onConversationIdChange(resp.conversation_id);
      setPendingConfirm(resp.awaiting_confirmation ? resp.pending_confirmation : null);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: resp.summary_text || "Completed.", data: resp },
      ]);
      if (resp.matches?.length) {
        onResultsReady(text, resp.matches);
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function sendQuery(e: React.FormEvent) {
    e.preventDefault();
    if (!input.trim()) return;
    const text = input.trim();
    setInput("");
    await submitText(text);
  }

  async function handleConfirm(approved: boolean) {
    if (!conversationId) return;
    setLoading(true);
    setError("");
    try {
      const resp = await api.confirmAgentAction({ conversation_id: conversationId, approved });
      setPendingConfirm(null);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: approved ? resp.summary_text || "Report generated." : "Sensitive action cancelled by human reviewer.",
          data: approved ? resp : undefined,
        },
      ]);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="AI Conversational Search"
        subtitle="Ask multi-step questions, refine criteria (add/remove/modify), or request comparisons & reports."
        actions={
          <Button
            variant="secondary"
            onClick={() => {
              setMessages([]);
              setPendingConfirm(null);
              onConversationIdChange("");
            }}
          >
            New Session
          </Button>
        }
      />

      {error && <ErrorBanner message={error} />}

      <Card className="flex flex-col gap-4">
        <div className="max-h-[460px] space-y-3 overflow-y-auto pr-1">
          {messages.length === 0 ? (
            <EmptyState
              title="Start a conversation"
              description="Try: 'Find Python developers with 5-9 years in Healthcare who built AI projects' or 'Only keep those who managed teams'."
            />
          ) : (
            messages.map((m, idx) => (
              <div
                key={idx}
                className={`rounded-xl p-3.5 text-sm ${
                  m.role === "user"
                    ? "ml-auto max-w-2xl bg-indigo-600 text-white"
                    : "mr-auto max-w-3xl border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-800/60"
                }`}
              >
                <div className="mb-1 flex items-center gap-1.5 text-xs font-semibold opacity-75">
                  {m.role === "assistant" && <Bot className="h-3.5 w-3.5" />}
                  <span>{m.role === "user" ? "HR Recruiter" : "AI Recruitment Agent"}</span>
                </div>
                <div className="whitespace-pre-wrap">{m.text}</div>

                {m.data?.clarification_questions?.length > 0 && (
                  <ul className="mt-2 list-disc pl-5 text-xs">
                    {m.data.clarification_questions.map((q: string, i: number) => <li key={i}>{q}</li>)}
                  </ul>
                )}

                {m.data?.spelling_suggestions?.length > 0 && (
                  <div className="mt-2.5 rounded-lg border border-amber-200 bg-amber-50/80 p-2.5 text-xs text-amber-950 dark:border-amber-900/60 dark:bg-amber-950/30 dark:text-amber-100">
                    <div className="mb-1.5 font-semibold">Related words detected for spelling:</div>
                    <div className="space-y-1.5">
                      {m.data.spelling_suggestions.map((s: any, i: number) => (
                        <div key={i} className="flex flex-wrap items-center gap-1.5">
                          <span className="line-through opacity-70">{s.original}</span>
                          <span>→</span>
                          <span className="font-semibold">{s.corrected}</span>
                          {s.related_words?.length > 0 && (
                            <>
                              <span className="text-amber-700 dark:text-amber-300">• Related:</span>
                              {s.related_words.map((rw: string) => (
                                <button
                                  key={rw}
                                  type="button"
                                  disabled={loading}
                                  onClick={() => submitText(`Find ${rw}`)}
                                  className="rounded-full border border-amber-300 bg-white px-2 py-0.5 text-[11px] font-medium text-amber-900 hover:bg-amber-100 dark:border-amber-700 dark:bg-slate-900 dark:text-amber-100 dark:hover:bg-amber-900/50"
                                >
                                  {rw}
                                </button>
                              ))}
                            </>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {m.data?.tool_history?.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {m.data.tool_history.map((t: any, i: number) => (
                      <Badge key={i} tone={t.status === "ok" ? "brand" : "warning"}>
                        {t.tool}: {t.status}
                      </Badge>
                    ))}
                  </div>
                )}

                {m.data?.matches?.length > 0 && (
                  <div className="mt-3 space-y-2">
                    {m.data.matches.map((cand: any) => (
                      <div key={cand.candidate_id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-white p-2.5 text-xs shadow-sm dark:bg-slate-900">
                        <div className="min-w-0 flex-1">
                          <span className="font-semibold">{cand.full_name || cand.candidate_id}</span>{" "}
                          <span className="text-slate-500">({cand.total_full_time_years} yrs)</span>
                          <div className="text-slate-500">{cand.explanation}</div>
                        </div>
                        <div className="flex shrink-0 items-center gap-1.5">
                          <Button variant="secondary" onClick={() => onViewProfile(cand.candidate_id)}>
                            <UserCheck className="h-3.5 w-3.5" /> Profile
                          </Button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {m.data?.reports?.length > 0 && (
                  <pre className="mt-2 max-h-48 overflow-auto rounded bg-slate-900 p-2 text-xs text-slate-100">
                    {JSON.stringify(m.data.reports[0], null, 2)}
                  </pre>
                )}
              </div>
            ))
          )}
        </div>

        {pendingConfirm && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
            <div>
              <strong>Human Confirmation Required:</strong> {pendingConfirm.reason}
            </div>
            <div className="flex gap-2">
              <Button onClick={() => handleConfirm(true)} disabled={loading}><Check className="h-4 w-4" /> Approve</Button>
              <Button variant="danger" onClick={() => handleConfirm(false)} disabled={loading}><X className="h-4 w-4" /> Cancel</Button>
            </div>
          </div>
        )}

        <form onSubmit={sendQuery} className="flex gap-2">
          <SearchAutocompleteInput
            value={input}
            onChange={setInput}
            onSelectSuggestion={(text) => {
              setInput("");
              submitText(text);
            }}
            placeholder="Ask a requirement or follow-up refinement..."
            ariaLabel="Ask a requirement or follow-up refinement"
            className="flex-1 min-w-[240px]"
            inputClassName="py-2.5"
            dropdownPlacement="top"
          />
          <Button type="submit" disabled={loading}>
            <Send className="h-4 w-4" /> {loading ? "Thinking..." : "Send"}
          </Button>
        </form>
      </Card>
    </div>
  );
}

export function CandidateSearchResultsScreen({
  initialQuery,
  compareIds,
  onToggleCompare,
  onViewProfile,
  onOpenCompare,
}: {
  initialQuery: string;
  compareIds: string[];
  onToggleCompare: (id: string) => void;
  onViewProfile: (id: string) => void;
  onOpenCompare: () => void;
}) {
  const [query, setQuery] = useState(initialQuery || "");
  const [data, setData] = useState<RankingResponse | null>(null);
  const [tab, setTab] = useState<"recommended" | "clarification">("recommended");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function runRank(q: string) {
    if (!q.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await api.rankCandidates({ query: q.trim(), include_comparison: true });
      setData(res);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (initialQuery.trim()) {
      setQuery(initialQuery);
      runRank(initialQuery);
    }
  }, [initialQuery]);

  const list: RankedCandidate[] =
    tab === "recommended"
      ? data?.recommended_for_review || []
      : data?.needs_human_clarification || [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Candidate Search Results & Evidence Ranking"
        subtitle="Mandatory requirements applied before weighted preference ranking. No candidates are automatically rejected."
        actions={
          compareIds.length >= 2 && (
            <Button onClick={onOpenCompare}>
              <Sparkles className="h-4 w-4" /> Compare ({compareIds.length})
            </Button>
          )
        }
      />

      <Card>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runRank(query);
          }}
          className="flex flex-wrap gap-2"
        >
          <SearchAutocompleteInput
            value={query}
            onChange={setQuery}
            onSelectSuggestion={(selected) => runRank(selected)}
            placeholder="Enter HR requirement (e.g. Python developer 5-9 years in Healthcare)..."
            ariaLabel="Search candidates and ranking requirements"
            showLeadingIcon
            className="flex-1 min-w-[240px]"
          />
          <Button type="submit" disabled={loading}>{loading ? "Ranking..." : "Rank Candidates"}</Button>
        </form>
        {data && (
          <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
            <strong>Notice:</strong> {data.score_disclaimer}
          </p>
        )}
      </Card>

      {error && <ErrorBanner message={error} />}
      {loading && <LoadingState message="Evaluating mandatory criteria and computing score breakdowns..." />}

      {data && !loading && (
        <>
          <div className="flex gap-2">
            <Button variant={tab === "recommended" ? "primary" : "secondary"} onClick={() => setTab("recommended")}>
              Recommended for Review ({data.recommended_for_review.length})
            </Button>
            <Button variant={tab === "clarification" ? "primary" : "secondary"} onClick={() => setTab("clarification")}>
              Needs Human Clarification ({data.needs_human_clarification.length})
            </Button>
          </div>

          {list.length === 0 ? (
            <EmptyState
              title="No candidates in this bucket"
              description="Try adjusting your criteria or inspecting the other review bucket."
            />
          ) : (
            <div className="space-y-4">
              {list.map((cand) => (
                <CandidateCard
                  key={cand.candidate_id}
                  candidate={cand}
                  selectedForCompare={compareIds.includes(cand.candidate_id)}
                  onToggleCompare={onToggleCompare}
                  onViewProfile={onViewProfile}
                />
              ))}
            </div>
          )}
        </>
      )}

      {!data && !loading && (
        <EmptyState
          title="Enter a search requirement"
          description="Submit a natural-language query above to rank indexed candidates with transparent evidence."
        />
      )}
    </div>
  );
}

