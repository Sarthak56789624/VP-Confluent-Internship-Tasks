import React, { useEffect, useState } from "react";
import { api, AuthUser, SystemProfileResponse, UserRole } from "../api/client";
import { Badge, Button, Card, EmptyState, ErrorBanner, LoadingState, PageHeader, StatTile } from "../components/ui";

export function SearchHistoryScreen({ onOpenConversation }: { onOpenConversation: (id: string) => void }) {
  const [items, setItems] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .listConversations()
      .then((r) => setItems(r.items))
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="space-y-6">
      <PageHeader title="Search History" subtitle="Resume past AI conversations with preserved filter context." />
      {error && <ErrorBanner message={error} />}
      {loading ? (
        <LoadingState message="Loading conversation history..." />
      ) : items.length === 0 ? (
        <EmptyState title="No conversation history yet" description="Run a query in AI Conversational Search to create a session." />
      ) : (
        <div className="space-y-3">
          {items.map((c) => (
            <Card key={c.conversation_id} className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="font-semibold">{c.title}</div>
                <div className="text-xs text-slate-500">
                  Updated {new Date(c.updated_at).toLocaleString()} • {c.last_candidates?.length || 0} candidate(s)
                </div>
              </div>
              <Button variant="secondary" onClick={() => onOpenConversation(c.conversation_id)}>Resume Session</Button>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}

export function AIConfigurationScreen() {
  const [weights, setWeights] = useState<Record<string, number> | null>(null);
  const [aiCfg, setAiCfg] = useState<Record<string, any> | null>(null);
  const [savedMsg, setSavedMsg] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([api.getWeights(), api.getAIConfig()])
      .then(([w, cfg]) => {
        setWeights(w.weights);
        setAiCfg(cfg);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  async function saveAll(e: React.FormEvent, reextract = false) {
    e.preventDefault();
    setError("");
    setSavedMsg("");
    try {
      if (weights) await api.updateWeights(weights);
      if (aiCfg) await api.updateAIConfig(aiCfg);
      if (reextract) {
        const res = await api.reextractAllResumes();
        setSavedMsg(`Configuration saved & ${res.updated} resume(s) re-extracted (${res.failed} failed).`);
      } else {
        setSavedMsg("Configuration saved.");
      }
    } catch (err: any) {
      setError(err.message);
    }
  }

  if (!weights || !aiCfg) return <LoadingState message="Loading AI & ranking configuration..." />;

  const detectedKeys = Object.entries(aiCfg.available_cloud_keys || {})
    .filter(([, present]) => Boolean(present))
    .map(([name]) => name.toUpperCase());

  return (
    <div className="space-y-6">
      <PageHeader title="AI & Ranking Configuration" subtitle="Configure ranking criteria weights, privacy opt-in, and chunking settings." />
      {error && <ErrorBanner message={error} />}
      {detectedKeys.length > 0 && !aiCfg.allow_cloud_llm && (
        <div className="rounded-lg border border-indigo-200 bg-indigo-50 px-4 py-2.5 text-xs text-indigo-900 dark:border-indigo-900 dark:bg-indigo-950/40 dark:text-indigo-200">
          API keys detected in <code>.env</code>: <strong>{detectedKeys.join(", ")}</strong>. Check{" "}
          <strong>Allow opt-in cloud LLM providers</strong> below and click <strong>Save & Re-extract Existing Resumes</strong> to parse all candidates using your configured LLM.
        </div>
      )}
      {savedMsg && <div className="rounded-lg bg-emerald-50 px-4 py-2 text-sm text-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-200">{savedMsg}</div>}

      <form onSubmit={(e) => saveAll(e, false)} className="grid gap-6 lg:grid-cols-2">
        <Card className="space-y-3">
          <h2 className="text-sm font-semibold">Ranking Criteria Weights</h2>
          {["skills", "experience", "projects", "domain", "certifications", "semantic_similarity"].map((key) => (
            <div key={key} className="flex items-center justify-between gap-4">
              <label className="text-sm capitalize text-slate-600 dark:text-slate-300">{key.replace("_", " ")}</label>
              <input
                type="number"
                step="0.05"
                min="0"
                value={weights[key]}
                onChange={(e) => setWeights({ ...weights, [key]: parseFloat(e.target.value) || 0 })}
                className="w-28 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
          ))}
        </Card>

        <Card className="space-y-3">
          <h2 className="text-sm font-semibold">Inference & Privacy Policy</h2>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={Boolean(aiCfg.allow_cloud_llm)}
              onChange={(e) => setAiCfg({ ...aiCfg, allow_cloud_llm: e.target.checked })}
            />
            Allow opt-in cloud LLM providers
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={Boolean(aiCfg.force_cpu)}
              onChange={(e) => setAiCfg({ ...aiCfg, force_cpu: e.target.checked })}
            />
            Force CPU-only execution
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={Boolean(aiCfg.reranker_enabled)}
              onChange={(e) => setAiCfg({ ...aiCfg, reranker_enabled: e.target.checked })}
            />
            Enable optional reranking
          </label>
          <div className="flex items-center justify-between gap-4">
            <span className="text-sm">LLM Provider</span>
            <select
              value={aiCfg.llm_provider}
              onChange={(e) => setAiCfg({ ...aiCfg, llm_provider: e.target.value })}
              className="w-44 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="auto">auto (best available)</option>
              <option value="gemini">gemini</option>
              <option value="anthropic">anthropic</option>
              <option value="openai">openai</option>
              <option value="ollama">ollama (local)</option>
              <option value="local_fallback">local_fallback (offline)</option>
            </select>
          </div>
          <div className="flex flex-col gap-2 pt-1">
            <Button type="submit" className="w-full">Save Configuration</Button>
            <Button type="button" variant="secondary" className="w-full" onClick={(e) => saveAll(e as any, true)}>
              Save &amp; Re-extract Existing Resumes
            </Button>
          </div>
        </Card>
      </form>
    </div>
  );
}

export function UsersManagementScreen() {
  const [users, setUsers] = useState<AuthUser[]>([]);
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<UserRole>("recruiter");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const res = await api.listUsers();
      setUsers(res.items);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    try {
      await api.createUser({ email, full_name: fullName, password, role });
      setEmail("");
      setFullName("");
      setPassword("");
      await load();
    } catch (err: any) {
      setError(err.message);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader title="Users & Permissions Management" subtitle="Role-based access control (admin, recruiter, reviewer, auditor)." />
      {error && <ErrorBanner message={error} />}

      <div className="grid gap-6 lg:grid-cols-3">
        <Card>
          <h2 className="mb-3 text-sm font-semibold">Add User</h2>
          <form onSubmit={handleCreate} className="space-y-3">
            <input type="text" required placeholder="Full name" value={fullName} onChange={(e) => setFullName(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800" />
            <input type="email" required placeholder="Email" value={email} onChange={(e) => setEmail(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800" />
            <input type="password" required minLength={6} placeholder="Password" value={password} onChange={(e) => setPassword(e.target.value)} className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800" />
            <select value={role} onChange={(e) => setRole(e.target.value as UserRole)} className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800">
              <option value="recruiter">Recruiter</option>
              <option value="reviewer">Reviewer</option>
              <option value="auditor">Auditor</option>
              <option value="admin">Admin</option>
            </select>
            <Button type="submit" className="w-full">Create User</Button>
          </form>
        </Card>

        <Card className="lg:col-span-2">
          {loading ? <LoadingState /> : (
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-800">
                <tr><th className="py-2">Name</th><th className="py-2">Email</th><th className="py-2">Role</th><th className="py-2">Status</th></tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {users.map((u) => (
                  <tr key={u.id}>
                    <td className="py-2 font-medium">{u.full_name}</td>
                    <td className="py-2 text-slate-500">{u.email}</td>
                    <td className="py-2">
                      <select
                        aria-label={`Role for ${u.email}`}
                        value={u.role}
                        onChange={async (e) => {
                          await api.updateUser(u.id, { role: e.target.value as UserRole });
                          await load();
                        }}
                        className="rounded border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
                      >
                        <option value="recruiter">recruiter</option>
                        <option value="reviewer">reviewer</option>
                        <option value="auditor">auditor</option>
                        <option value="admin">admin</option>
                      </select>
                    </td>
                    <td className="py-2">
                      <Button variant="ghost" onClick={async () => { await api.updateUser(u.id, { is_active: !u.is_active }); await load(); }}>
                        <Badge tone={u.is_active ? "success" : "danger"}>{u.is_active ? "Active" : "Disabled"}</Badge>
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      </div>
    </div>
  );
}

export function SystemMonitorScreen() {
  const [profile, setProfile] = useState<SystemProfileResponse | null>(null);
  const [error, setError] = useState("");

  async function load() {
    setError("");
    try {
      setProfile(await api.systemProfile());
    } catch (err: any) {
      setError(err.message);
    }
  }

  useEffect(() => {
    load();
  }, []);

  if (error) return <ErrorBanner message={error} onRetry={load} />;
  if (!profile) return <LoadingState message="Profiling hardware & OS resources..." />;

  const gb = (b: number) => `${(b / 1024 ** 3).toFixed(2)} GB`;

  return (
    <div className="space-y-6">
      <PageHeader
        title="System Resource Monitor"
        subtitle="Real-time OS, CPU, memory, disk, optional GPU, and adaptive concurrency status."
        actions={<Button variant="secondary" onClick={load}>Refresh</Button>}
      />
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile label="Operating System" value={profile.hardware.os.family} hint={`${profile.hardware.os.system} ${profile.hardware.os.release}`} />
        <StatTile label="CPU" value={`${profile.hardware.cpu.logical_cores} cores`} hint={profile.hardware.cpu.architecture} />
        <StatTile label="Memory Available" value={gb(profile.hardware.memory.available_bytes)} hint={`Total ${gb(profile.hardware.memory.total_bytes)}`} />
        <StatTile label="Execution Device" value={profile.resource_plan.execution_device.toUpperCase()} hint={profile.hardware.gpu.detection_note} />
      </div>
      <Card>
        <h2 className="mb-2 text-sm font-semibold">Resource Manager Allocation</h2>
        <div className="text-sm text-slate-600 dark:text-slate-300">
          Workers: <strong>{profile.resource_plan.worker_concurrency}</strong> • OCR Workers: <strong>{profile.resource_plan.ocr_concurrency}</strong> •
          Parse Batch: <strong>{profile.resource_plan.parse_batch_size}</strong> • Embed Batch: <strong>{profile.resource_plan.embedding_batch_size}</strong>
        </div>
        <div className="mt-2 text-xs text-slate-500">{profile.resource_plan.throttle_reasons.join(" | ")}</div>
      </Card>
    </div>
  );
}

export function AuditLogScreen() {
  const [logs, setLogs] = useState<any[]>([]);
  const [actionFilter, setActionFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const res = await api.auditLogs({ action: actionFilter });
      setLogs(res.items);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  return (
    <div className="space-y-6">
      <PageHeader title="Audit Log" subtitle="Immutable trail of logins, ingestion, searches, confirmations, and HR reviews." />
      {error && <ErrorBanner message={error} />}
      <Card>
        <div className="mb-4 flex gap-2">
          <input
            type="text"
            value={actionFilter}
            onChange={(e) => setActionFilter(e.target.value)}
            placeholder="Filter by action (e.g. rank_candidates, tool_executed)..."
            className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
          />
          <Button variant="secondary" onClick={load}>Filter</Button>
        </div>
        {loading ? <LoadingState /> : logs.length === 0 ? (
          <EmptyState title="No audit events" description="Actions performed in the platform will appear here." />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 uppercase text-slate-500 dark:border-slate-800">
                <tr><th className="py-2 pr-3">Time</th><th className="py-2 pr-3">Actor</th><th className="py-2 pr-3">Action</th><th className="py-2 pr-3">Resource</th><th className="py-2">Details</th></tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {logs.map((row) => (
                  <tr key={row.id}>
                    <td className="py-2 pr-3 whitespace-nowrap text-slate-400">{new Date(row.created_at).toLocaleString()}</td>
                    <td className="py-2 pr-3 font-medium">{row.actor}</td>
                    <td className="py-2 pr-3"><Badge tone="brand">{row.action}</Badge></td>
                    <td className="py-2 pr-3">{row.resource_type}</td>
                    <td className="py-2 font-mono text-[11px] text-slate-500">{JSON.stringify(row.details)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}

