import React, { useEffect, useState } from "react";
import { FileUp, FolderPlus, Pause, Play, RefreshCw, RotateCcw, Trash2 } from "lucide-react";
import { api } from "../api/client";
import { Badge, Button, Card, EmptyState, ErrorBanner, LoadingState, PageHeader, ProgressBar } from "../components/ui";

export function ResumeRepositoryScreen({
  onPreviewResume,
  onOpenCandidate,
}: {
  onPreviewResume: (resumeId: string) => void;
  onOpenCandidate: (candidateId: string) => void;
}) {
  const [resumes, setResumes] = useState<any[]>([]);
  const [sources, setSources] = useState<any[]>([]);
  const [search, setSearch] = useState("");
  const [sourceName, setSourceName] = useState("");
  const [sourceType, setSourceType] = useState("local");
  const [locationUri, setLocationUri] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [info, setInfo] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const [r, s] = await Promise.all([api.listResumes(search), api.listSources()]);
      setResumes(r.items);
      setSources(s.items);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  async function handleAddSource(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const created = await api.createSource({ name: sourceName, source_type: sourceType, location_uri: locationUri });
      setInfo(`Added source "${created.name}".`);
      setSourceName("");
      setLocationUri("");
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleRunSource(sourceId: string, reprocess = false) {
    setBusy(true);
    setError("");
    try {
      const job = await api.startIngestionJob(sourceId, reprocess);
      const errNote = job.errors?.length ? ` | Errors: ${job.errors.join("; ")}` : "";
      setInfo(
        `Ingestion ${job.status}: ${job.processed_count}/${job.total_discovered} discovered (` +
          `${job.skipped_count ?? 0} skipped, ${job.failed_count} failed)${errNote}.`
      );
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleReextractAll() {
    setBusy(true);
    setError("");
    try {
      const res = await api.reextractAllResumes();
      setInfo(`Re-extracted ${res.updated} resume(s) (${res.failed} failed).`);
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleDeleteResume(resumeId: string, fileName: string) {
    setBusy(true);
    setError("");
    try {
      await api.deleteResume(resumeId);
      setInfo(`Removed "${fileName}" and its indexed records.`);
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleDeleteSource(sourceId: string, sourceNameVal: string) {
    setBusy(true);
    setError("");
    try {
      const res: any = await api.deleteSource(sourceId);
      setInfo(`Removed source "${sourceNameVal}" (${res.resumes_removed ?? 0} resume(s) removed).`);
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleUploadFiles(e: React.ChangeEvent<HTMLInputElement>) {
    const selected = Array.from(e.target.files || []).filter((f) =>
      /\.(pdf|docx|doc|rtf|txt|md)$/i.test(f.name)
    );
    if (selected.length === 0) return;
    setBusy(true);
    setError("");
    let okCount = 0;
    let errCount = 0;
    const errs: string[] = [];
    try {
      for (const file of selected) {
        try {
          const buf = await file.arrayBuffer();
          let binary = "";
          const bytes = new Uint8Array(buf);
          const chunk = 0x8000;
          for (let i = 0; i < bytes.length; i += chunk) {
            binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
          }
          const b64 = btoa(binary);
          await api.uploadResume({ file_name: file.name, content_base64: b64 });
          okCount += 1;
        } catch (fileErr: any) {
          errCount += 1;
          errs.push(`${file.name}: ${fileErr.message}`);
        }
      }
      setInfo(`Uploaded ${okCount}/${selected.length} file(s)${errCount ? ` (${errCount} failed: ${errs.join("; ")})` : "."}`);
      await load();
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Resume Repository"
        subtitle="Originals remain in source storage; upload files/folders or scan local, network, and Google Drive folders."
        actions={
          <div className="flex flex-wrap gap-2">
            <Button variant="secondary" onClick={handleReextractAll} disabled={busy}>
              <RefreshCw className="h-4 w-4" /> Re-extract All
            </Button>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
              <FolderPlus className="h-4 w-4" />
              <span>Upload Folder</span>
              <input
                type="file"
                // @ts-expect-error webkitdirectory supported in Chromium/Firefox/Edge
                webkitdirectory=""
                multiple
                className="hidden"
                onChange={handleUploadFiles}
                disabled={busy}
              />
            </label>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-indigo-700">
              <FileUp className="h-4 w-4" />
              <span>Upload Files</span>
              <input
                type="file"
                accept=".pdf,.docx,.doc,.rtf,.txt,.md"
                multiple
                className="hidden"
                onChange={handleUploadFiles}
                disabled={busy}
              />
            </label>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} />}
      {info && <div className="rounded-lg bg-emerald-50 px-4 py-2.5 text-sm text-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-200">{info}</div>}

      <div className="grid gap-6 lg:grid-cols-3">
        <Card>
          <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold">
            <FolderPlus className="h-4 w-4 text-indigo-600" /> Configure Storage Source
          </h2>
          <form onSubmit={handleAddSource} className="space-y-3">
            <input
              type="text"
              required
              placeholder="Source name (e.g. Engineering Local)"
              value={sourceName}
              onChange={(e) => setSourceName(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
            <select
              value={sourceType}
              onChange={(e) => setSourceType(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="local">Local Folder</option>
              <option value="network">Network Share</option>
              <option value="gdrive">Google Drive</option>
            </select>
            <input
              type="text"
              required
              placeholder="Folder path or Drive Folder ID"
              value={locationUri}
              onChange={(e) => setLocationUri(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
            <Button type="submit" disabled={busy} className="w-full">Save Storage Source</Button>
          </form>

          {sources.length > 0 && (
            <div className="mt-4 space-y-2 border-t border-slate-200 pt-3 dark:border-slate-800">
              {sources.map((src) => (
                <div key={src.id} className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 p-2 text-xs dark:bg-slate-800/60">
                  <div className="min-w-0">
                    <div className="truncate font-semibold">{src.name}</div>
                    <div className="truncate text-slate-500">{src.source_type}: {src.location_uri}</div>
                  </div>
                  <div className="flex shrink-0 gap-1">
                    <Button variant="secondary" onClick={() => handleRunSource(src.id, false)} disabled={busy}>Ingest</Button>
                    <Button variant="ghost" onClick={() => handleRunSource(src.id, true)} disabled={busy}>Re-scan</Button>
                    <Button variant="ghost" onClick={() => handleDeleteSource(src.id, src.name)} disabled={busy} aria-label={`Remove ${src.name}`}>
                      <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card className="lg:col-span-2">
          <div className="mb-4 flex flex-wrap gap-2">
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter by file name or path..."
              className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
            <Button variant="secondary" onClick={load}>Filter</Button>
          </div>

          {loading ? (
            <LoadingState message="Loading resumes..." />
          ) : resumes.length === 0 ? (
            <EmptyState title="No resumes indexed yet" description="Upload a resume file or ingest a configured folder." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">File Name</th>
                    <th className="py-2 pr-3">Candidate</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {resumes.map((r) => (
                    <tr key={r.id}>
                      <td className="py-2.5 pr-3 font-medium">{r.file_name}</td>
                      <td className="py-2.5 pr-3 text-slate-600 dark:text-slate-300">
                        {r.candidate_name || "Unassigned"}
                        {r.total_full_time_years != null && ` (${r.total_full_time_years} yrs)`}
                      </td>
                      <td className="py-2.5 pr-3"><Badge tone="success">{r.status}</Badge></td>
                      <td className="py-2.5 text-right space-x-1">
                        <Button variant="ghost" onClick={() => onPreviewResume(r.id)}>Preview</Button>
                        {r.candidate_id && (
                          <Button variant="secondary" onClick={() => onOpenCandidate(r.candidate_id)}>Profile</Button>
                        )}
                        <Button variant="ghost" onClick={() => handleDeleteResume(r.id, r.file_name)} disabled={busy} aria-label={`Remove ${r.file_name}`}>
                          <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}

export function IngestionMonitorScreen() {
  const [jobs, setJobs] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const data = await api.listIngestionJobs();
      setJobs(data.items);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  async function act(jobId: string, action: "pause" | "resume" | "retry") {
    try {
      await api.jobAction(jobId, action);
      await load();
    } catch (err: any) {
      setError(err.message);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Resume Ingestion Monitor"
        subtitle="Track ingestion progress, failures, pause/resume controls, and retries."
        actions={<Button variant="secondary" onClick={load}><RefreshCw className="h-4 w-4" /> Refresh</Button>}
      />

      {error && <ErrorBanner message={error} onRetry={load} />}
      {loading ? (
        <LoadingState message="Loading ingestion jobs..." />
      ) : jobs.length === 0 ? (
        <EmptyState title="No ingestion jobs yet" description="Upload a resume or trigger folder ingestion in Resume Repository." />
      ) : (
        <div className="space-y-4">
          {jobs.map((job) => {
            const pct = job.total_discovered > 0 ? (job.processed_count / job.total_discovered) * 100 : 100;
            return (
              <Card key={job.id}>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-slate-900 dark:text-white">{job.source_name}</span>
                      <Badge tone={job.status === "completed" ? "success" : job.status === "failed" ? "danger" : "warning"}>
                        {job.status}
                      </Badge>
                    </div>
                    <div className="mt-1 text-xs text-slate-500">
                      Job {job.id} • Discovered: {job.total_discovered} • Processed: {job.processed_count} • Failed: {job.failed_count}
                    </div>
                  </div>
                  <div className="flex gap-2">
                    <Button variant="secondary" onClick={() => act(job.id, "pause")}><Pause className="h-3.5 w-3.5" /> Pause</Button>
                    <Button variant="secondary" onClick={() => act(job.id, "resume")}><Play className="h-3.5 w-3.5" /> Resume</Button>
                    <Button variant="secondary" onClick={() => act(job.id, "retry")}><RotateCcw className="h-3.5 w-3.5" /> Retry</Button>
                  </div>
                </div>
                <div className="mt-3">
                  <ProgressBar value={pct} label="Ingestion Completion" />
                </div>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}

