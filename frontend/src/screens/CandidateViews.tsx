import React, { useEffect, useState } from "react";
import { FileText, UserCheck } from "lucide-react";
import { api } from "../api/client";
import { Badge, Button, Card, EmptyState, ErrorBanner, LoadingState, PageHeader } from "../components/ui";

export function CandidateProfileScreen({
  candidateId,
  reviewerEmail,
  onSelectCandidate,
  onPreviewResume,
}: {
  candidateId: string;
  reviewerEmail: string;
  onSelectCandidate: (id: string) => void;
  onPreviewResume: (resumeId: string) => void;
}) {
  const [candidates, setCandidates] = useState<any[]>([]);
  const [detail, setDetail] = useState<any>(null);
  const [reviews, setReviews] = useState<any[]>([]);
  const [decision, setDecision] = useState("shortlisted");
  const [notes, setNotes] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    api.listCandidates().then((r) => {
      setCandidates(r.items);
      if (!candidateId && r.items[0]?.id) {
        onSelectCandidate(r.items[0].id);
      }
    }).catch(() => {});
  }, []);

  async function loadDetail(id: string) {
    if (!id) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const [c, rv] = await Promise.all([api.getCandidate(id), api.getReviews(id)]);
      setDetail(c.profile);
      setReviews(rv.reviews);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadDetail(candidateId);
  }, [candidateId]);

  async function submitReview(e: React.FormEvent) {
    e.preventDefault();
    if (!candidateId) return;
    try {
      await api.submitReview({ candidate_id: candidateId, reviewer: reviewerEmail, decision, notes });
      setNotes("");
      await loadDetail(candidateId);
    } catch (err: any) {
      setError(err.message);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Candidate Profile & Human Review"
        subtitle="Structured extraction record with deterministic tenure, gaps, evidence, and human hiring workflow."
        actions={
          candidates.length > 0 && (
            <select
              aria-label="Select candidate"
              value={candidateId}
              onChange={(e) => onSelectCandidate(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              {candidates.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.full_name || c.id} ({c.total_full_time_years} yrs)
                </option>
              ))}
            </select>
          )
        }
      />

      {error && <ErrorBanner message={error} />}
      {loading ? (
        <LoadingState message="Loading candidate profile..." />
      ) : !detail ? (
        <EmptyState title="No candidate selected" description="Ingest or extract a resume first to inspect candidate details." />
      ) : (
        <div className="grid gap-6 lg:grid-cols-3">
          <div className="space-y-6 lg:col-span-2">
            <Card>
              <h2 className="text-xl font-bold text-slate-900 dark:text-white">
                {detail.contact?.full_name || "Unnamed Candidate"}
              </h2>
              <div className="mt-1 text-sm text-slate-500">
                {[detail.contact?.location, detail.contact?.email, detail.contact?.phone].filter(Boolean).join(" • ") || "Contact details missing"}
              </div>
              {detail.contact?.links?.length > 0 && (
                <div className="mt-2 flex flex-wrap gap-2 text-xs">
                  {detail.contact.links.map((lnk: string, i: number) => (
                    <span key={i} className="rounded bg-slate-100 px-2 py-0.5 text-indigo-600 dark:bg-slate-800 dark:text-indigo-400">
                      {lnk}
                    </span>
                  ))}
                </div>
              )}
              <div className="mt-3 flex flex-wrap gap-2">
                <Badge tone="brand">{detail.experience_summary?.total_full_time_years ?? 0} yrs full-time</Badge>
                {detail.experience_summary?.total_internship_years > 0 && (
                  <Badge tone="neutral">{detail.experience_summary.total_internship_years} yrs internship</Badge>
                )}
                {detail.experience_summary?.overlapping_periods?.length > 0 && (
                  <Badge tone="warning">{detail.experience_summary.overlapping_periods.length} overlap(s) deduplicated</Badge>
                )}
                {detail.experience_summary?.employment_gaps?.length > 0 && (
                  <Badge tone="neutral">{detail.experience_summary.employment_gaps.length} employment gap(s)</Badge>
                )}
              </div>
            </Card>

            <Card>
              <h3 className="mb-3 text-sm font-semibold">Skills (Demonstrated vs Claimed)</h3>
              {(detail.skills || []).length === 0 ? (
                <div className="text-xs text-slate-500">No structured skills extracted yet.</div>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {(detail.skills || []).map((s: any, idx: number) => (
                    <Badge key={idx} tone={s.competency_type === "demonstrated" ? "success" : "warning"}>
                      {s.name} ({s.competency_type})
                    </Badge>
                  ))}
                </div>
              )}
            </Card>

            <Card>
              <h3 className="mb-3 text-sm font-semibold">Employment History</h3>
              {(detail.experience || []).length === 0 ? (
                <div className="text-xs text-slate-500">No employment entries extracted.</div>
              ) : (
                <div className="space-y-3">
                  {(detail.experience || []).map((exp: any, idx: number) => (
                    <div key={idx} className="rounded-lg border border-slate-100 p-3 dark:border-slate-800">
                      <div className="flex flex-wrap justify-between gap-2">
                        <div className="text-sm font-semibold">
                          {exp.job_title || "Role"} — {exp.company || "Organization"}
                          {exp.industry && <span className="ml-2 text-xs font-normal text-slate-500">({exp.industry})</span>}
                        </div>
                        <div className="text-xs text-slate-500">
                          {exp.start_ym || exp.start_date_raw || "?"} → {exp.is_current ? "Present" : exp.end_ym || exp.end_date_raw || "?"}
                          {exp.missing_dates && " (missing dates)"}
                        </div>
                      </div>
                      {exp.responsibilities?.length > 0 && (
                        <ul className="mt-2 list-disc pl-5 text-xs text-slate-600 dark:text-slate-300">
                          {exp.responsibilities.map((r: string, i: number) => <li key={i}>{r}</li>)}
                        </ul>
                      )}
                      {exp.tools_used?.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1">
                          {exp.tools_used.map((t: string, i: number) => <Badge key={i} tone="neutral">{t}</Badge>)}
                        </div>
                      )}
                      {exp.evidence?.[0]?.quote && (
                        <div className="mt-2 text-[11px] italic text-slate-500">
                          Evidence (p.{exp.evidence[0].page_number ?? 1}): "{exp.evidence[0].quote}"
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </Card>

            <div className="grid gap-6 md:grid-cols-2">
              <Card>
                <h3 className="mb-3 text-sm font-semibold">Education</h3>
                {(detail.education || []).length === 0 ? (
                  <div className="text-xs text-slate-500">No education entries extracted.</div>
                ) : (
                  <div className="space-y-2 text-xs">
                    {detail.education.map((ed: any, i: number) => (
                      <div key={i} className="rounded border border-slate-100 p-2 dark:border-slate-800">
                        <div className="font-semibold">{[ed.degree, ed.field_of_study].filter(Boolean).join(" — ") || "Degree"}</div>
                        <div className="text-slate-500">
                          {[ed.institution, ed.graduation_year, ed.grade].filter(Boolean).join(" • ") || "Verified in resume"}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </Card>

              <Card>
                <h3 className="mb-3 text-sm font-semibold">Certifications</h3>
                {(detail.certifications || []).length === 0 ? (
                  <div className="text-xs text-slate-500">No certifications extracted.</div>
                ) : (
                  <div className="flex flex-wrap gap-1.5">
                    {detail.certifications.map((cert: any, i: number) => (
                      <Badge key={i} tone="brand">
                        {cert.name}{cert.year ? ` (${cert.year})` : ""}
                      </Badge>
                    ))}
                  </div>
                )}
              </Card>
            </div>

            {(detail.projects?.length > 0 || detail.industries?.length > 0 || detail.leadership_experience?.length > 0 || detail.cloud_and_deployment?.length > 0 || detail.achievements?.length > 0) && (
              <Card className="space-y-4">
                {detail.projects?.length > 0 && (
                  <div>
                    <h3 className="mb-2 text-sm font-semibold">Projects</h3>
                    <div className="space-y-2 text-xs">
                      {detail.projects.map((p: any, i: number) => (
                        <div key={i} className="rounded border border-slate-100 p-2.5 dark:border-slate-800">
                          <div className="font-semibold">{p.name}{p.role ? ` (${p.role})` : ""}</div>
                          {p.description && <p className="mt-1 text-slate-600 dark:text-slate-300">{p.description}</p>}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                {detail.industries?.length > 0 && (
                  <div>
                    <h3 className="mb-1.5 text-sm font-semibold">Industries</h3>
                    <div className="flex flex-wrap gap-1.5">
                      {detail.industries.map((ind: any, i: number) => <Badge key={i} tone="neutral">{ind.value}</Badge>)}
                    </div>
                  </div>
                )}
                {detail.leadership_experience?.length > 0 && (
                  <div>
                    <h3 className="mb-1.5 text-sm font-semibold">Leadership & Management</h3>
                    <ul className="list-disc pl-5 text-xs text-slate-600 dark:text-slate-300">
                      {detail.leadership_experience.map((ld: any, i: number) => (
                        <li key={i}>{ld.scope}{ld.team_size ? ` (Team size: ${ld.team_size})` : ""}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {detail.cloud_and_deployment?.length > 0 && (
                  <div>
                    <h3 className="mb-1.5 text-sm font-semibold">Cloud & Deployment</h3>
                    <div className="flex flex-wrap gap-1.5">
                      {detail.cloud_and_deployment.map((cl: any, i: number) => (
                        <Badge key={i} tone="brand">{cl.platform}: {(cl.services_and_tools || []).join(", ")}</Badge>
                      ))}
                    </div>
                  </div>
                )}
                {detail.achievements?.length > 0 && (
                  <div>
                    <h3 className="mb-1.5 text-sm font-semibold">Key Achievements & Notes</h3>
                    <ul className="list-disc pl-5 text-xs text-slate-600 dark:text-slate-300">
                      {detail.achievements.map((a: any, i: number) => <li key={i}>{a.value}</li>)}
                    </ul>
                  </div>
                )}
              </Card>
            )}
          </div>

          <div className="space-y-6">
            <Card>
              <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold">
                <UserCheck className="h-4 w-4 text-indigo-600" /> Human HR Review
              </h3>
              <form onSubmit={submitReview} className="space-y-3">
                <select
                  value={decision}
                  onChange={(e) => setDecision(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
                >
                  <option value="shortlisted">Shortlisted</option>
                  <option value="interviewed">Interviewed</option>
                  <option value="hold">Hold</option>
                  <option value="pending_review">Pending Review</option>
                  <option value="declined_by_hr">Declined by HR</option>
                </select>
                <textarea
                  rows={3}
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="HR reviewer notes..."
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
                />
                <Button type="submit" className="w-full">Save HR Decision</Button>
              </form>
              {reviews.length > 0 && (
                <div className="mt-4 space-y-2 border-t border-slate-200 pt-3 dark:border-slate-800">
                  {reviews.map((rv) => (
                    <div key={rv.id} className="text-xs">
                      <Badge tone="brand">{rv.decision}</Badge> by <strong>{rv.reviewer}</strong>
                      {rv.notes && <p className="mt-1 text-slate-600 dark:text-slate-300">{rv.notes}</p>}
                    </div>
                  ))}
                </div>
              )}
            </Card>

            <Card>
              <h3 className="mb-2 text-sm font-semibold">Uncertain & Missing Info</h3>
              <div className="space-y-1 text-xs text-amber-700 dark:text-amber-300">
                {(detail.missing_information || []).map((m: string, i: number) => <div key={i}>Missing: {m}</div>)}
                {(detail.uncertain_items || []).map((u: any, i: number) => <div key={i}>Uncertain: {u.reason}</div>)}
                {!detail.missing_information?.length && !detail.uncertain_items?.length && (
                  <div className="text-slate-500">No missing or uncertain flags.</div>
                )}
              </div>
              {candidates.find((c) => c.id === candidateId)?.resume_id && (
                <Button
                  variant="secondary"
                  className="mt-3 w-full"
                  onClick={() => onPreviewResume(candidates.find((c) => c.id === candidateId).resume_id)}
                >
                  <FileText className="h-4 w-4" /> Open Resume Preview
                </Button>
              )}
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}

export function ResumePreviewScreen({
  resumeId,
  onSelectResume,
}: {
  resumeId: string;
  onSelectResume: (id: string) => void;
}) {
  const [resumes, setResumes] = useState<any[]>([]);
  const [preview, setPreview] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    api.listResumes().then((r) => {
      setResumes(r.items);
      if (!resumeId && r.items[0]?.id) {
        onSelectResume(r.items[0].id);
      }
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (!resumeId) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError("");
    api
      .previewResume(resumeId)
      .then(setPreview)
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [resumeId]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Resume Preview"
        subtitle="Inspect extracted page-by-page text and indexed RAG chunks."
        actions={
          resumes.length > 0 && (
            <select
              aria-label="Select resume"
              value={resumeId}
              onChange={(e) => onSelectResume(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              {resumes.map((r) => (
                <option key={r.id} value={r.id}>{r.file_name}</option>
              ))}
            </select>
          )
        }
      />
      {error && <ErrorBanner message={error} />}
      {loading ? (
        <LoadingState message="Loading resume preview..." />
      ) : !preview ? (
        <EmptyState title="No resume selected" description="Upload or ingest a resume in Resume Repository." />
      ) : (
        <div className="space-y-4">
          <Card>
            <div className="text-sm font-semibold">{preview.resume.file_name}</div>
            <div className="text-xs text-slate-500">
              MIME: {preview.resume.mime_type} • SHA-256: {preview.resume.file_hash}
            </div>
          </Card>
          {(preview.pages || []).map((p: any) => (
            <Card key={p.page_number}>
              <div className="mb-2 text-xs font-semibold uppercase text-indigo-600">Page {p.page_number}</div>
              <pre className="whitespace-pre-wrap font-sans text-sm text-slate-700 dark:text-slate-300">{p.text}</pre>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}

export function CandidateComparisonScreen({ candidateIds }: { candidateIds: string[] }) {
  const [comparison, setComparison] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (candidateIds.length < 2) return;
    setLoading(true);
    setError("");
    Promise.all(candidateIds.slice(0, 5).map((id) => api.getCandidate(id)))
      .then((results) => setComparison(results))
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [candidateIds]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Candidate Comparison"
        subtitle="Side-by-side structured comparison across skills, experience, certifications, and missing information."
      />
      {error && <ErrorBanner message={error} />}
      {loading ? (
        <LoadingState message="Loading candidate comparison..." />
      ) : comparison.length < 2 ? (
        <EmptyState
          title="Select at least 2 candidates"
          description="Use the checkboxes in Candidate Search Results to select 2–5 candidates for side-by-side comparison."
        />
      ) : (
        <Card className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="py-2 pr-4 text-xs uppercase text-slate-500">Dimension</th>
                {comparison.map((c) => (
                  <th key={c.id} className="py-2 pr-4 font-semibold">
                    {c.profile.contact?.full_name || c.id}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              <tr>
                <td className="py-3 pr-4 font-medium text-slate-500">Full-Time Tenure</td>
                {comparison.map((c) => (
                  <td key={c.id} className="py-3 pr-4">{c.profile.experience_summary?.total_full_time_years ?? 0} yrs</td>
                ))}
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium text-slate-500">Demonstrated Skills</td>
                {comparison.map((c) => (
                  <td key={c.id} className="py-3 pr-4">
                    {(c.profile.skills || []).filter((s: any) => s.competency_type === "demonstrated").map((s: any) => s.name).join(", ") || "—"}
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium text-slate-500">Claimed Skills</td>
                {comparison.map((c) => (
                  <td key={c.id} className="py-3 pr-4">
                    {(c.profile.skills || []).filter((s: any) => s.competency_type === "claimed").map((s: any) => s.name).join(", ") || "—"}
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium text-slate-500">Certifications</td>
                {comparison.map((c) => (
                  <td key={c.id} className="py-3 pr-4">
                    {(c.profile.certifications || []).map((cert: any) => cert.name).join(", ") || "—"}
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-3 pr-4 font-medium text-slate-500">Missing Info</td>
                {comparison.map((c) => (
                  <td key={c.id} className="py-3 pr-4 text-xs text-amber-600 dark:text-amber-400">
                    {(c.profile.missing_information || []).join(", ") || "None"}
                  </td>
                ))}
              </tr>
            </tbody>
          </table>
        </Card>
      )}
    </div>
  );
}

