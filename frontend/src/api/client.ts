export type UserRole = "admin" | "recruiter" | "reviewer" | "auditor";

export interface AuthUser {
  id: string;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}

export interface RankedCandidate {
  rank: number;
  candidate_id: string;
  full_name: string | null;
  mandatory_met: boolean;
  failed_mandatory_reasons: string[];
  review_bucket: "recommended_for_review" | "needs_human_clarification";
  relevance_index: number;
  score_disclaimer: string;
  total_full_time_years: number;
  demonstrated_skills_matched: string[];
  claimed_skills_matched: string[];
  missing_skills: string[];
  missing_information: string[];
  uncertain_items: string[];
  score_breakdown: Array<{
    criterion: string;
    weight_applied: number;
    raw_score: number;
    weighted_points: number;
    reason: string;
  }>;
  evidence: Array<{
    quote: string;
    page_number?: number | null;
    section?: string | null;
    source?: string;
  }>;
  explanation: string;
  human_review_status: string;
}

export interface RankingResponse {
  query: string;
  score_disclaimer: string;
  recommended_for_review: RankedCandidate[];
  needs_human_clarification: RankedCandidate[];
  comparison: {
    candidates: RankedCandidate[];
    leaders_by_criterion: Record<string, string | null>;
    summary: string;
  } | null;
}

export interface SystemProfileResponse {
  hardware: {
    os: { family: string; system: string; release: string; python_version: string; distro?: string | null; in_container: boolean };
    cpu: { architecture: string; logical_cores: number; physical_cores?: number | null };
    memory: { total_bytes: number; available_bytes: number; used_percent: number };
    disk: { path: string; total_bytes: number; free_bytes: number };
    gpu: { available: boolean; runtime_available: boolean; vendor: string; backend: string; detection_note: string };
  };
  resource_plan: {
    execution_device: string;
    worker_concurrency: number;
    ocr_concurrency: number;
    parse_batch_size: number;
    embedding_batch_size: number;
    low_memory_mode: boolean;
    low_disk_mode: boolean;
    throttle_reasons: string[];
  };
  policy: {
    allow_cloud_llm: boolean;
    llm_provider: string;
    embedding_model: string;
    ocr_engine: string;
    force_cpu: boolean;
  };
}

const TOKEN_KEY = "resume_agent_jwt";

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

async function apiFetch<T>(url: string, options: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string> | undefined),
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const resp = await fetch(url, { ...options, headers });
  const text = await resp.text();
  let data: any = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!resp.ok) {
    throw new Error(data.detail || data.message || `Request failed (${resp.status})`);
  }
  return data as T;
}

export const api = {
  // Auth & Users
  authStatus: () => apiFetch<{ initialized: boolean; user_count: number }>("/api/v1/auth/status"),
  setupAdmin: (payload: { email: string; full_name: string; password: string }) =>
    apiFetch<{ access_token: string; user: AuthUser }>("/api/v1/auth/setup-admin", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  login: (payload: { email: string; password: string }) =>
    apiFetch<{ access_token: string; user: AuthUser }>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  me: () => apiFetch<{ user: AuthUser }>("/api/v1/auth/me"),
  listUsers: () => apiFetch<{ items: AuthUser[] }>("/api/v1/users"),
  createUser: (payload: { email: string; full_name: string; password: string; role: UserRole }) =>
    apiFetch<{ user: AuthUser }>("/api/v1/users", { method: "POST", body: JSON.stringify(payload) }),
  updateUser: (userId: string, payload: Partial<Pick<AuthUser, "role" | "is_active" | "full_name">>) =>
    apiFetch<{ user: AuthUser }>(`/api/v1/users/${userId}`, { method: "PATCH", body: JSON.stringify(payload) }),

  // Dashboard & System
  dashboardSummary: () =>
    apiFetch<{
      counts: Record<string, number>;
      recent_searches: Array<{ conversation_id: string; title: string; updated_at: string }>;
      recent_audits: Array<{ id: number; actor: string; action: string; resource_type: string; created_at: string }>;
    }>("/api/v1/dashboard/summary"),
  systemProfile: () => apiFetch<SystemProfileResponse>("/api/v1/system/profile"),
  getAIConfig: () => apiFetch<Record<string, any>>("/api/v1/system/ai-config"),
  updateAIConfig: (payload: Record<string, any>) =>
    apiFetch<Record<string, any>>("/api/v1/system/ai-config", { method: "PUT", body: JSON.stringify(payload) }),
  auditLogs: (params: { action?: string; actor?: string; limit?: number; offset?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.action) qs.set("action", params.action);
    if (params.actor) qs.set("actor", params.actor);
    qs.set("limit", String(params.limit ?? 50));
    qs.set("offset", String(params.offset ?? 0));
    return apiFetch<{ total: number; items: Array<any> }>(`/api/v1/audit-logs?${qs.toString()}`);
  },

  // Sources, Resumes & Ingestion
  listSources: () => apiFetch<{ items: Array<any> }>("/api/v1/sources"),
  createSource: (payload: { name: string; source_type: string; location_uri: string }) =>
    apiFetch<any>("/api/v1/sources", { method: "POST", body: JSON.stringify(payload) }),
  deleteSource: (sourceId: string) =>
    apiFetch<{ deleted: boolean; source_id: string }>(`/api/v1/sources/${sourceId}`, { method: "DELETE" }),
  listResumes: (search = "") => {
    const qs = search ? `?search=${encodeURIComponent(search)}` : "";
    return apiFetch<{ total: number; items: Array<any> }>(`/api/v1/resumes${qs}`);
  },
  deleteResume: (resumeId: string) =>
    apiFetch<{ deleted: boolean; resume_id: string }>(`/api/v1/resumes/${resumeId}`, { method: "DELETE" }),
  previewResume: (resumeId: string) => apiFetch<any>(`/api/v1/resumes/${resumeId}/preview`),
  uploadResume: (payload: { file_name: string; content_base64: string; source_name?: string }) =>
    apiFetch<any>("/api/v1/resumes/upload", { method: "POST", body: JSON.stringify(payload) }),
  reextractAllResumes: () =>
    apiFetch<{ updated: number; failed: number; errors: string[] }>("/api/v1/resumes/reextract-all", { method: "POST" }),
  listIngestionJobs: () => apiFetch<{ items: Array<any> }>("/api/v1/ingestion/jobs"),
  startIngestionJob: (sourceId: string, reprocessExisting = false) =>
    apiFetch<any>("/api/v1/ingestion/jobs", {
      method: "POST",
      body: JSON.stringify({ source_id: sourceId, reprocess_existing: reprocessExisting }),
    }),
  jobAction: (jobId: string, action: "pause" | "resume" | "retry") =>
    apiFetch<any>(`/api/v1/ingestion/jobs/${jobId}/${action}`, { method: "POST" }),

  // Candidates, Ranking & Reviews
  listCandidates: () => apiFetch<{ items: Array<any> }>("/api/v1/candidates"),
  getCandidate: (candidateId: string) => apiFetch<{ id: string; profile: any }>(`/api/v1/candidates/${candidateId}`),
  getWeights: () => apiFetch<{ weights: Record<string, number>; normalized: Record<string, number> }>("/api/v1/ranking/weights"),
  updateWeights: (weights: Record<string, number>) =>
    apiFetch<{ weights: Record<string, number>; normalized: Record<string, number> }>("/api/v1/ranking/weights", {
      method: "PUT",
      body: JSON.stringify(weights),
    }),
  rankCandidates: (payload: { query: string; include_comparison?: boolean; weights?: Record<string, number> }) =>
    apiFetch<RankingResponse>("/api/v1/ranking/rank", { method: "POST", body: JSON.stringify(payload) }),
  submitReview: (payload: { candidate_id: string; reviewer: string; decision: string; notes: string }) =>
    apiFetch<any>("/api/v1/ranking/reviews", { method: "POST", body: JSON.stringify(payload) }),
  getReviews: (candidateId: string) => apiFetch<{ reviews: Array<any> }>(`/api/v1/ranking/reviews/${candidateId}`),

  // Autonomous Agent & Conversations
  runAutonomousAgent: (payload: { query: string; conversation_id?: string; confirmed?: boolean }) =>
    apiFetch<any>("/api/v1/agent/autonomous", { method: "POST", body: JSON.stringify(payload) }),
  confirmAgentAction: (payload: { conversation_id: string; approved: boolean }) =>
    apiFetch<any>("/api/v1/agent/confirm", { method: "POST", body: JSON.stringify(payload) }),
  listConversations: () => apiFetch<{ items: Array<any> }>("/api/v1/agent/conversations"),
  getConversation: (conversationId: string) => apiFetch<any>(`/api/v1/agent/conversations/${conversationId}`),
  getAgentAudit: (conversationId: string) => apiFetch<any>(`/api/v1/agent/audit/${conversationId}`),
};
