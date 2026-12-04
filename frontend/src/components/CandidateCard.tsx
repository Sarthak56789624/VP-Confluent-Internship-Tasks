import { AlertTriangle, CheckCircle2, FileText, UserCheck } from "lucide-react";
import { RankedCandidate } from "../api/client";
import { Badge, Button, Card, ProgressBar } from "./ui";

export function CandidateCard({
  candidate,
  selectedForCompare,
  onToggleCompare,
  onViewProfile,
}: {
  candidate: RankedCandidate;
  selectedForCompare: boolean;
  onToggleCompare: (id: string) => void;
  onViewProfile: (id: string) => void;
}) {
  return (
    <Card className="transition hover:border-indigo-300 dark:hover:border-indigo-700">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-indigo-600 text-xs font-bold text-white">
              {candidate.rank}
            </span>
            <h3 className="text-base font-semibold text-slate-900 dark:text-white">
              {candidate.full_name || "Unnamed Candidate"}
            </h3>
            <Badge tone={candidate.mandatory_met ? "success" : "warning"}>
              {candidate.mandatory_met ? "Mandatory Met" : "Needs Clarification"}
            </Badge>
            <Badge tone="neutral">{candidate.total_full_time_years} yrs exp</Badge>
            <Badge tone="brand">{candidate.human_review_status.replace(/_/g, " ")}</Badge>
          </div>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">{candidate.explanation}</p>
        </div>

        <div className="text-right">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">Alignment Index</div>
          <div className="text-2xl font-bold text-indigo-600 dark:text-indigo-400">
            {candidate.relevance_index.toFixed(1)}
            <span className="text-xs font-normal text-slate-400">/100</span>
          </div>
        </div>
      </div>

      {/* Demonstrated vs Claimed Skills */}
      <div className="mt-4 flex flex-wrap gap-1.5">
        {candidate.demonstrated_skills_matched.map((sk) => (
          <Badge key={`d-${sk}`} tone="success">
            <CheckCircle2 className="h-3 w-3" /> {sk} (demonstrated)
          </Badge>
        ))}
        {candidate.claimed_skills_matched.map((sk) => (
          <Badge key={`c-${sk}`} tone="warning">
            {sk} (claimed only)
          </Badge>
        ))}
        {candidate.missing_skills.map((sk) => (
          <Badge key={`m-${sk}`} tone="danger">
            Missing: {sk}
          </Badge>
        ))}
      </div>

      {/* Score Breakdown */}
      <div className="mt-4 grid gap-2 sm:grid-cols-3">
        {candidate.score_breakdown.map((comp) => (
          <div key={comp.criterion} className="rounded-lg bg-slate-50 p-2.5 dark:bg-slate-800/60">
            <ProgressBar
              value={comp.raw_score * 100}
              label={`${comp.criterion.replace("_", " ")} (${comp.weighted_points.toFixed(1)} pts)`}
            />
          </div>
        ))}
      </div>

      {/* Evidence Quotes */}
      {candidate.evidence.length > 0 && (
        <div className="mt-4 space-y-1.5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
            Resume Evidence
          </div>
          {candidate.evidence.slice(0, 3).map((ev, idx) => (
            <div
              key={idx}
              className="flex items-start gap-2 rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2 text-xs text-slate-700 dark:border-slate-800 dark:bg-slate-800/40 dark:text-slate-300"
            >
              <FileText className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-500" />
              <div>
                <span>"{ev.quote}"</span>
                <span className="ml-2 text-slate-400">
                  {ev.page_number ? `Page ${ev.page_number}` : ""}
                  {ev.section ? ` • ${ev.section}` : ""}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Missing / Uncertain Flags */}
      {(candidate.uncertain_items.length > 0 || candidate.missing_information.length > 0) && (
        <div className="mt-3 flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <div>
            {candidate.uncertain_items.length > 0 && (
              <div>Uncertain: {candidate.uncertain_items.join("; ")}</div>
            )}
            {candidate.missing_information.length > 0 && (
              <div>Missing info: {candidate.missing_information.join(", ")}</div>
            )}
          </div>
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 dark:border-slate-800">
        <label className="inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-600 dark:text-slate-300">
          <input
            type="checkbox"
            checked={selectedForCompare}
            onChange={() => onToggleCompare(candidate.candidate_id)}
            className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
          />
          Select for comparison
        </label>
        <Button variant="secondary" onClick={() => onViewProfile(candidate.candidate_id)}>
          <UserCheck className="h-4 w-4" /> Open Profile & HR Review
        </Button>
      </div>
    </Card>
  );
}
