import {
  Activity,
  Bot,
  Cpu,
  FileSearch,
  FolderOpen,
  GitCompare,
  History,
  LayoutDashboard,
  ListChecks,
  LogOut,
  ShieldCheck,
  Sliders,
  UserCheck,
  Users,
  X,
} from "lucide-react";
import { AuthUser } from "../api/client";

export type ScreenId =
  | "dashboard"
  | "chat"
  | "results"
  | "profile"
  | "preview"
  | "compare"
  | "repository"
  | "ingestion"
  | "history"
  | "ai-config"
  | "users"
  | "system"
  | "audit";

const NAV_GROUPS: Array<{
  heading: string;
  items: Array<{ id: ScreenId; label: string; icon: any }>;
}> = [
  {
    heading: "Recruitment Workspace",
    items: [
      { id: "dashboard", label: "Main Dashboard", icon: LayoutDashboard },
      { id: "chat", label: "AI Conversational Search", icon: Bot },
      { id: "results", label: "Search Results", icon: ListChecks },
      { id: "compare", label: "Candidate Comparison", icon: GitCompare },
      { id: "history", label: "Search History", icon: History },
    ],
  },
  {
    heading: "Candidates & Resumes",
    items: [
      { id: "profile", label: "Candidate Profile", icon: UserCheck },
      { id: "preview", label: "Resume Preview", icon: FileSearch },
      { id: "repository", label: "Resume Repository", icon: FolderOpen },
      { id: "ingestion", label: "Ingestion Monitor", icon: Activity },
    ],
  },
  {
    heading: "Governance & System",
    items: [
      { id: "ai-config", label: "AI Configuration", icon: Sliders },
      { id: "users", label: "Users & Permissions", icon: Users },
      { id: "system", label: "System Resources", icon: Cpu },
      { id: "audit", label: "Audit Log", icon: ShieldCheck },
    ],
  },
];

export function Sidebar({
  activeScreen,
  onSelect,
  user,
  onLogout,
  mobileOpen,
  onCloseMobile,
}: {
  activeScreen: ScreenId;
  onSelect: (id: ScreenId) => void;
  user: AuthUser;
  onLogout: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-white px-3 py-4 dark:bg-slate-900">
      <div>
        <div className="mb-6 flex items-center justify-between px-2">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-sm font-bold text-white">
              AI
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900 dark:text-white">Resume Intel</div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">HR Research Agent</div>
            </div>
          </div>
          <button
            onClick={onCloseMobile}
            aria-label="Close navigation"
            className="rounded-lg p-1 text-slate-500 hover:bg-slate-100 lg:hidden dark:hover:bg-slate-800"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav aria-label="Primary navigation" className="space-y-5">
          {NAV_GROUPS.map((group) => (
            <div key={group.heading}>
              <div className="mb-1.5 px-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                {group.heading}
              </div>
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const isActive = activeScreen === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => {
                        onSelect(item.id);
                        onCloseMobile();
                      }}
                      className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm font-medium transition ${
                        isActive
                          ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                          : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
                      }`}
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      <span className="truncate">{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>
      </div>

      <div className="mt-6 border-t border-slate-200 pt-3 dark:border-slate-800">
        <div className="mb-2 px-2">
          <div className="truncate text-xs font-semibold text-slate-800 dark:text-slate-200">{user.full_name}</div>
          <div className="truncate text-[11px] text-slate-500 dark:text-slate-400">
            {user.email} • {user.role}
          </div>
        </div>
        <button
          onClick={onLogout}
          className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-sm font-medium text-rose-600 hover:bg-rose-50 dark:text-rose-400 dark:hover:bg-rose-950/40"
        >
          <LogOut className="h-4 w-4" /> Sign Out
        </button>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden w-64 shrink-0 border-r border-slate-200 lg:block dark:border-slate-800">
        {navContent}
      </aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-64 border-r border-slate-200 dark:border-slate-800">{navContent}</div>
          <div className="flex-1 bg-slate-950/50" onClick={onCloseMobile} />
        </div>
      )}
    </>
  );
}

