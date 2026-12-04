import { useEffect, useState } from "react";
import { Menu, Moon, Sun } from "lucide-react";
import { api, AuthUser, getStoredToken, setStoredToken } from "./api/client";
import { ScreenId, Sidebar } from "./components/Sidebar";
import { LoadingState } from "./components/ui";
import {
  AIConfigurationScreen,
  AuditLogScreen,
  SearchHistoryScreen,
  SystemMonitorScreen,
  UsersManagementScreen,
} from "./screens/AdminScreens";
import {
  CandidateComparisonScreen,
  CandidateProfileScreen,
  ResumePreviewScreen,
} from "./screens/CandidateViews";
import { DashboardScreen } from "./screens/DashboardScreen";
import { LoginScreen } from "./screens/LoginScreen";
import {
  IngestionMonitorScreen,
  ResumeRepositoryScreen,
} from "./screens/RepositoryAndIngestion";
import {
  AIConversationalSearchScreen,
  CandidateSearchResultsScreen,
} from "./screens/SearchAndResults";

export default function App() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [screen, setScreen] = useState<ScreenId>("dashboard");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [darkMode, setDarkMode] = useState(() => localStorage.getItem("theme") === "dark");

  // Cross-screen shared state
  const [activeQuery, setActiveQuery] = useState("");
  const [conversationId, setConversationId] = useState<string | undefined>(undefined);
  const [selectedCandidateId, setSelectedCandidateId] = useState("");
  const [selectedResumeId, setSelectedResumeId] = useState("");
  const [compareIds, setCompareIds] = useState<string[]>([]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    localStorage.setItem("theme", darkMode ? "dark" : "light");
  }, [darkMode]);

  useEffect(() => {
    const tok = getStoredToken();
    if (!tok) {
      setCheckingAuth(false);
      return;
    }
    api
      .me()
      .then((res) => setUser(res.user))
      .catch(() => setStoredToken(null))
      .finally(() => setCheckingAuth(false));
  }, []);

  if (checkingAuth) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <LoadingState message="Restoring session..." />
      </div>
    );
  }

  if (!user) {
    return <LoginScreen onAuthenticated={(u) => setUser(u)} />;
  }

  function toggleCompare(id: string) {
    setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id].slice(0, 5)));
  }

  function openProfile(cid: string) {
    setSelectedCandidateId(cid);
    setScreen("profile");
  }

  function openPreview(rid: string) {
    setSelectedResumeId(rid);
    setScreen("preview");
  }

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <Sidebar
        activeScreen={screen}
        onSelect={setScreen}
        user={user}
        onLogout={() => {
          setStoredToken(null);
          setUser(null);
        }}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200 bg-white/90 px-4 py-3 backdrop-blur dark:border-slate-800 dark:bg-slate-900/90">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
              className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-semibold text-slate-700 dark:text-slate-200">
              AI Resume Intelligence Agent
            </span>
          </div>
          <button
            onClick={() => setDarkMode((d) => !d)}
            aria-label="Toggle theme"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            {darkMode ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            <span>{darkMode ? "Light" : "Dark"}</span>
          </button>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 p-4 sm:p-6">
          {screen === "dashboard" && (
            <DashboardScreen
              onQuickSearch={(q) => {
                setActiveQuery(q);
                setScreen("results");
              }}
              onNavigate={setScreen}
              onOpenConversation={(cid) => {
                setConversationId(cid);
                setScreen("chat");
              }}
            />
          )}
          {screen === "chat" && (
            <AIConversationalSearchScreen
              conversationId={conversationId}
              onConversationIdChange={(id) => setConversationId(id || undefined)}
              onResultsReady={(q) => setActiveQuery(q)}
              onViewProfile={openProfile}
            />
          )}
          {screen === "results" && (
            <CandidateSearchResultsScreen
              initialQuery={activeQuery}
              compareIds={compareIds}
              onToggleCompare={toggleCompare}
              onViewProfile={openProfile}
              onOpenCompare={() => setScreen("compare")}
            />
          )}
          {screen === "profile" && (
            <CandidateProfileScreen
              candidateId={selectedCandidateId}
              reviewerEmail={user.email}
              onSelectCandidate={setSelectedCandidateId}
              onPreviewResume={openPreview}
            />
          )}
          {screen === "preview" && (
            <ResumePreviewScreen resumeId={selectedResumeId} onSelectResume={setSelectedResumeId} />
          )}
          {screen === "compare" && <CandidateComparisonScreen candidateIds={compareIds} />}
          {screen === "repository" && (
            <ResumeRepositoryScreen onPreviewResume={openPreview} onOpenCandidate={openProfile} />
          )}
          {screen === "ingestion" && <IngestionMonitorScreen />}
          {screen === "history" && (
            <SearchHistoryScreen
              onOpenConversation={(cid) => {
                setConversationId(cid);
                setScreen("chat");
              }}
            />
          )}
          {screen === "ai-config" && <AIConfigurationScreen />}
          {screen === "users" && <UsersManagementScreen />}
          {screen === "system" && <SystemMonitorScreen />}
          {screen === "audit" && <AuditLogScreen />}
        </main>
      </div>
    </div>
  );
}
