import React, { useEffect, useState } from "react";
import { Shield } from "lucide-react";
import { api, AuthUser, setStoredToken } from "../api/client";
import { Button, Card, ErrorBanner, LoadingState } from "../components/ui";

export function LoginScreen({ onAuthenticated }: { onAuthenticated: (user: AuthUser) => void }) {
  const [initialized, setInitialized] = useState<boolean | null>(null);
  const [ephemeralDbWarning, setEphemeralDbWarning] = useState(false);
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .authStatus()
      .then((res) => setInitialized(res.initialized))
      .catch((err: Error) => {
        setError(err.message);
        setInitialized(true);
      });
    if (window.location.hostname.endsWith(".vercel.app")) {
      fetch("/health/ready")
        .then((r) => (r.ok ? r.json() : null))
        .then((h) => {
          if (h?.database?.detail === "sqlite") {
            setEphemeralDbWarning(true);
          }
        })
        .catch(() => {});
    }
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const resp = initialized
        ? await api.login({ email, password })
        : await api.setupAdmin({ email, full_name: fullName, password });
      setStoredToken(resp.access_token);
      onAuthenticated(resp.user);
    } catch (err: any) {
      setError(err.message || "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  if (initialized === null) {
    return (
      <div className="flex min-h-screen items-center justify-center p-4">
        <LoadingState message="Checking authentication status..." />
      </div>
    );
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-slate-50 p-4 dark:bg-slate-950">
      <Card className="w-full max-w-md p-7">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 text-white">
            <Shield className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-900 dark:text-white">AI Resume Intelligence</h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {initialized ? "Sign in to your HR workspace" : "Create your initial administrator account"}
            </p>
          </div>
        </div>

        {error && <div className="mb-4"><ErrorBanner message={error} /></div>}

        {ephemeralDbWarning && (
          <div className="mb-4 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/40 dark:text-amber-200">
            <strong>Persistent Database Required on Vercel:</strong> Currently running on ephemeral SQLite, so accounts and uploads do not persist across serverless requests. Connect a free <strong>Neon Postgres</strong> database in Vercel Marketplace (<code>POSTGRES_URL</code> / <code>DATABASE_URL</code>) and redeploy.
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          {!initialized && (
            <div>
              <label htmlFor="full-name" className="mb-1 block text-xs font-semibold text-slate-600 dark:text-slate-300">
                Full Name
              </label>
              <input
                id="full-name"
                type="text"
                required
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Jane Recruiter"
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
              />
            </div>
          )}

          <div>
            <label htmlFor="email" className="mb-1 block text-xs font-semibold text-slate-600 dark:text-slate-300">
              Work Email
            </label>
            <input
              id="email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="hr@company.com"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>

          <div>
            <label htmlFor="password" className="mb-1 block text-xs font-semibold text-slate-600 dark:text-slate-300">
              Password
            </label>
            <input
              id="password"
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 6 characters"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            />
          </div>

          <Button type="submit" disabled={loading} className="w-full">
            {loading ? "Authenticating..." : initialized ? "Sign In" : "Create Admin & Continue"}
          </Button>
        </form>
      </Card>
    </div>
  );
}

