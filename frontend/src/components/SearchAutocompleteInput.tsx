import React, { useEffect, useRef, useState } from "react";
import { Briefcase, Building2, Clock, Search, Sparkles, UserCheck } from "lucide-react";
import { api } from "../api/client";

export interface SearchSuggestionItem {
  text: string;
  label: string;
  category: string;
  subtitle?: string | null;
}

const CATEGORY_LABELS: Record<string, string> = {
  candidate: "Candidate",
  skill: "Skill",
  role: "Role",
  industry: "Industry",
  certification: "Cert",
  history: "Recent",
  spelling: "Correction",
  keyword: "Keyword",
};

function CategoryIcon({ category }: { category: string }) {
  if (category === "history") return <Clock className="h-4 w-4 shrink-0 text-slate-400" />;
  if (category === "candidate") return <UserCheck className="h-4 w-4 shrink-0 text-indigo-500" />;
  if (category === "spelling") return <Sparkles className="h-4 w-4 shrink-0 text-amber-500" />;
  if (category === "role") return <Briefcase className="h-4 w-4 shrink-0 text-slate-400" />;
  if (category === "industry") return <Building2 className="h-4 w-4 shrink-0 text-slate-400" />;
  return <Search className="h-4 w-4 shrink-0 text-slate-400" />;
}

function HighlightMatch({ text, query }: { text: string; query: string }) {
  const q = query.trim();
  if (!q) return <span>{text}</span>;
  const idx = text.toLowerCase().indexOf(q.toLowerCase());
  if (idx === -1) return <span>{text}</span>;
  const before = text.slice(0, idx);
  const match = text.slice(idx, idx + q.length);
  const after = text.slice(idx + q.length);
  return (
    <span>
      {before}
      <span className="font-semibold text-slate-950 dark:text-white">{match}</span>
      {after}
    </span>
  );
}

export function SearchAutocompleteInput({
  value,
  onChange,
  onSelectSuggestion,
  placeholder,
  ariaLabel,
  className = "",
  inputClassName = "",
  showLeadingIcon = false,
  dropdownPlacement = "bottom",
}: {
  value: string;
  onChange: (val: string) => void;
  onSelectSuggestion: (text: string) => void;
  placeholder: string;
  ariaLabel?: string;
  className?: string;
  inputClassName?: string;
  showLeadingIcon?: boolean;
  dropdownPlacement?: "bottom" | "top";
}) {
  const [suggestions, setSuggestions] = useState<SearchSuggestionItem[]>([]);
  const [open, setOpen] = useState(false);
  const [focused, setFocused] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const reqSeqRef = useRef(0);
  const wrapperRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!focused) return;
    const reqId = ++reqSeqRef.current;
    const timer = window.setTimeout(() => {
      api
        .suggestQueries(value, 8)
        .then((res) => {
          if (reqSeqRef.current !== reqId) return;
          setSuggestions(res.items || []);
          setActiveIndex(-1);
          if ((res.items || []).length > 0) {
            setOpen(true);
          } else {
            setOpen(false);
          }
        })
        .catch(() => {
          if (reqSeqRef.current === reqId) {
            setSuggestions([]);
            setOpen(false);
          }
        });
    }, 110);
    return () => window.clearTimeout(timer);
  }, [value, focused]);

  useEffect(() => {
    function handleOutsideClick(ev: MouseEvent) {
      if (wrapperRef.current && !wrapperRef.current.contains(ev.target as Node)) {
        setOpen(false);
        setFocused(false);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    return () => document.removeEventListener("mousedown", handleOutsideClick);
  }, []);

  function pickSuggestion(item: SearchSuggestionItem) {
    onChange(item.text);
    setOpen(false);
    setActiveIndex(-1);
    onSelectSuggestion(item.text);
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (!open || suggestions.length === 0) return;

    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIndex((prev) => (prev + 1) % suggestions.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIndex((prev) => (prev <= 0 ? suggestions.length - 1 : prev - 1));
    } else if (e.key === "Tab" && activeIndex >= 0 && suggestions[activeIndex]) {
      e.preventDefault();
      onChange(suggestions[activeIndex].text);
    } else if (e.key === "Enter" && activeIndex >= 0 && suggestions[activeIndex]) {
      e.preventDefault();
      pickSuggestion(suggestions[activeIndex]);
    } else if (e.key === "Escape") {
      setOpen(false);
      setActiveIndex(-1);
    }
  }

  return (
    <div ref={wrapperRef} className={`relative ${className}`}>
      {showLeadingIcon && (
        <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
      )}
      <input
        type="text"
        role="combobox"
        aria-expanded={open && suggestions.length > 0}
        aria-autocomplete="list"
        aria-label={ariaLabel || placeholder}
        value={value}
        onFocus={() => {
          setFocused(true);
          if (suggestions.length > 0) setOpen(true);
        }}
        onChange={(e) => {
          onChange(e.target.value);
          setFocused(true);
        }}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        className={`w-full rounded-lg border border-slate-300 bg-white py-2 pr-3.5 text-sm focus:border-indigo-500 focus:outline-none dark:border-slate-700 dark:bg-slate-800 ${
          showLeadingIcon ? "pl-9" : "pl-3.5"
        } ${inputClassName}`}
      />

      {open && suggestions.length > 0 && (
        <ul
          role="listbox"
          className={`absolute left-0 right-0 z-50 overflow-hidden rounded-xl border border-slate-200 bg-white py-1 shadow-xl dark:border-slate-700 dark:bg-slate-900 ${
            dropdownPlacement === "top" ? "bottom-full mb-1.5" : "top-full mt-1.5"
          }`}
        >
          {suggestions.map((item, idx) => {
            const isActive = idx === activeIndex;
            return (
              <li
                key={`${item.category}-${item.text}`}
                role="option"
                aria-selected={isActive}
                onMouseDown={(e) => {
                  e.preventDefault();
                  pickSuggestion(item);
                }}
                onMouseEnter={() => setActiveIndex(idx)}
                className={`flex cursor-pointer items-center justify-between gap-3 px-3.5 py-2 text-sm transition-colors ${
                  isActive
                    ? "bg-indigo-50 text-indigo-950 dark:bg-indigo-950/60 dark:text-indigo-100"
                    : "text-slate-700 hover:bg-slate-50 dark:text-slate-200 dark:hover:bg-slate-800/70"
                }`}
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  <CategoryIcon category={item.category} />
                  <div className="min-w-0 truncate">
                    <HighlightMatch text={item.text} query={value} />
                    {item.subtitle && (
                      <span className="ml-2 text-xs text-amber-600 dark:text-amber-400">
                        {item.subtitle}
                      </span>
                    )}
                  </div>
                </div>
                <span className="shrink-0 rounded-md bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                  {CATEGORY_LABELS[item.category] || item.category}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
