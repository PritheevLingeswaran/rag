import { memo, useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { ArrowLeft, ChevronRight, Cpu, Database } from "lucide-react";
import { cn } from "@/lib/utils";
import { api } from "@/lib/api";
import { readUiFlag, switchUi } from "@/v2/flag";
import { UserMenu } from "@/components/auth/UserMenu";

interface ConfigStatus {
  llm_provider: string;
  llm_model: string;
  kg_embedding_provider: string;
  kg_embedding_model: string;
  kg_embedding_dimension: number;
  nexusrag_embedding_model: string;
  nexusrag_reranker_model: string;
}

interface TopBarProps {
  actions?: React.ReactNode;
  className?: string;
}

export const TopBar = memo(function TopBar({ actions, className }: TopBarProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const [config, setConfig] = useState<ConfigStatus | null>(null);

  useEffect(() => {
    api.get<ConfigStatus>("/config/status").then(setConfig).catch(() => {});
  }, []);

  const segments: { label: string; active: boolean }[] = [
    { label: "smart-rag", active: false },
  ];

  if (location.pathname === "/") {
    segments.push({ label: "Knowledge Bases", active: true });
  } else if (location.pathname.startsWith("/knowledge-bases/")) {
    segments.push({ label: "Workspace", active: true });
  } else if (location.pathname.startsWith("/admin")) {
    segments.push({ label: "Administration", active: true });
  }

  // Back to the same workspace in the new design. A browser that chose the
  // classic design has no new screens loaded, so it switches and reloads.
  const backToNew = () => {
    const ws = location.pathname.match(/^\/knowledge-bases\/(\d+)/)?.[1];
    if (readUiFlag()) navigate(ws ? `/w/${ws}` : "/");
    else switchUi(true);
  };

  return (
    <div
      className={cn(
        "h-12 flex items-center justify-between px-4 border-b border-border flex-shrink-0 bg-background",
        className
      )}
    >
      {/* Way back + breadcrumbs */}
      <div className="flex items-center gap-1.5 text-sm min-w-0">
        <button
          type="button"
          onClick={backToNew}
          aria-label="Back to new design"
          className="mr-2 inline-flex h-8 flex-shrink-0 items-center gap-1.5 rounded-full bg-primary px-3 text-xs font-medium text-primary-foreground transition-opacity hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back<span className="-ml-0.5 hidden sm:inline">to new design</span>
        </button>
        {segments.map((seg, i) => (
          <div key={i} className="flex items-center gap-1.5 min-w-0">
            {i > 0 && <ChevronRight className="w-3.5 h-3.5 text-muted-foreground flex-shrink-0" />}
            <span
              className={cn(
                "truncate",
                seg.active ? "font-medium text-foreground" : "text-muted-foreground"
              )}
            >
              {seg.label}
            </span>
          </div>
        ))}
      </div>

      {/* Right-side: model badges + actions */}
      <div className="flex items-center gap-2 flex-shrink-0">
        {config && (
          <div className="hidden md:flex items-center gap-1.5">
            <div
              className={cn(
                "flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium",
                config.llm_provider === "ollama"
                  ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                  : config.llm_provider === "anthropic"
                    ? "bg-orange-500/10 text-orange-600 dark:text-orange-400"
                    : "bg-blue-500/10 text-blue-600 dark:text-blue-400"
              )}
              title={`LLM: ${config.llm_provider} / ${config.llm_model}`}
            >
              <Cpu className="w-3 h-3" />
              <span>{config.llm_model}</span>
            </div>
            <div
              className="flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-purple-500/10 text-purple-600 dark:text-purple-400"
              title={`KG Embedding: ${config.kg_embedding_provider} / ${config.kg_embedding_model} (${config.kg_embedding_dimension}d)`}
            >
              <Database className="w-3 h-3" />
              <span>{config.kg_embedding_model}</span>
            </div>
          </div>
        )}
        {actions}
        <UserMenu />
      </div>
    </div>
  );
});
