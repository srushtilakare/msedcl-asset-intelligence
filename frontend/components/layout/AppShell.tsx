"use client";

import React, { useEffect, useState, useSyncExternalStore } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  Building2,
  ChevronRight,
  Cpu,
  FileSpreadsheet,
  FolderInput,
  GitBranch,
  LayoutDashboard,
  MapPin,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  PlayCircle,
  RadioTower,
  Route,
  Settings,
  ShieldCheck,
  Sun,
  Video,
} from "lucide-react";
import { cn } from "cn";
import { darkModeStore, sidebarCollapsedStore } from "@/lib/storage";
import { useSurveyContext } from "./SurveyContext";

interface NavGroup {
  label: string;
  items: Array<{
    title: string;
    href: string;
    icon: React.ComponentType<{ className?: string }>;
  }>;
}

const NAV_GROUPS: NavGroup[] = [
  {
    label: "Overview",
    items: [{ title: "Dashboard", href: "/", icon: LayoutDashboard }],
  },
  {
    label: "Survey Management",
    items: [
      { title: "Substations", href: "/substations", icon: Building2 },
      { title: "Feeders", href: "/feeders", icon: GitBranch },
      { title: "Survey Runs", href: "/surveys", icon: Route },
    ],
  },
  {
    label: "Processing",
    items: [
      { title: "Input Data", href: "/processing?tab=input", icon: FolderInput },
      { title: "Processing Monitor", href: "/processing", icon: PlayCircle },
      { title: "Live Inference", href: "/processing?tab=live", icon: Activity },
      { title: "Video & Telemetry", href: "/video-telemetry", icon: Video },
    ],
  },
  {
    label: "Asset Intelligence",
    items: [
      { title: "Asset Inventory", href: "/assets", icon: RadioTower },
      { title: "Geolocation Review", href: "/review/geolocation", icon: MapPin },
      { title: "Classification Review", href: "/review/classification", icon: ShieldCheck },
    ],
  },
  {
    label: "System",
    items: [
      { title: "Model Management", href: "/models", icon: Cpu },
      { title: "Reports & Exports", href: "/reports", icon: FileSpreadsheet },
      { title: "Settings", href: "/settings", icon: Settings },
      { title: "System Health", href: "/health", icon: Activity },
    ],
  },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const { context } = useSurveyContext();
  const collapsed = useSyncExternalStore(
    sidebarCollapsedStore.subscribe,
    sidebarCollapsedStore.getSnapshot,
    sidebarCollapsedStore.getServerSnapshot
  );
  const darkMode = useSyncExternalStore(
    darkModeStore.subscribe,
    darkModeStore.getSnapshot,
    darkModeStore.getServerSnapshot
  );
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.classList.toggle("dark", darkMode);
    }
  }, [darkMode]);

  const toggleCollapsed = () => {
    sidebarCollapsedStore.setValue((prev) => !prev);
  };

  const toggleTheme = () => {
    darkModeStore.setValue((prev) => !prev);
  };

  const breadcrumbs: Array<{ label: string; href: string }> = [
    { label: "Substations", href: "/substations" },
  ];
  if (context.substationId && context.substationName) {
    breadcrumbs.push({
      label: context.substationName,
      href: `/substations/${context.substationId}`,
    });
  }
  if (context.feederId && context.feederName) {
    breadcrumbs.push({
      label: context.feederName,
      href: `/feeders/${context.feederId}`,
    });
  }
  if (context.networkType && context.feederId) {
    breadcrumbs.push({
      label: context.networkType,
      href: `/feeders/${context.feederId}?network=${context.networkType}`,
    });
  }
  if (context.surveyId && context.surveyName) {
    breadcrumbs.push({
      label: context.surveyName,
      href: `/surveys/${context.surveyId}`,
    });
  }

  return (
    <div className="flex min-h-screen w-full bg-background text-foreground">
      {/* Mobile overlay */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex flex-col border-r border-sidebar-border bg-sidebar text-sidebar-foreground transition-all duration-200 lg:static",
          collapsed ? "w-16" : "w-64",
          mobileOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
        )}
      >
        <div className="flex h-14 items-center justify-between border-b border-sidebar-border px-3">
          {!collapsed && (
            <Link href="/" className="flex flex-col overflow-hidden">
              <span className="truncate text-sm font-bold tracking-tight text-white">
                MSEDCL Asset Intelligence
              </span>
              <span className="truncate text-[10px] text-slate-400">
                Electrical Infrastructure Survey Automation
              </span>
            </Link>
          )}
          <button
            type="button"
            onClick={toggleCollapsed}
            className="hidden rounded p-1.5 text-slate-300 hover:bg-sidebar-accent hover:text-white lg:inline-flex"
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </button>
        </div>

        <nav className="flex-1 space-y-4 overflow-y-auto px-2 py-3">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              {!collapsed && (
                <div className="mb-1 px-2 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                  {group.label}
                </div>
              )}
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const baseHref = item.href.split("?")[0];
                  const active =
                    baseHref === "/"
                      ? pathname === "/"
                      : pathname === baseHref || pathname.startsWith(`${baseHref}/`);
                  const Icon = item.icon;
                  return (
                    <Link
                      key={item.title}
                      href={item.href}
                      onClick={() => setMobileOpen(false)}
                      title={collapsed ? item.title : undefined}
                      className={cn(
                        "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors",
                        active
                          ? "bg-sidebar-primary text-white"
                          : "text-slate-300 hover:bg-sidebar-accent hover:text-white"
                      )}
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      {!collapsed && <span className="truncate">{item.title}</span>}
                    </Link>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        {!collapsed && context.surveyId && (
          <div className="border-t border-sidebar-border p-3 text-[11px] text-slate-300">
            <div className="font-semibold text-slate-400 uppercase">Active Survey</div>
            <Link
              href={`/surveys/${context.surveyId}`}
              className="mt-0.5 block truncate font-medium text-white hover:underline"
            >
              {context.surveyName || context.surveyId}
            </Link>
            {context.networkType && (
              <span className="mt-1 inline-block rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-sky-300">
                {context.networkType} Workspace
              </span>
            )}
          </div>
        )}
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-4 border-b bg-card px-4 lg:px-6">
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded p-1.5 text-muted-foreground hover:bg-muted lg:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <nav aria-label="Breadcrumb" className="flex min-w-0 items-center gap-1 text-xs">
              {breadcrumbs.map((bc, idx) => (
                <React.Fragment key={`${bc.href}-${idx}`}>
                  {idx > 0 && <ChevronRight className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />}
                  <Link
                    href={bc.href}
                    className={cn(
                      "truncate hover:text-foreground",
                      idx === breadcrumbs.length - 1
                        ? "font-semibold text-foreground"
                        : "text-muted-foreground"
                    )}
                  >
                    {bc.label}
                  </Link>
                </React.Fragment>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={toggleTheme}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border bg-background text-muted-foreground hover:bg-muted hover:text-foreground"
              aria-label="Toggle color theme"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6">{children}</main>
      </div>
    </div>
  );
}
