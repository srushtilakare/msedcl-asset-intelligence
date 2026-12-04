"use client";

import React, { useCallback, useEffect, useState } from "react";
import { ArrowUp, Folder, FolderOpen, HardDrive, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { processingService } from "@/services/processing-service";
import type { DirectoryBrowseResult } from "@/types";

export function FolderBrowserDialog({
  open,
  initialPath,
  onClose,
  onSelect,
}: {
  open: boolean;
  initialPath?: string | null;
  onClose: () => void;
  onSelect: (folderPath: string) => void;
}) {
  const [data, setData] = useState<DirectoryBrowseResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const browse = useCallback(async (target?: string) => {
    try {
      const res = await processingService.browseDirectory(target);
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to browse directory.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (open) {
      void Promise.resolve().then(() => browse(initialPath || undefined));
    }
  }, [open, initialPath, browse]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4">
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col rounded-xl border bg-card shadow-lg">
        <div className="flex items-center justify-between border-b px-4 py-3">
          <div className="flex items-center gap-2">
            <FolderOpen className="h-4 w-4 text-primary" />
            <h2 className="text-sm font-semibold">Browse Local Survey Folder</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-muted-foreground hover:bg-muted"
            aria-label="Close folder browser"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-3 overflow-y-auto p-4 text-xs">
          {data?.quick_roots && data.quick_roots.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-medium text-muted-foreground">Quick locations:</span>
              {data.quick_roots.map((qr) => (
                <Button
                  key={qr.path}
                  size="xs"
                  variant="outline"
                  onClick={() => void browse(qr.path)}
                >
                  <HardDrive className="mr-1 h-3 w-3" />
                  {qr.label}
                </Button>
              ))}
            </div>
          )}

          <div className="flex items-center gap-2 rounded-md border bg-muted/40 px-2.5 py-2">
            <Button
              size="xs"
              variant="ghost"
              disabled={!data?.parent_path || loading}
              onClick={() => data?.parent_path && void browse(data.parent_path)}
              title="Go to parent directory"
            >
              <ArrowUp className="h-3.5 w-3.5" />
            </Button>
            <span className="min-w-0 flex-1 truncate font-mono text-[11px]">
              {data?.current_path || "Loading..."}
            </span>
            {data && (
              <span className="shrink-0 rounded bg-secondary px-2 py-0.5 text-[10px] font-medium">
                {data.video_files_in_dir} video · {data.srt_files_in_dir} SRT
              </span>
            )}
          </div>

          {error && (
            <div className="rounded border border-red-200 bg-red-50 px-3 py-2 text-red-700">
              {error}
            </div>
          )}

          <div className="max-h-72 overflow-y-auto rounded-md border divide-y">
            {loading ? (
              <div className="py-8 text-center text-muted-foreground">Reading directory...</div>
            ) : !data || data.directories.length === 0 ? (
              <div className="py-8 text-center text-muted-foreground">
                No subdirectories here. You can select this folder if it contains drone videos and SRT files.
              </div>
            ) : (
              data.directories.map((dir) => (
                <button
                  key={dir.path}
                  type="button"
                  onClick={() => void browse(dir.path)}
                  className="flex w-full items-center gap-2 px-3 py-2 text-left hover:bg-muted/50"
                >
                  <Folder className="h-4 w-4 shrink-0 text-primary" />
                  <span className="truncate font-medium">{dir.name}</span>
                </button>
              ))
            )}
          </div>

          <p className="text-[11px] text-muted-foreground">
            Note: Folder selection registers the absolute local filesystem path on the backend without duplicating multi-GB source video files.
          </p>
        </div>

        <div className="flex items-center justify-end gap-2 border-t px-4 py-3">
          <Button size="sm" variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            size="sm"
            disabled={!data?.current_path}
            onClick={() => {
              if (data?.current_path) {
                onSelect(data.current_path);
                onClose();
              }
            }}
          >
            Select Current Folder
          </Button>
        </div>
      </div>
    </div>
  );
}
