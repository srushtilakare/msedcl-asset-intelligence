"use client";

import React from "react";
import { Gauge, RotateCcw } from "lucide-react";

export const PLAYBACK_SPEED_OPTIONS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2] as const;

export function applyVideoPlaybackSpeed(
  videoEl: HTMLVideoElement | null | undefined,
  speed: number
): void {
  if (!videoEl || !Number.isFinite(speed) || speed <= 0) return;
  try {
    videoEl.defaultPlaybackRate = speed;
    if (Math.abs(videoEl.playbackRate - speed) > 0.001) {
      videoEl.playbackRate = speed;
    }
  } catch {
    // Ignore unsupported playbackRate assignments on uninitialized media elements
  }
}

export function PlaybackSpeedControl({
  value,
  onChange,
  label = "Speed",
  disabled = false,
}: {
  value: number;
  onChange: (speed: number) => void;
  label?: string;
  disabled?: boolean;
}) {
  return (
    <div
      className="inline-flex flex-wrap items-center gap-1 rounded-md border bg-background/90 px-2 py-1"
      role="group"
      aria-label={label}
    >
      <span className="inline-flex items-center gap-1 pr-1 text-[11px] font-medium text-muted-foreground">
        <Gauge className="h-3 w-3" />
        {label}:
      </span>
      {PLAYBACK_SPEED_OPTIONS.map((spd) => {
        const active = Math.abs(value - spd) < 0.001;
        return (
          <button
            key={spd}
            type="button"
            disabled={disabled}
            onClick={() => onChange(spd)}
            aria-pressed={active}
            title={
              spd === 1
                ? "Normal speed (1x)"
                : spd < 1
                  ? `Slow down (${spd}x)`
                  : `Speed up (${spd}x)`
            }
            className={`rounded px-1.5 py-0.5 font-mono text-[11px] transition-colors ${
              active
                ? "bg-primary font-semibold text-primary-foreground shadow-xs"
                : "text-muted-foreground hover:bg-muted hover:text-foreground"
            } disabled:pointer-events-none disabled:opacity-50`}
          >
            {spd}x
          </button>
        );
      })}
      {Math.abs(value - 1) >= 0.001 && (
        <button
          type="button"
          disabled={disabled}
          onClick={() => onChange(1)}
          title="Reset to normal 1x speed"
          className="ml-0.5 inline-flex items-center gap-1 rounded border border-border bg-secondary/70 px-1.5 py-0.5 text-[10px] font-medium text-foreground hover:bg-secondary"
        >
          <RotateCcw className="h-2.5 w-2.5" />
          Normal
        </button>
      )}
    </div>
  );
}
