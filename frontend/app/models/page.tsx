"use client";

import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Cpu, Play, RefreshCw } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { StatusBadge } from "@/components/shared/StatusBadge";
import { modelService } from "@/services/model-service";
import type { ModelAvailabilityResponse } from "@/types";

export default function ModelsPage() {
  const [data, setData] = useState<ModelAvailabilityResponse | null>(null);
  const [device, setDevice] = useState("cpu");
  const [loading, setLoading] = useState(true);
  const [validationMsg, setValidationMsg] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<Record<string, string>>({});
  const [testImagePaths, setTestImagePaths] = useState<Record<string, string>>({});
  const [inferResults, setInferResults] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await modelService.checkAvailability(device);
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect models.");
    } finally {
      setLoading(false);
    }
  }, [device]);

  useEffect(() => {
    void Promise.resolve().then(() => load());
  }, [load]);

  const handleValidateConfig = async () => {
    const res = await modelService.validateConfig();
    setValidationMsg(
      res.valid
        ? `configs/models.yaml valid (${res.model_count} model entries).`
        : `Configuration invalid: ${res.error}`
    );
  };

  const handleTestLoad = async (modelName: string) => {
    const res = await modelService.testLoadModel(modelName, device);
    setTestResults((prev) => ({
      ...prev,
      [modelName]: res.loaded
        ? `Loaded OK on ${res.device} (arch=${res.architecture || "?"}, input=${res.input_size || "?"}, version=${res.model_version})`
        : `Load failed: ${res.error}`,
    }));
  };

  const handleTestInfer = async (modelName: string) => {
    const imgPath = (testImagePaths[modelName] || "").trim();
    if (!imgPath) {
      setInferResults((prev) => ({
        ...prev,
        [modelName]: "Enter an authorized local image/crop path first.",
      }));
      return;
    }
    try {
      const res = await modelService.testInferSingleImage(modelName, {
        image_path: imgPath,
        device,
      });
      setInferResults((prev) => ({
        ...prev,
        [modelName]: JSON.stringify(res, null, 2),
      }));
    } catch (err) {
      setInferResults((prev) => ({
        ...prev,
        [modelName]: err instanceof Error ? err.message : "Single-image test failed.",
      }));
    }
  };

  const modelsList = Object.values(data?.models || {});
  const requiredModels = modelsList.filter((m) => m.required);
  const optionalModels = modelsList.filter((m) => !m.required);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Model Management</h1>
          <p className="text-xs text-muted-foreground">
            Inspect weights availability, architecture readiness, ML runtimes, and preprocessing contracts defined in configs/models.yaml.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={device}
            onChange={(e) => setDevice(e.target.value)}
            className="rounded-md border bg-background px-2.5 py-1.5 text-xs"
          >
            <option value="cpu">CPU</option>
            <option value="cuda">CUDA</option>
            <option value="auto">Auto</option>
          </select>
          <Button size="sm" variant="outline" onClick={() => void handleValidateConfig()}>
            <CheckCircle2 className="mr-1.5 h-3.5 w-3.5" /> Validate Config
          </Button>
          <Button size="sm" onClick={() => void load()} disabled={loading}>
            <RefreshCw className={`mr-1.5 h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
          </Button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </div>
      )}
      {validationMsg && (
        <div className="rounded-md border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-sky-900">
          {validationMsg}
        </div>
      )}

      {data &&
        optionalModels.some((m) => m.status !== "available") && (
          <div className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
            <strong>Optional Attribute Models Incomplete:</strong>{" "}
            {optionalModels
              .filter((m) => m.status !== "available")
              .map((m) => `${m.name} (${m.readiness_state || m.status})`)
              .join(", ")}
            . Pole material fields remain blank in exports and UI rather than fabricated.
          </div>
        )}

      {data && (
        <div className="grid gap-3 sm:grid-cols-3">
          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-xs">Inference Readiness</CardDescription>
              <div className="pt-1">
                <StatusBadge status={data.inference_ready ? "available" : "blocked"} />
              </div>
            </CardHeader>
            <CardContent className="text-[11px] text-muted-foreground">
              {data.inference_ready
                ? "All required models ready."
                : `Missing required: ${data.required_missing.join(", ")}`}
            </CardContent>
          </Card>

          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-xs">Resolved Device</CardDescription>
              <CardTitle className="font-mono text-lg">{data.resolved_device}</CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-muted-foreground">
              Config valid: {data.config_valid ? "Yes" : "No"}
            </CardContent>
          </Card>

          <Card size="sm">
            <CardHeader className="pb-1">
              <CardDescription className="text-xs">Configuration File</CardDescription>
              <CardTitle className="truncate font-mono text-xs">{data.config_path}</CardTitle>
            </CardHeader>
            <CardContent className="text-[11px] text-muted-foreground">
              Weights are never downloaded automatically.
            </CardContent>
          </Card>
        </div>
      )}

      {[
        { title: "Required Models (Detection & Hierarchical Classification)", list: requiredModels },
        { title: "Optional Infrastructure Attribute Models", list: optionalModels },
      ].map((section) => (
        <Card key={section.title}>
          <CardHeader>
            <CardTitle className="text-base">{section.title}</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {section.list.map((m) => (
              <div key={m.name} className="rounded-lg border p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Cpu className="h-4 w-4 text-primary" />
                    <span className="font-mono text-sm font-bold">{m.name}</span>
                    <StatusBadge status={m.status} />
                    {m.readiness_state && (
                      <span className="rounded border px-1.5 py-0.5 text-[10px] font-medium">
                        {m.readiness_state}
                      </span>
                    )}
                    <span className="rounded bg-secondary px-1.5 py-0.5 text-[10px] font-medium uppercase">
                      {m.task} · {m.format}
                    </span>
                  </div>
                  <Button size="xs" variant="outline" onClick={() => void handleTestLoad(m.name)}>
                    <Play className="mr-1 h-3 w-3" /> Test Model Load
                  </Button>
                </div>

                <div className="mt-2 grid gap-2 font-mono text-[11px] text-muted-foreground sm:grid-cols-2 lg:grid-cols-4">
                  <div>Architecture: {m.architecture}</div>
                  <div>Weights Exists: {m.weights_exists ? "Yes" : "No"}</div>
                  <div>Runtime Installed: {m.runtime_available ? "Yes" : "No"}</div>
                  <div>Arch Ready: {m.architecture_ready ? "Yes" : "No"}</div>
                  <div className="sm:col-span-2">Weights Path: {m.weights_path}</div>
                  <div>
                    Input: {m.input_width ?? "?"}x{m.input_height ?? "?"}
                  </div>
                  <div>Version: {m.model_version}</div>
                  <div>
                    Size:{" "}
                    {m.file_size_bytes
                      ? `${(m.file_size_bytes / (1024 * 1024)).toFixed(2)} MB`
                      : "0 B"}
                  </div>
                  <div>SHA-256: {m.checkpoint_sha256 || "—"}</div>
                </div>

                {m.class_mapping && (
                  <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px]">
                    <span className="font-semibold">Class Mapping:</span>{" "}
                    <span className="font-mono text-muted-foreground">
                      {JSON.stringify(m.class_mapping)}
                    </span>
                    {m.mapping_verified === false && (
                      <span className="rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 font-medium text-amber-800">
                        Unverified Mapping
                      </span>
                    )}
                  </div>
                )}

                <div className="mt-1.5 text-[11px] text-muted-foreground">{m.details}</div>

                {testResults[m.name] && (
                  <div className="mt-2 rounded bg-muted px-2.5 py-1.5 font-mono text-[11px]">
                    {testResults[m.name]}
                  </div>
                )}

                {m.status === "available" && (
                  <div className="mt-2 space-y-2 border-t pt-2">
                    <div className="flex flex-wrap gap-2">
                      <input
                        type="text"
                        placeholder="Authorized local image/crop path for single-image test inference..."
                        value={testImagePaths[m.name] || ""}
                        onChange={(e) =>
                          setTestImagePaths((prev) => ({ ...prev, [m.name]: e.target.value }))
                        }
                        className="min-w-[260px] flex-1 rounded border bg-background px-2 py-1 font-mono text-[11px]"
                      />
                      <Button
                        size="xs"
                        variant="outline"
                        onClick={() => void handleTestInfer(m.name)}
                      >
                        Run Single-Image Test
                      </Button>
                    </div>
                    {inferResults[m.name] && (
                      <pre className="max-h-40 overflow-auto rounded bg-slate-950 p-2 font-mono text-[10px] text-slate-100">
                        {inferResults[m.name]}
                      </pre>
                    )}
                  </div>
                )}
              </div>
            ))}
          </CardContent>
        </Card>
      ))}
    </div>
  );
}
